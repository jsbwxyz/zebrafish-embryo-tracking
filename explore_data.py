# Minimal walkthrough of the zebrafish cell-tracking data: load one sample,
# reconstruct cell tracks from the ground-truth graph, print what matters,
# save one overlay figure. (Prior multi-file version: git history c4ac570.)
# Run: python3 explore_data.py
import glob
from collections import Counter
from dataclasses import dataclass

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import zarr

SCALE      = (1.625, 0.40625, 0.40625)           # (z,y,x) microns per voxel -- z is ~4x coarser
VMAX       = 800                                 # display ceiling for the 16-bit image
DATA_ROOT  = "data/train"                        # dir of {embryo_id}_{fov}.zarr/.geff pairs


def iter_sample_paths(root=DATA_ROOT):
    """Pair up every (image_zarr, geff) sample under the training directory.
    Sorted to match sample_submission.csv's ordering (Kaggle's own canonical
    order), not raw filesystem enumeration order, which is nondeterministic
    across machines."""
    for zarr_path in sorted(glob.glob(f"{root}/*.zarr")):
        geff_path = zarr_path[:-len(".zarr")] + ".geff"
        yield f"{zarr_path}/0", geff_path


IMAGE_ZARR, GEFF = next(iter_sample_paths())     # default: the first sample found in DATA_ROOT


@dataclass
class Sample:
    img: object         # zarr array, lazy -- only the slices you index actually get read
    id2i: dict          # node id -> row index (edges reference ids, not rows)
    t: np.ndarray       # per-detection timepoint
    z: np.ndarray; y: np.ndarray; x: np.ndarray   # per-detection voxel coords
    eid: np.ndarray     # (E,2) edges: (source_node_id, dest_node_id)
    track: np.ndarray   # per-detection track id -- one id per physical cell
    ncells: int
    scale: tuple        # (z,y,x) microns per voxel, as loaded for this sample


def assign_tracks(nid, eid):
    # The ground truth encodes tracking as individual (source,dest) edges, not
    # track ids -- reconstructing cell identity is the inverse of what the real
    # pipeline does. Union-find groups chains of edges into one id per cell:
    # each detection starts in its own group, and each edge merges two groups.

    id2i = {int(v): i for i, v in enumerate(nid)} # Translates row ID into row index
    parent = list(range(len(nid)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]   # path compression
            a = parent[a]
        return a

    for a, b in eid:
        i, j = id2i.get(int(a)), id2i.get(int(b))
        if i is not None and j is not None:
            parent[find(i)] = find(j)

    roots = [find(i) for i in range(len(nid))]
    remap = {r: k for k, r in enumerate(sorted(set(roots)))}
    return id2i, np.array([remap[r] for r in roots]), len(remap)


def load_sample(image_zarr=IMAGE_ZARR, geff=GEFF, scale=SCALE):
    """Importable from a notebook: load_sample(other_zarr_path, other_geff_path)."""
    img = zarr.open(image_zarr, mode="r")
    g = lambda p: zarr.open(f"{geff}/{p}", mode="r")[:]
    nid = g("nodes/ids")
    t = g("nodes/props/t/values").astype(int)
    z, y, x = g("nodes/props/z/values"), g("nodes/props/y/values"), g("nodes/props/x/values")
    eid = g("edges/ids")
    id2i, track, ncells = assign_tracks(nid, eid)
    return Sample(img, id2i, t, z, y, x, eid, track, ncells, scale)


def iter_samples(root=DATA_ROOT, scale=SCALE):
    """Load every sample under a training directory, one at a time.
    Cheap even across the whole dataset: report() below never reads pixel
    data, only the small graph arrays and the image's lazy shape metadata."""
    for image_zarr, geff in iter_sample_paths(root):
        yield load_sample(image_zarr, geff, scale)
        # the function will pause at yield, and hand one
        #   value back to the iterator


def report(s: Sample):
    # Voxels are NOT isotropic (z is ~4x coarser than x/y) -- scale each axis by
    # its own step size before computing any distance, or motion stats/linking break.
    sz, sy, sx = s.scale
    Z, Y, X = s.z * sz, s.y * sy, s.x * sx

    print(f"image shape (T,Z,Y,X): {s.img.shape}")
    print(f"detections: {len(s.t)}   distinct cells (tracks): {s.ncells}   edges: {len(s.eid)}")

    outdeg = Counter(int(a) for a, _ in s.eid)
    ndiv = sum(1 for v in outdeg.values() if v > 1)
    print(f"cell divisions: {ndiv}  (a division = a node with 2 outgoing edges)")

    steps = [
        (X[j] - X[i], Y[j] - Y[i], Z[j] - Z[i])
        for a, b in s.eid
        for i, j in [(s.id2i.get(int(a)), s.id2i.get(int(b)))]
        if i is not None and j is not None
    ]
    speed = np.linalg.norm(np.array(steps), axis=1)
    print(f"step speed (µm/frame): median {np.median(speed):.2f}  95th pct {np.percentile(speed, 95):.2f}")


def fig_overlay(s: Sample, timepoints=(0, 25, 50, 75)):
    """One panel per timepoint: max-intensity projection with detections marked."""
    tps = [tp for tp in timepoints if tp < s.img.shape[0]]
    fig, axes = plt.subplots(1, len(tps), figsize=(4 * len(tps), 4.2))
    for ax, tp in zip(axes, tps):
        ax.imshow(s.img[tp].max(0), cmap="gray", vmin=0, vmax=VMAX)
        m = s.t == tp
        ax.scatter(s.x[m], s.y[m], s=120, facecolors="none", edgecolors="cyan", linewidths=1.5)
        ax.set_title(f"t={tp}  ({int(m.sum())} cells)")
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig("overlay.png", dpi=110, bbox_inches="tight")
    print("saved overlay.png")


REPORT_ALL = False   # if True, report() runs over every sample in DATA_ROOT instead of just one

if __name__ == "__main__":
    matplotlib.use("Agg")   # headless when run as a script; leaves a notebook's backend alone
    if REPORT_ALL:
        for image_zarr, geff in iter_sample_paths():
            print(geff)
            report(load_sample(image_zarr, geff))
    else:
        s = load_sample()
        report(s)
        fig_overlay(s)
