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


SAMPLE_INDEX = 78                                # which training sample to use -- index into iter_sample_paths()
IMAGE_ZARR, GEFF = list(iter_sample_paths())[SAMPLE_INDEX]


@dataclass
class Sample:
    image: object              # zarr array, lazy -- only the slices you index actually get read
    id_to_index: dict          # node id -> row index (edges reference ids, not rows)
    timepoints: np.ndarray     # per-detection timepoint
    z_voxels: np.ndarray; y_voxels: np.ndarray; x_voxels: np.ndarray   # per-detection voxel coords
    edge_ids: np.ndarray       # (E,2) edges: (source_node_id, dest_node_id)
    track: np.ndarray          # per-detection track id -- one id per physical cell
    cell_count: int
    scale: tuple                # (z,y,x) microns per voxel, as loaded for this sample
    estimated_node_count: int   # geff's coarse estimate of true cell count (sparse labels undercount it)


def assign_tracks(node_ids, edge_ids):
    # The ground truth encodes tracking as individual (source,dest) edges, not
    # track ids -- reconstructing cell identity is the inverse of what the real
    # pipeline does. Union-find groups chains of edges into one id per cell:
    # each detection starts in its own group, and each edge merges two groups.

    id_to_index = {int(node_id): row for row, node_id in enumerate(node_ids)}  # node id -> row index
    parent = list(range(len(node_ids)))

    def find(index):
        while parent[index] != index:              # a row pointing at itself is a group's root
            parent[index] = parent[parent[index]]   # path compression: skip ahead 2 steps so future finds are faster
            index = parent[index]                   # step toward the root
        return index                                 # the root row, shared by every row in this group

    for source_id, dest_id in edge_ids:
        source_row, dest_row = id_to_index.get(int(source_id)), id_to_index.get(int(dest_id))
        if source_row is not None and dest_row is not None:
            parent[find(source_row)] = find(dest_row)

    roots = [find(row) for row in range(len(node_ids))]
    remap = {root: new_id for new_id, root in enumerate(sorted(set(roots)))}
    return id_to_index, np.array([remap[root] for root in roots], dtype=int), len(remap)


def load_sample(image_zarr=IMAGE_ZARR, geff=GEFF, scale=SCALE):
    """Importable from a notebook: load_sample(other_zarr_path, other_geff_path)."""
    image = zarr.open(image_zarr, mode="r")
    load_prop = lambda prop_path: zarr.open(f"{geff}/{prop_path}", mode="r")[:]
    node_ids = load_prop("nodes/ids")
    timepoints = load_prop("nodes/props/t/values").astype(int)
    z_voxels, y_voxels, x_voxels = (load_prop("nodes/props/z/values"),
                                     load_prop("nodes/props/y/values"),
                                     load_prop("nodes/props/x/values"))
    edge_ids = load_prop("edges/ids")
    estimated_node_count = zarr.open(geff, mode="r").attrs["geff"]["extra"]["estimated_number_of_nodes"]
    id_to_index, track, cell_count = assign_tracks(node_ids, edge_ids)
    return Sample(image, id_to_index, timepoints, z_voxels, y_voxels, x_voxels,
                  edge_ids, track, cell_count, scale, estimated_node_count)


def iter_samples(root=DATA_ROOT, scale=SCALE):
    """Load every sample under a training directory, one at a time.
    Cheap even across the whole dataset: report() below never reads pixel
    data, only the small graph arrays and the image's lazy shape metadata."""
    for image_zarr, geff in iter_sample_paths(root):
        yield load_sample(image_zarr, geff, scale)
        # the function will pause at yield, and hand one
        #   value back to the iterator


def report(sample: Sample):
    # Voxels are NOT isotropic (z is ~4x coarser than x/y) -- scale each axis by
    # its own step size before computing any distance, or motion stats/linking break.
    scale_z, scale_y, scale_x = sample.scale
    z_microns, y_microns, x_microns = (sample.z_voxels * scale_z,
                                        sample.y_voxels * scale_y,
                                        sample.x_voxels * scale_x)

    print(f"image shape (T,Z,Y,X): {sample.image.shape}")
    print(f"detections: {len(sample.timepoints)}   distinct cells (tracks): {sample.cell_count}   edges: {len(sample.edge_ids)}")

    out_degree = Counter(int(source_id) for source_id, _ in sample.edge_ids)
    division_count = sum(1 for count in out_degree.values() if count > 1)
    print(f"cell divisions: {division_count}  (a division = a node with 2 outgoing edges)")

    steps = [
        (x_microns[dest_row] - x_microns[source_row],
         y_microns[dest_row] - y_microns[source_row],
         z_microns[dest_row] - z_microns[source_row])
        for source_id, dest_id in sample.edge_ids
        for source_row, dest_row in [(sample.id_to_index.get(int(source_id)), sample.id_to_index.get(int(dest_id)))]
        if source_row is not None and dest_row is not None
    ]
    speed = np.linalg.norm(np.array(steps), axis=1)
    print(f"step speed (µm/frame): median {np.median(speed):.2f}  95th pct {np.percentile(speed, 95):.2f}")


def fig_overlay(sample: Sample, timepoints_to_show=(0, 25, 50, 75)):
    """One panel per timepoint: max-intensity projection with detections marked."""
    shown_timepoints = [timepoint for timepoint in timepoints_to_show if timepoint < sample.image.shape[0]]
    fig, axes = plt.subplots(1, len(shown_timepoints), figsize=(4 * len(shown_timepoints), 4.2))
    for ax, timepoint in zip(axes, shown_timepoints):
        ax.imshow(sample.image[timepoint].max(0), cmap="gray", vmin=0, vmax=VMAX)
        mask = sample.timepoints == timepoint
        ax.scatter(sample.x_voxels[mask], sample.y_voxels[mask], s=120,
                   facecolors="none", edgecolors="cyan", linewidths=1.5)
        ax.set_title(f"t={timepoint}  ({int(mask.sum())} cells)")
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
        sample = load_sample()
        report(sample)
        fig_overlay(sample)
