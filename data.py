# ============================================================================
# MODULAR DATA LOADING -- the shared core.
# load_sample() returns a Sample that every other module consumes. Importable:
#     from data import load_sample
#     s = load_sample("data/train/x.zarr/0", "data/train/x.geff")
# ============================================================================
import os
import sys
from dataclasses import dataclass

import numpy as np
import zarr
from matplotlib import colormaps          # colormap only; no backend/pyplot needed here

from config import IMAGE_ZARR, GEFF, SCALE


@dataclass
class Sample:
    img: object              # zarr array (T, Z, Y, X), lazy
    nid: np.ndarray          # node ids
    t: np.ndarray            # per-detection timepoint (int)
    z: np.ndarray            # per-detection z, y, x (voxel coords)
    y: np.ndarray
    x: np.ndarray
    eid: np.ndarray          # (E, 2) edges: source_id, dest_id
    id2i: dict               # node id -> row index
    track: np.ndarray        # per-detection track id (a track = one cell)
    ncells: int              # number of distinct cells (tracks)
    scale: tuple             # physical (z, y, x) voxel size

    def phys(self):
        """Detection coords in physical units (µm): X, Y, Z."""
        sz, sy, sx = self.scale
        return self.x * sx, self.y * sy, self.z * sz

    def steps(self):
        """Per-edge displacement (µm) with source positions.
        Returns src_x, src_y, steps(Nx3 dx,dy,dz), speed."""
        X, Y, Z = self.phys()
        sx_, sy_, st = [], [], []
        for a, b in self.eid:
            i, j = self.id2i.get(int(a)), self.id2i.get(int(b))
            if i is None or j is None:
                continue
            sx_.append(X[i]); sy_.append(Y[i])
            st.append((X[j]-X[i], Y[j]-Y[i], Z[j]-Z[i]))
        st = np.array(st)
        return np.array(sx_), np.array(sy_), st, np.linalg.norm(st, axis=1)

    def cell_palette(self, seed=0):
        """One distinct, reproducible color per cell (shuffled so neighbors differ)."""
        rng = np.random.default_rng(seed)
        pal = colormaps["gist_ncar"](np.linspace(0.02, 0.98, self.ncells))
        rng.shuffle(pal)
        return pal


def check_path(path, needs):
    probe = os.path.join(path, needs)
    if not os.path.exists(probe):
        sys.exit(f"ERROR: expected '{probe}' but it does not exist. Check the path.")


def _load_graph(geff_path):
    g = lambda p: zarr.open(f"{geff_path}/{p}", mode="r")[:]
    return (
        g("nodes/ids"),
        g("nodes/props/t/values").astype(int),
        g("nodes/props/z/values"),
        g("nodes/props/y/values"),
        g("nodes/props/x/values"),
        g("edges/ids"),
    )


def _assign_tracks(nid, eid):
    """Union-find over edges -> one track id per detection (a track = one cell)."""
    id2i = {int(v): i for i, v in enumerate(nid)}
    parent = list(range(len(nid)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b in eid:
        i, j = id2i.get(int(a)), id2i.get(int(b))
        if i is not None and j is not None:
            parent[find(i)] = find(j)
    roots = [find(i) for i in range(len(nid))]
    remap = {r: k for k, r in enumerate(sorted(set(roots)))}
    return id2i, np.array([remap[r] for r in roots]), len(remap)


def load_sample(image_zarr=IMAGE_ZARR, geff=GEFF, scale=SCALE):
    """Open image + graph, assign tracks, return a Sample."""
    check_path(image_zarr, "zarr.json")
    check_path(geff, "nodes")
    img = zarr.open(image_zarr, mode="r")
    nid, t, z, y, x, eid = _load_graph(geff)
    id2i, track, ncells = _assign_tracks(nid, eid)
    return Sample(img, nid, t, z, y, x, eid, id2i, track, ncells, scale)
