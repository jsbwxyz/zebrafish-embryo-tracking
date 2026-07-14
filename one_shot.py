# ============================================================================
# DATA UNDERSTANDING for the cell detect / track / link project.
#
# One file, one modular load, many outputs. Point the CONFIG at a sample and
# toggle the flags to choose what you want:
#   report()            numeric characterization (always printed)
#   fig_overlay         detections on the z-MIP, a few timepoints
#   fig_flow_field      per-step displacement vector field
#   fig_tracks_3d       cell tracks in 3D physical space (color by cell or time)
#   fig_tracks_3d_gif   rotating version of the above          (slow)
#   fig_movement_gif    MIP movie with moving detections + trails (slow)
#   launch_napari       interactive 3D+time viewer (needs napari + a display)
#
# Loading is modular: load_sample() returns a Sample every consumer shares,
# and is importable ->  from explore_data import load_sample
#
# Deps:  pip install "zarr>=3" numpy matplotlib imageio
#        pip install "napari[all]"      # only if LAUNCH_NAPARI = True
# Run:   python3 explore_data.py        (from your project root)
# ============================================================================
import os
import sys
from dataclasses import dataclass
from collections import Counter, defaultdict

import numpy as np
import zarr
import matplotlib
matplotlib.use("Agg")               # headless; writes PNG/GIF files (does not affect napari)
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (enables 3D projection)

#################
# CONFIGURATION #
#################
IMAGE_ZARR        = "data/train/6bba_0c7fa718.zarr/0"   # (T,Z,Y,X) array; must end in /0
GEFF              = "data/train/6bba_0c7fa718.geff"     # graph dir (nodes/ and edges/)
SCALE             = (1.625, 0.40625, 0.40625)           # physical (z,y,x) voxel size -> µm
VMAX              = 800                                 # display ceiling for the image
OVERLAY_TP        = [0, 25, 50, 75]                     # frames for the overlay figure
COLOR_BY          = "cell"                              # 3D tracks: "cell" or "time"

# which outputs to produce
MAKE_OVERLAY      = True
MAKE_FLOW_FIELD   = True
MAKE_TRACKS_3D    = True
MAKE_TRACKS_GIF   = False        # slow (renders many frames)
MAKE_MOVEMENT_GIF = False        # slow (renders one frame per timepoint)
LAUNCH_NAPARI     = True         # interactive viewer; needs napari + a display


# ===========================================================================
# MODULAR DATA LOADING  -- one object, shared by every consumer below
# ===========================================================================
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
        pal = plt.cm.gist_ncar(np.linspace(0.02, 0.98, self.ncells))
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
    """THE modular entry point: open image + graph, assign tracks, return a Sample.
    Importable/reusable from a notebook or any other script."""
    check_path(image_zarr, "zarr.json")
    check_path(geff, "nodes")
    img = zarr.open(image_zarr, mode="r")
    nid, t, z, y, x, eid = _load_graph(geff)
    id2i, track, ncells = _assign_tracks(nid, eid)
    return Sample(img, nid, t, z, y, x, eid, id2i, track, ncells, scale)


# ===========================================================================
# 1. NUMERIC CHARACTERIZATION
# ===========================================================================
def report(s: Sample):
    print("=" * 60)
    print("IMAGE")
    print(f"  shape (T,Z,Y,X) : {s.img.shape}   dtype {s.img.dtype}")
    mid = s.img[s.img.shape[0] // 2]
    print(f"  intensity (mid frame): min {mid.min()}  median {int(np.median(mid))}"
          f"  99.9pct {int(np.percentile(mid,99.9))}  max {mid.max()}")

    print("COUNTS")
    print(f"  detections (nodes)   : {len(s.nid)}")
    print(f"  distinct cells (tracks): {s.ncells}")
    print(f"  temporal links (edges) : {len(s.eid)}")
    outdeg = Counter(int(a) for a, _ in s.eid)
    ndiv = sum(1 for v in outdeg.values() if v > 1)
    print(f"  cell divisions       : {ndiv}   <-- key for lineage; 0 means untested")

    bc = np.bincount(s.t, minlength=int(s.t.max()) + 1)
    print(f"  cells / timepoint    : min {bc.min()}  max {bc.max()}  mean {bc.mean():.1f}")
    lv = np.array(list(Counter(s.track.tolist()).values()))
    print(f"  track length (frames): min {lv.min()}  max {lv.max()}  mean {lv.mean():.1f}")

    _, _, st, spd = s.steps()
    ang = np.arctan2(st[:, 1], st[:, 0])
    R = np.hypot(np.cos(ang).mean(), np.sin(ang).mean())
    print("MOTION (µm/frame)")
    print(f"  step speed           : median {np.median(spd):.2f}  95pct {np.percentile(spd,95):.2f}")
    print(f"  net drift/step       : ({st[:,0].mean():.2f}, {st[:,1].mean():.2f})")
    print(f"  directional coherence R: {R:.2f}  (0 random, 1 all same way)")
    print("=" * 60)


# ===========================================================================
# 2. STATIC FIGURES  (all take the shared Sample)
# ===========================================================================
def fig_overlay(s: Sample):
    tps = [tp for tp in OVERLAY_TP if tp < s.img.shape[0]]
    fig, axes = plt.subplots(1, len(tps), figsize=(4 * len(tps), 4.2))
    if len(tps) == 1:
        axes = [axes]
    for ax, tp in zip(axes, tps):
        ax.imshow(s.img[tp].max(0), cmap="gray", vmin=0, vmax=VMAX)
        m = s.t == tp
        ax.scatter(s.x[m], s.y[m], s=120, facecolors="none", edgecolors="cyan", linewidths=1.5)
        ax.set_title(f"t={tp}  ({int(m.sum())} cells)", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig("overlay.png", dpi=110, bbox_inches="tight")
    plt.close(fig); print("saved overlay.png")


def fig_flow_field(s: Sample):
    src_x, src_y, steps, spd = s.steps()
    fig, ax = plt.subplots(figsize=(7, 7))
    q = ax.quiver(src_x, src_y, steps[:, 0], steps[:, 1], spd,
                  cmap="plasma", angles="xy", scale_units="xy", scale=1, width=0.004)
    fig.colorbar(q, ax=ax, shrink=0.7).set_label("step speed (µm/frame)")
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)"); ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title("Per-step displacement field (arrow = frame-to-frame motion)")
    fig.tight_layout(); fig.savefig("flow_field.png", dpi=120, bbox_inches="tight")
    plt.close(fig); print("saved flow_field.png")


def _draw_tracks_3d(ax, s: Sample, pal):
    """Shared drawing for the static 3D figure and its rotating GIF."""
    X, Y, Z = s.phys()
    if COLOR_BY == "cell":
        edge_c = lambda i: pal[s.track[i]]
        node_c, cmap = pal[s.track], None
    else:
        edge_c = lambda i: "0.6"
        node_c, cmap = s.t, "viridis"
    for a, b in s.eid:
        i, j = s.id2i.get(int(a)), s.id2i.get(int(b))
        if i is None or j is None:
            continue
        ax.plot([X[i], X[j]], [Y[i], Y[j]], [Z[i], Z[j]],
                color=edge_c(i), linewidth=1.0, alpha=0.8)
    p = ax.scatter(X, Y, Z, c=node_c, cmap=cmap, s=16, depthshade=False)
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)"); ax.set_zlabel("z (µm)")
    title = f"{s.ncells} cells, each a distinct color" if COLOR_BY == "cell" else "color = time"
    ax.set_title(f"Cell tracks in 3D — {title}")
    return p


def fig_tracks_3d(s: Sample):
    pal = s.cell_palette()
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    p = _draw_tracks_3d(ax, s, pal)
    if COLOR_BY == "time":
        fig.colorbar(p, ax=ax, shrink=0.6, pad=0.1).set_label("timepoint")
    ax.view_init(elev=18, azim=-60)
    fig.tight_layout(); fig.savefig("tracks_3d.png", dpi=120, bbox_inches="tight")
    plt.close(fig); print("saved tracks_3d.png")


# ===========================================================================
# 3. ANIMATIONS  (slow; off by default)
# ===========================================================================
def fig_tracks_3d_gif(s: Sample):
    import imageio.v2 as imageio
    pal = s.cell_palette()
    frames = []
    for azim in range(0, 360, 8):
        fig = plt.figure(figsize=(6, 5)); ax = fig.add_subplot(111, projection="3d")
        _draw_tracks_3d(ax, s, pal); ax.view_init(elev=18, azim=azim)
        fig.tight_layout(); fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        w, h = fig.canvas.get_width_height()
        frames.append(buf.reshape(h, w, 4)[..., :3].copy()); plt.close(fig)
    imageio.mimsave("tracks_3d.gif", frames, duration=0.12, loop=0)
    print("saved tracks_3d.gif")


def fig_movement_gif(s: Sample):
    import imageio.v2 as imageio
    pal = s.cell_palette()
    byt = defaultdict(list)
    for i in range(len(s.t)):
        byt[s.track[i]].append((s.t[i], s.x[i], s.y[i]))
    for k in byt:
        byt[k].sort()
    TRAIL, frames = 8, []
    for tp in range(s.img.shape[0]):
        fig, ax = plt.subplots(figsize=(5.2, 5.2))
        ax.imshow(s.img[tp].max(0), cmap="gray", vmin=0, vmax=VMAX)
        for k, seq in byt.items():
            pts = [(xx, yy) for (tt, xx, yy) in seq if tp - TRAIL < tt <= tp]
            if len(pts) >= 2:
                pts = np.array(pts); ax.plot(pts[:, 0], pts[:, 1], color=pal[k], lw=1.6, alpha=0.9)
        m = s.t == tp
        ax.scatter(s.x[m], s.y[m], s=40, facecolors="none",
                   edgecolors=pal[s.track[m]], linewidths=1.8)
        ax.set_xlim(0, s.img.shape[3]); ax.set_ylim(s.img.shape[2], 0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"t={tp:02d}", fontsize=11)
        fig.tight_layout(); fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        w, h = fig.canvas.get_width_height()
        frames.append(buf.reshape(h, w, 4)[..., :3].copy()); plt.close(fig)
    imageio.mimsave("movement.gif", frames, duration=0.1, loop=0)
    print("saved movement.gif")


# ===========================================================================
# 4. NAPARI  (interactive; optional, guarded)
# ===========================================================================
def launch_napari(s: Sample):
    """Open napari with image + detections + tracks (shares the same Sample).
    Degrades gracefully if napari isn't installed or there's no display."""
    try:
        import napari
    except ImportError:
        print("napari not installed -- skipping viewer. "
              "Install with:  pip install \"napari[all]\"")
        return

    sz, sy, sx = s.scale
    scale4 = (1, sz, sy, sx)                                             # (t, z, y, x)
    points = np.column_stack([s.t, s.z, s.y, s.x]).astype(float)          # [t,z,y,x]
    tracks = np.column_stack([s.track, s.t, s.z, s.y, s.x]).astype(float) # [id,t,z,y,x]
    try:
        viewer = napari.Viewer()
        viewer.add_image(s.img, name="embryo", colormap="green",
                         scale=scale4, contrast_limits=(0, VMAX), rendering="mip")
        viewer.add_points(points, name="detections", size=6,
                          face_color="transparent", border_color="cyan", scale=scale4)
        viewer.add_tracks(tracks, name="tracks", scale=scale4)
        viewer.dims.ndisplay = 3
        napari.run()
    except Exception as e:
        print(f"napari could not open a window ({type(e).__name__}: {e}). "
              "This usually means no display is available (e.g. a headless server).")


# ===========================================================================
def main():
    s = load_sample()          # single modular load, shared by everything
    report(s)
    if MAKE_OVERLAY:      fig_overlay(s)
    if MAKE_FLOW_FIELD:   fig_flow_field(s)
    if MAKE_TRACKS_3D:    fig_tracks_3d(s)
    if MAKE_TRACKS_GIF:   fig_tracks_3d_gif(s)
    if MAKE_MOVEMENT_GIF: fig_movement_gif(s)
    if LAUNCH_NAPARI:     launch_napari(s)


if __name__ == "__main__":
    main()