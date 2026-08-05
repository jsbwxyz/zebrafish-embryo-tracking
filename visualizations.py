# Extra matplotlib figures beyond the overlay in explore_data.py: a flow field
# (per-step displacement vectors), cell tracks in 3D physical space, and (off
# by default, slow) a rotating 3D GIF + a movement movie.
# Run: python3 visualizations.py
from collections import defaultdict

from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (enables 3D projection)
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from explore_data import Sample, load_sample, VMAX

COLOR_BY          = "cell"   # 3D tracks: "cell" or "time"
MAKE_TRACKS_GIF   = True    # slow: renders 45 rotated frames
MAKE_MOVEMENT_GIF = True    # slow: renders one frame per timepoint
GIF_FRAME_DURATION = 0.20    # seconds/frame for both GIFs -- lower = faster


def phys(s: Sample):
    """Detection coords in physical units (µm): X, Y, Z. See explore_data.py
    for why this scaling (z ~4x coarser than x/y) matters for every distance."""
    sz, sy, sx = s.scale
    return s.x * sx, s.y * sy, s.z * sz


def steps(s: Sample):
    """Per-edge displacement (µm), with source positions and speed."""
    X, Y, Z = phys(s)
    src_x, src_y, st = [], [], []
    for a, b in s.eid:
        i, j = s.id2i.get(int(a)), s.id2i.get(int(b))
        if i is None or j is None:
            continue
        src_x.append(X[i]); src_y.append(Y[i])
        st.append((X[j] - X[i], Y[j] - Y[i], Z[j] - Z[i]))
    st = np.array(st)
    return np.array(src_x), np.array(src_y), st, np.linalg.norm(st, axis=1)


def cell_palette(s: Sample, seed=0):
    """One distinct, reproducible color per cell (shuffled so neighbors differ)."""
    rng = np.random.default_rng(seed)
    pal = plt.cm.gist_ncar(np.linspace(0.02, 0.98, s.ncells))
    rng.shuffle(pal)
    return pal


def fig_flow_field(s: Sample):
    src_x, src_y, st, spd = steps(s)
    fig, ax = plt.subplots(figsize=(7, 7))
    q = ax.quiver(src_x, src_y, st[:, 0], st[:, 1], spd,
                  cmap="plasma", angles="xy", scale_units="xy", scale=1, width=0.004)
    fig.colorbar(q, ax=ax, shrink=0.7).set_label("step speed (µm/frame)")
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)"); ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title("Per-step displacement field (arrow = frame-to-frame motion)")
    fig.tight_layout(); fig.savefig("flow_field.png", dpi=120, bbox_inches="tight")
    plt.close(fig); print("saved flow_field.png")


def _draw_tracks_3d(ax, s: Sample, pal):
    """Shared drawing for the static 3D figure and its rotating GIF below."""
    X, Y, Z = phys(s)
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
    pal = cell_palette(s)
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    p = _draw_tracks_3d(ax, s, pal)
    if COLOR_BY == "time":
        fig.colorbar(p, ax=ax, shrink=0.6, pad=0.1).set_label("timepoint")
    ax.view_init(elev=18, azim=-60)
    fig.tight_layout(); fig.savefig("tracks_3d.png", dpi=120, bbox_inches="tight")
    plt.close(fig); print("saved tracks_3d.png")


def _capture_rgb(fig):
    """Render the current figure to an (H, W, 3) uint8 array for a GIF frame."""
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    w, h = fig.canvas.get_width_height()
    return buf.reshape(h, w, 4)[..., :3].copy()


def fig_tracks_3d_gif(s: Sample):
    """Same 3D tracks figure, rotated a full turn -- one frame per 8 degrees."""
    import imageio.v2 as imageio
    pal = cell_palette(s)
    frames = []
    for azim in range(0, 360, 8):
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection="3d")
        _draw_tracks_3d(ax, s, pal)
        ax.view_init(elev=18, azim=azim)
        fig.tight_layout()
        frames.append(_capture_rgb(fig))
        plt.close(fig)
    imageio.mimsave("tracks_3d.gif", frames, duration=GIF_FRAME_DURATION, loop=0)
    print("saved tracks_3d.gif")


def fig_movement_gif(s: Sample):
    """MIP movie: one frame per timepoint, with a short motion trail per cell."""
    import imageio.v2 as imageio
    pal = cell_palette(s)
    by_track = defaultdict(list)
    for i in range(len(s.t)):
        by_track[s.track[i]].append((s.t[i], s.x[i], s.y[i]))
    for seq in by_track.values():
        seq.sort()

    TRAIL, frames = 8, []
    for tp in range(s.img.shape[0]):
        fig, ax = plt.subplots(figsize=(5.2, 5.2))
        ax.imshow(s.img[tp].max(0), cmap="gray", vmin=0, vmax=VMAX)
        for k, seq in by_track.items():
            pts = [(xx, yy) for (tt, xx, yy) in seq if tp - TRAIL < tt <= tp]
            if len(pts) >= 2:
                pts = np.array(pts)
                ax.plot(pts[:, 0], pts[:, 1], color=pal[k], lw=1.6, alpha=0.9)
        m = s.t == tp
        ax.scatter(s.x[m], s.y[m], s=40, facecolors="none",
                   edgecolors=pal[s.track[m]], linewidths=1.8)
        ax.set_xlim(0, s.img.shape[3]); ax.set_ylim(s.img.shape[2], 0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"t={tp:02d}", fontsize=11)
        fig.tight_layout()
        frames.append(_capture_rgb(fig))
        plt.close(fig)
    imageio.mimsave("movement.gif", frames, duration=GIF_FRAME_DURATION, loop=0)
    print("saved movement.gif")


if __name__ == "__main__":
    matplotlib.use("Agg")   # headless when run as a script; leaves a notebook's backend alone
    s = load_sample()
    fig_flow_field(s)
    fig_tracks_3d(s)
    if MAKE_TRACKS_GIF:
        fig_tracks_3d_gif(s)
    if MAKE_MOVEMENT_GIF:
        fig_movement_gif(s)
