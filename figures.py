# ============================================================================
# STATIC FIGURES -- overlay, flow field, 3D tracks. All take the shared Sample.
# ============================================================================
import matplotlib
matplotlib.use("Agg")               # headless; writes PNGs (does not affect napari)
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (enables 3D projection)

from config import VMAX, OVERLAY_TP, COLOR_BY
from data import Sample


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


def draw_tracks_3d(ax, s: Sample, pal):
    """Shared drawing for the static 3D figure and its rotating GIF (see animations.py)."""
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
    p = draw_tracks_3d(ax, s, pal)
    if COLOR_BY == "time":
        fig.colorbar(p, ax=ax, shrink=0.6, pad=0.1).set_label("timepoint")
    ax.view_init(elev=18, azim=-60)
    fig.tight_layout(); fig.savefig("tracks_3d.png", dpi=120, bbox_inches="tight")
    plt.close(fig); print("saved tracks_3d.png")
