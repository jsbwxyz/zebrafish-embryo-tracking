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


def physical_coords(sample: Sample):
    """Detection coords in physical units (µm): x, y, z. See explore_data.py
    for why this scaling (z ~4x coarser than x/y) matters for every distance."""
    scale_z, scale_y, scale_x = sample.scale
    return sample.x_voxels * scale_x, sample.y_voxels * scale_y, sample.z_voxels * scale_z


def displacement_steps(sample: Sample):
    """Per-edge displacement (µm), with source positions and speed."""
    x_microns, y_microns, z_microns = physical_coords(sample)
    source_x, source_y, displacements = [], [], []
    for source_id, dest_id in sample.edge_ids:
        source_row, dest_row = sample.id_to_index.get(int(source_id)), sample.id_to_index.get(int(dest_id))
        if source_row is None or dest_row is None:
            continue
        source_x.append(x_microns[source_row]); source_y.append(y_microns[source_row])
        displacements.append((x_microns[dest_row] - x_microns[source_row],
                               y_microns[dest_row] - y_microns[source_row],
                               z_microns[dest_row] - z_microns[source_row]))
    displacements = np.array(displacements)
    return np.array(source_x), np.array(source_y), displacements, np.linalg.norm(displacements, axis=1)


def cell_palette(sample: Sample, seed=0):
    """One distinct, reproducible color per cell (shuffled so neighbors differ)."""
    rng = np.random.default_rng(seed)
    palette = plt.cm.gist_ncar(np.linspace(0.02, 0.98, sample.cell_count))
    rng.shuffle(palette)
    return palette


def fig_flow_field(sample: Sample, ax=None):
    """Draws into `ax` if given (for combining into a shared figure); otherwise
    creates its own standalone figure and saves it to flow_field.png as before."""
    standalone = ax is None
    source_x, source_y, displacements, speed = displacement_steps(sample)
    if standalone:
        fig, ax = plt.subplots(figsize=(7, 7))
    else:
        fig = ax.figure
    quiver_plot = ax.quiver(source_x, source_y, displacements[:, 0], displacements[:, 1], speed,
                            cmap="plasma", angles="xy", scale_units="xy", scale=1, width=0.004)
    fig.colorbar(quiver_plot, ax=ax, shrink=0.7).set_label("step speed (µm/frame)")
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)"); ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title("Per-step displacement field (arrow = frame-to-frame motion)")
    if standalone:
        fig.tight_layout(); fig.savefig("flow_field.png", dpi=120, bbox_inches="tight")
        plt.close(fig); print("saved flow_field.png")


def _draw_tracks_3d(ax, sample: Sample, palette):
    """Shared drawing for the static 3D figure and its rotating GIF below."""
    x_microns, y_microns, z_microns = physical_coords(sample)
    if COLOR_BY == "cell":
        edge_color = lambda row: palette[sample.track[row]]
        node_color, cmap = palette[sample.track], None
    else:
        edge_color = lambda row: "0.6"
        node_color, cmap = sample.timepoints, "viridis"
    for source_id, dest_id in sample.edge_ids:
        source_row, dest_row = sample.id_to_index.get(int(source_id)), sample.id_to_index.get(int(dest_id))
        if source_row is None or dest_row is None:
            continue
        ax.plot([x_microns[source_row], x_microns[dest_row]],
                [y_microns[source_row], y_microns[dest_row]],
                [z_microns[source_row], z_microns[dest_row]],
                color=edge_color(source_row), linewidth=1.0, alpha=0.8)
    scatter_plot = ax.scatter(x_microns, y_microns, z_microns, c=node_color, cmap=cmap, s=16, depthshade=False)
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)"); ax.set_zlabel("z (µm)")
    title = f"{sample.cell_count} cells, each a distinct color" if COLOR_BY == "cell" else "color = time"
    ax.set_title(f"Cell tracks in 3D — {title}")
    return scatter_plot


def fig_tracks_3d(sample: Sample, ax=None):
    """Draws into `ax` if given (must have projection='3d'); otherwise creates
    its own standalone figure and saves it to tracks_3d.png as before."""
    standalone = ax is None
    palette = cell_palette(sample)
    if standalone:
        fig = plt.figure(figsize=(8, 7))
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure
    scatter_plot = _draw_tracks_3d(ax, sample, palette)
    if COLOR_BY == "time":
        fig.colorbar(scatter_plot, ax=ax, shrink=0.6, pad=0.1).set_label("timepoint")
    ax.view_init(elev=18, azim=-60)
    if standalone:
        fig.tight_layout(); fig.savefig("tracks_3d.png", dpi=120, bbox_inches="tight")
        plt.close(fig); print("saved tracks_3d.png")


def _capture_rgb(fig):
    """Render the current figure to an (H, W, 3) uint8 array for a GIF frame."""
    fig.canvas.draw()
    buffer = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    width, height = fig.canvas.get_width_height()
    return buffer.reshape(height, width, 4)[..., :3].copy()


def fig_tracks_3d_gif(sample: Sample):
    """Same 3D tracks figure, rotated a full turn -- one frame per 8 degrees."""
    import imageio.v2 as imageio
    palette = cell_palette(sample)
    frames = []
    for azimuth in range(0, 360, 8):
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection="3d")
        _draw_tracks_3d(ax, sample, palette)
        ax.view_init(elev=18, azim=azimuth)
        fig.tight_layout()
        frames.append(_capture_rgb(fig))
        plt.close(fig)
    imageio.mimsave("tracks_3d.gif", frames, duration=GIF_FRAME_DURATION, loop=0)
    print("saved tracks_3d.gif")


def fig_movement_gif(sample: Sample):
    """MIP movie: one frame per timepoint, with a short motion trail per cell."""
    import imageio.v2 as imageio
    palette = cell_palette(sample)
    points_by_track = defaultdict(list)
    for row in range(len(sample.timepoints)):
        points_by_track[sample.track[row]].append(
            (sample.timepoints[row], sample.x_voxels[row], sample.y_voxels[row]))
    for track_points in points_by_track.values():
        track_points.sort()

    TRAIL, frames = 8, []
    for timepoint in range(sample.image.shape[0]):
        fig, ax = plt.subplots(figsize=(5.2, 5.2))
        ax.imshow(sample.image[timepoint].max(0), cmap="gray", vmin=0, vmax=VMAX)
        for track_id, track_points in points_by_track.items():
            trail_points = [(point_x, point_y) for (point_t, point_x, point_y) in track_points
                            if timepoint - TRAIL < point_t <= timepoint]
            if len(trail_points) >= 2:
                trail_points = np.array(trail_points)
                ax.plot(trail_points[:, 0], trail_points[:, 1], color=palette[track_id], lw=1.6, alpha=0.9)
        mask = sample.timepoints == timepoint
        ax.scatter(sample.x_voxels[mask], sample.y_voxels[mask], s=40, facecolors="none",
                   edgecolors=palette[sample.track[mask]], linewidths=1.8)
        ax.set_xlim(0, sample.image.shape[3]); ax.set_ylim(sample.image.shape[2], 0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"t={timepoint:02d}", fontsize=11)
        fig.tight_layout()
        frames.append(_capture_rgb(fig))
        plt.close(fig)
    imageio.mimsave("movement.gif", frames, duration=GIF_FRAME_DURATION, loop=0)
    print("saved movement.gif")


if __name__ == "__main__":
    matplotlib.use("Agg")   # headless when run as a script; leaves a notebook's backend alone
    sample = load_sample()
    fig_flow_field(sample)
    fig_tracks_3d(sample)
    if MAKE_TRACKS_GIF:
        fig_tracks_3d_gif(sample)
    if MAKE_MOVEMENT_GIF:
        fig_movement_gif(sample)
