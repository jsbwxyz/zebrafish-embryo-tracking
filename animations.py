# ============================================================================
# ANIMATIONS -- rotating 3D tracks, and the MIP movement movie. Both slow.
# ============================================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
from collections import defaultdict

from config import VMAX
from data import Sample
from figures import draw_tracks_3d          # reuse the same 3D drawing


def fig_tracks_3d_gif(s: Sample):
    import imageio.v2 as imageio
    pal = s.cell_palette()
    frames = []
    for azim in range(0, 360, 8):
        fig = plt.figure(figsize=(6, 5)); ax = fig.add_subplot(111, projection="3d")
        draw_tracks_3d(ax, s, pal); ax.view_init(elev=18, azim=azim)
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
