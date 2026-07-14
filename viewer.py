# ============================================================================
# NAPARI -- interactive 3D+time viewer. Optional and guarded.
# ============================================================================
import numpy as np

from config import VMAX
from data import Sample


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
    scale4 = (1, sz, sy, sx)                                              # (t, z, y, x)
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
