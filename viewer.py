# Interactive napari viewer: image + detections + tracks for the loaded
# sample. Degrades gracefully if napari isn't installed or there's no display.
# Run: python3 viewer.py
import numpy as np

from explore_data import Sample, load_sample, iter_sample_paths, VMAX

BROWSE_ALL = True   # if True, open one viewer and page through every training
                     # sample with n/p keys, instead of just the default one


def launch_napari(s: Sample):
    try:
        import napari
    except ImportError:
        print("napari not installed -- skipping viewer. "
              "Install with:  pip install \"napari[all]\"")
        return

    sz, sy, sx = s.scale
    scale4 = (1, sz, sy, sx)                                              # (t, z, y, x)
    points = np.column_stack([s.t, s.z, s.y, s.x]).astype(float)          # [t,z,y,x]
    tracks = np.column_stack([s.track, s.t, s.z, s.y, s.x]).astype(float)  # [id,t,z,y,x]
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


def launch_napari_browser(root="data/train"):
    """One persistent viewer, paging through every sample with n/p keys.
    napari.run() blocks until the window closes, so this can't just loop
    launch_napari() per sample -- instead it swaps each layer's data in place
    on a keypress, the idiomatic napari pattern for browsing an image stack."""
    try:
        import napari
    except ImportError:
        print("napari not installed -- skipping viewer. "
              "Install with:  pip install \"napari[all]\"")
        return

    paths = list(iter_sample_paths(root))
    idx = [0]

    def show(viewer, i):
        s = load_sample(*paths[i])
        sz, sy, sx = s.scale
        scale4 = (1, sz, sy, sx)
        points = np.column_stack([s.t, s.z, s.y, s.x]).astype(float)
        tracks = np.column_stack([s.track, s.t, s.z, s.y, s.x]).astype(float)
        viewer.layers.clear()
        viewer.add_image(s.img, name="embryo", colormap="green",
                         scale=scale4, contrast_limits=(0, VMAX), rendering="mip")
        viewer.add_points(points, name="detections", size=6,
                          face_color="transparent", border_color="cyan", scale=scale4)
        viewer.add_tracks(tracks, name="tracks", scale=scale4)
        viewer.title = f"sample {i + 1}/{len(paths)}: {paths[i][1]}"

    try:
        viewer = napari.Viewer()

        @viewer.bind_key("n")
        def next_sample(viewer):
            idx[0] = (idx[0] + 1) % len(paths)
            show(viewer, idx[0])

        @viewer.bind_key("p")
        def prev_sample(viewer):
            idx[0] = (idx[0] - 1) % len(paths)
            show(viewer, idx[0])

        show(viewer, idx[0])
        viewer.dims.ndisplay = 3
        napari.run()
    except Exception as e:
        print(f"napari could not open a window ({type(e).__name__}: {e}). "
              "This usually means no display is available (e.g. a headless server).")


if __name__ == "__main__":
    if BROWSE_ALL:
        launch_napari_browser()
    else:
        launch_napari(load_sample())
