# ============================================================================
# ENTRY POINT for the cell detect / track / link data-understanding tool.
#
# This file only orchestrates. The real code lives in:
#   config.py       paths, scale, display settings, output flags
#   data.py         Sample + load_sample()  (the modular loader)
#   report.py       numeric characterization
#   figures.py      static figures (overlay, flow field, 3D tracks)
#   animations.py   rotating 3D + movement movies
#   viewer.py       napari launcher
#
# Run:  python3 explore_data.py     (from your project root)
# ============================================================================
from config import (MAKE_OVERLAY, MAKE_FLOW_FIELD, MAKE_TRACKS_3D,
                    MAKE_TRACKS_GIF, MAKE_MOVEMENT_GIF, LAUNCH_NAPARI)
from data import load_sample
from report import report
from figures import fig_overlay, fig_flow_field, fig_tracks_3d
from animations import fig_tracks_3d_gif, fig_movement_gif
from viewer import launch_napari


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
