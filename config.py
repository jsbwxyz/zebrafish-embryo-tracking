# ============================================================================
# CONFIGURATION -- the single control panel for the whole tool.
# Edit paths/flags here; every other module imports from this file.
# ============================================================================

# --- data location ---
IMAGE_ZARR = "data/train/6bba_0c7fa718.zarr/0"   # (T,Z,Y,X) array; must end in /0
GEFF       = "data/train/6bba_0c7fa718.geff"     # graph dir (nodes/ and edges/)
SCALE      = (1.625, 0.40625, 0.40625)           # physical (z,y,x) voxel size -> µm

# --- display ---
VMAX       = 800                                 # image display ceiling
OVERLAY_TP = [0, 25, 50, 75]                     # frames for the overlay figure
COLOR_BY   = "cell"                              # 3D tracks: "cell" or "time"

# --- which outputs to produce ---
MAKE_OVERLAY      = True
MAKE_FLOW_FIELD   = True
MAKE_TRACKS_3D    = True
MAKE_TRACKS_GIF   = True        # slow (renders many frames)
MAKE_MOVEMENT_GIF = True        # slow (one frame per timepoint)
LAUNCH_NAPARI     = True         # interactive viewer; needs napari + a display
