# ============================================================================
# NUMERIC CHARACTERIZATION -- the design-relevant facts, printed.
# ============================================================================
from collections import Counter
import numpy as np

from data import Sample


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
