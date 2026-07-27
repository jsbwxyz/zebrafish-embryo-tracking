# Project Handoff — Zebrafish Embryo Cell Tracking

> Paste this file (or point Claude Code at it) to catch a new session up.
> It captures the project, the code, the key concepts, and the immediate next task.

---

## 1. What this project is

A Kaggle competition: **Biohub – Cell Tracking During Development.** Goal: detect
cells in 3D+time microscopy of fluorescently labeled **zebrafish embryos**, link
them across time, and identify **cell divisions** to reconstruct lineages. It is a
**Code Competition** (notebook reruns on a hidden, embryo-disjoint test set) with a
very tight submission budget (treat it as **1 final submission**). Also serving as a
term project / proposal.

## 2. Data format

- **Image volume**: a `.zarr` v3 store. The array is a multiscale group; the real
  data is at subpath `0/`. Shape `(T, Z, Y, X)`, typically `(100, 64, 256, 256)`,
  `uint16`. One chunk per timepoint. **Path must end in `/0`.**
- **Ground truth**: a `.geff` store (also Zarr-based). Contains
  `nodes/ids`, `nodes/props/{t,z,y,x}/values` (integer voxel centroids), and
  `edges/ids` (shape `(N,2)` = `(source_id, target_id)`).
- **Physical voxel scale (µm)**: `z=1.625, y=0.40625, x=0.40625`. This is **4:1
  anisotropic** (z is ~4x coarser). ALL distances must be computed in microns, not
  voxels, or linking/eval breaks.
- **Annotations are SPARSE** — not every cell in every frame is labeled. The metric
  accounts for this and penalizes over-predicting node count.
- Folder names: `{embryo_id}_{fov}`. Train/test are **embryo-disjoint**.

## 3. The task / submission

Output a graph: **nodes** (one cell detection = a centroid at one timepoint) and
**edges** (link the same cell between consecutive frames). A **division** = a node
with two outgoing edges. Final submission is a **flat CSV** of node rows and edge
rows (not GEFF). Decomposes into three sub-tasks: **detection → linking → division
detection.**

## 4. The scoring metric (build this locally — it's the only feedback)

- **Edge Jaccard**: per-timepoint bipartite matching (Hungarian) of predicted→GT
  nodes on scaled centroid distance, **max 7.0 µm**. A predicted edge is a TP when
  BOTH endpoints match GT nodes AND those two GT nodes are connected by a GT edge.
  `Jaccard = TP/(TP+FP+FN)`, with a penalty for over-predicting node count.
- **Division Jaccard**: for each GT division, check the predicted graph has a
  connected component covering the parent and touching BOTH daughter lineages.
  Micro-averaged.

## 5. The current code (what exists)

Seven modules — **data understanding / visualization only.** It works. Run:
`python3 explore_data.py` (from project root; set `LAUNCH_NAPARI=False` for a clean
headless test). Verified working: prints report, saves overlay/flow_field/tracks_3d PNGs.

- `config.py` — paths, SCALE, display flags. Currently points at ONE hardcoded
  sample (`data/train/6bba_0c7fa718.*`). No file iteration anywhere.
- `data.py` — **THE CORE.** `Sample` dataclass + `load_sample()`. Loads image
  (lazy zarr) + graph, and has the two load-bearing pieces (see §6).
- `report.py` — prints numeric characterization.
- `figures.py` — static figures: overlay (detections on z-MIP), flow field, 3D tracks.
- `animations.py` — rotating 3D GIF + movement movie (slow; off by default).
- `viewer.py` — napari launcher (guarded; needs display).
- `explore_data.py` — entry point, wires it together behind flags.

## 6. The TWO load-bearing concepts (keep these in any rewrite)

1. **Union-find recovers cells from edges** (`_assign_tracks` in `data.py`). GEFF
   gives edges as individual `(source,dest)` pairs; union-find groups chains of
   linked detections into one track id per cell. This is the only "tracking" logic
   in the current code, and it's the inverse of what the real pipeline must do.
2. **Voxel → micron conversion** (`Sample.phys()` / `Sample.steps()`). Multiplies
   coords by SCALE so the 4:1 anisotropy doesn't corrupt distances. Everything
   spatial depends on this.

## 7. Key facts learned about the sample

- One training sample: 704 detections, **45 distinct cells** (tracks), 659 edges,
  100 timepoints. ~7 cells/frame (sparse — many real cells unlabeled).
- **0 cell divisions** in this crop → it does NOT test lineage. Need a
  division-containing sample before trusting any division logic.
- Motion: median step **3.35 µm/frame**, 95th pct **8.33 µm**, directional
  coherence **R=0.72** (coherent drift → nearest-neighbor linking is viable, and a
  constant-velocity motion model is reasonable). Note 8.33 sits just under the 7 µm
  match tolerance — relevant to linking radius.

## 8. The three-model plan (for the proposal)

- **Baseline**: LoG blob detection (`skimage.feature.blob_log`, supports 3D) +
  linear-assignment linking (`scipy.optimize.linear_sum_assignment`). Training-free,
  fast, sets the floor. LoG chosen over DoG (speed approx, not needed yet) and DoH
  (2D-only, weak on small blobs).
- **Best**: learned 3D detector — StarDist (native 3D, star-convex, anisotropy-aware,
  great for touching nuclei) or Cellpose (flow-field, shape-agnostic). For THIS data
  (round nuclei) StarDist fits better. Both output masks → reduce to centroids.
- **Experimental**: V-JEPA 2 / 2.1 (self-supervised video; 2.1 = dense temporally
  consistent features). FENCED OFF — high risk: natural-video domain gap, 2D→3D
  extension, compute/no-internet limits, doesn't detect on its own (needs a head),
  hard to validate on 1 submission. Weights are CC BY-NC-ND (non-commercial); rules
  have a carve-out so winning wouldn't force open-sourcing them, but it's friction.

**Shared pipeline design**: define a detector interface `frame → centroids`. LoG
returns points directly; Cellpose/StarDist return masks → take centroids
(`regionprops`/`center_of_mass`); JEPA needs a trained head. Everything downstream
(**linking, division logic, CSV output, evaluation**) is IDENTICAL across models.

## 9. NOT yet built (the real work)

- The **evaluation harness** (7 µm matcher, edge Jaccard, division Jaccard). #1 priority.
- **Embryo-disjoint validation split** (group by embryo_id prefix).
- Multi-sample / **directory-globbing** data handling (current code = 1 hardcoded sample).
- The actual detector, linker, division logic, CSV writer.

## 10. IMMEDIATE NEXT TASK (why this handoff exists)

**Simplify the existing 7-file code into ONE short, readable file for
understanding** (not for features). Two options discussed:
- **Option A (preferred for learning)**: strip to essentials — load sample → key
  stats → maybe one overlay figure. Drop GIFs, napari, flow-field extras, palette
  shuffling. ~60–80 lines where every line earns its place.
- **Option B**: keep all features, consolidate into one heavily-commented file.

KEEP regardless: the union-find (§6.1) and the voxel→micron conversion (§6.2) — those
are the concepts worth understanding. The full 7-file version is already saved, so
trimming a teaching copy is safe.

User's Python/NumPy comfort: intermediate — explain zarr/dataclass/union-find bits
as they come up, don't assume deep familiarity.
