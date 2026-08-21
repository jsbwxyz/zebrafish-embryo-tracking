# V-JEPA2 detection head: turns the frozen backbone's dense per-patch features into
# a per-timepoint cell-center heatmap. No walkthrough/narrative value (model/training
# machinery, same rationale as gpu_detection.py) -- imported by both the notebook's
# JEPA section and evaluation/jepa_evaluation.py.
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.ndimage import maximum_filter

PATCH_SIZE_PX = 16      # pixels per patch side -- matches model.config.patch_size
TUBELET_SIZE = 2        # frames grouped per temporal token -- matches model.config.tubelet_size
FRAMES_PER_CLIP = 64    # matches the checkpoint's fpc64
GRID_SIZE = 256 // PATCH_SIZE_PX          # 16 patches per spatial side
N_TEMPORAL = FRAMES_PER_CLIP // TUBELET_SIZE   # 32 temporal groups per clip


class DetectionHead(nn.Module):
    """Tiny per-patch head: 1024-dim V-JEPA2 feature -> 1 cell-center-likelihood logit.
    Backbone stays frozen; only this head's params are ever trained."""

    def __init__(self, hidden_dim=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, features):
        # features: (..., hidden_dim) -> (..., 1) -> squeeze to (...)
        return self.net(features).squeeze(-1)


def mip_clip(normalized_volume, start=0, n_frames=FRAMES_PER_CLIP):
    """(T,Z,Y,X) normalized volume -> (n_frames, Y, X, 3) clip: max-intensity
    projection over Z per timepoint, grayscale repeated across 3 channels."""
    mips = normalized_volume[start:start + n_frames].max(axis=1)   # (n_frames, Y, X)
    return np.repeat(mips[..., np.newaxis], 3, axis=-1)


def extract_clip_features(model, processor, clip, device):
    """One clip through the frozen backbone -> per-patch features reshaped to
    (N_TEMPORAL, GRID_SIZE, GRID_SIZE, hidden_dim)."""
    inputs = processor(clip, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    hidden = outputs.last_hidden_state[0]   # (N_TEMPORAL * GRID_SIZE * GRID_SIZE, hidden_dim)
    hidden_dim = hidden.shape[-1]
    return hidden.reshape(N_TEMPORAL, GRID_SIZE, GRID_SIZE, hidden_dim)


def build_heatmap_target(patch_rows, patch_cols, temporal_groups, sigma=1.0):
    """Gaussian-blob targets at each labeled centroid's patch-grid bin (CenterNet-style)
    -> one (N_TEMPORAL, GRID_SIZE, GRID_SIZE) heatmap.
    Known limitation (flagged in docs/JEPA_Detection_Head_Proposal.docx, not solved):
    since ground truth is sparse, "far from any label" is treated as confirmed
    background rather than "unknown" -- same class of accepted gap as this project's
    other flagged-but-not-fixed limitations (bipartite node matching, division window)."""
    heatmap = np.zeros((N_TEMPORAL, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    rr, cc = np.meshgrid(np.arange(GRID_SIZE), np.arange(GRID_SIZE), indexing="ij")
    for t_group, row, col in zip(temporal_groups, patch_rows, patch_cols):
        if not (0 <= t_group < N_TEMPORAL):
            continue
        gaussian = np.exp(-((rr - row) ** 2 + (cc - col) ** 2) / (2 * sigma ** 2))
        heatmap[t_group] = np.maximum(heatmap[t_group], gaussian)
    return heatmap


def detections_from_heatmap(heatmap, sample, clip_start_t, threshold=None, threshold_k=2.0):
    """Local-maxima peak-finding on a predicted (N_TEMPORAL, GRID_SIZE, GRID_SIZE)
    heatmap -> a detections table in the same det_id/t/z_voxels/y_voxels/x_voxels/
    z_microns/y_microns/x_microns schema as log_detections/cellpose_detections, so
    link_detections()/match_to_ground_truth()/edge_jaccard()/division_jaccard() all
    apply unchanged. z is lost (detection runs on a z-collapsed MIP) -- placeholder
    z_voxels is the volume's mid-plane, flagged as a known limitation in the design doc.
    Time is coarser too: one temporal token covers TUBELET_SIZE=2 real frames, so each
    detected patch is emitted as a held value at *both* real frames of its tubelet (same
    coordinates, two rows) rather than only the first -- otherwise every odd real
    timepoint would have zero detections and link_detections()'s t/t+1 adjacency check
    would never find two consecutive frames both populated, silently producing zero
    predicted edges. A within-tubelet link (a detection to its own same-position
    duplicate) is a legitimate, if trivial, "no motion perceived" edge -- a real
    consequence of this model's coarser time resolution, not a bug to hide.

    threshold defaults to an adaptive per-heatmap value (mean + threshold_k std) rather
    than a fixed absolute number: even with `centernet_focal_loss` correcting the class
    imbalance, how close a lightly-trained head's raw outputs get to the Gaussian
    target's peak of 1.0 still varies run to run, so a fixed absolute threshold tuned
    for one training run can silently break for another. Pass an explicit threshold
    to override."""
    scale_z, scale_y, scale_x = sample.scale
    mid_z = sample.image.shape[1] / 2   # image shape is (T,Z,Y,X); no per-cell z info survives the MIP
    if threshold is None:
        threshold = heatmap.mean() + threshold_k * heatmap.std()

    rows, det_id = [], 0
    for t_group in range(heatmap.shape[0]):
        frame = heatmap[t_group]
        is_local_max = frame == maximum_filter(frame, size=3)
        for row, col in zip(*np.where(is_local_max & (frame >= threshold))):
            y = (row + 0.5) * PATCH_SIZE_PX   # patch center, in pixel/voxel coords
            x = (col + 0.5) * PATCH_SIZE_PX
            for t in range(clip_start_t + t_group * TUBELET_SIZE,
                            clip_start_t + (t_group + 1) * TUBELET_SIZE):
                rows.append({
                    "det_id": det_id, "t": t,
                    "z_voxels": mid_z, "y_voxels": y, "x_voxels": x,
                    "z_microns": mid_z * scale_z, "y_microns": y * scale_y, "x_microns": x * scale_x,
                })
                det_id += 1
    return pd.DataFrame(rows, columns=["det_id", "t", "z_voxels", "y_voxels", "x_voxels",
                                        "z_microns", "y_microns", "x_microns"])


def pool_training_targets(samples, max_t=FRAMES_PER_CLIP):
    """For each sample, its own ground-truth centroids within the first 64 timepoints
    (one clip's worth), converted to patch-grid/temporal-group bin coordinates --
    training only ever sees a sample's first clip, same simplification as the trial
    forward pass's dropped-leftover-36 decision."""
    for sample in samples:
        mask = sample.timepoints < max_t
        if not mask.any():
            continue
        patch_rows = (sample.y_voxels[mask] // PATCH_SIZE_PX).astype(int)
        patch_cols = (sample.x_voxels[mask] // PATCH_SIZE_PX).astype(int)
        temporal_groups = (sample.timepoints[mask] // TUBELET_SIZE).astype(int)
        yield sample, patch_rows, patch_cols, temporal_groups


def normalize_volume(sample):
    """Same percentile-clip recipe as the notebook's shared normalization step."""
    volume = sample.image[:]
    p_low, p_high = np.percentile(volume, [1, 99])
    return (np.clip(volume, p_low, p_high) - p_low) / (p_high - p_low)


def centernet_focal_loss(pred_logits, target, alpha=2.0, beta=4.0, eps=1e-6):
    """CenterNet-style penalty-reduced pixel-wise focal loss (Law & Deng, CornerNet),
    replacing plain MSE to fix the severe class imbalance in `build_heatmap_target`'s
    output (positives are a tiny fraction of the 8192 patches per clip). MSE's
    minimum-loss solution is "predict near-zero everywhere," which is why the model
    was barely detecting anything; this loss down-weights the overwhelming easy
    negatives and up-weights the rare positives instead. `pred_logits` are the head's
    raw (pre-sigmoid) output; `target` is the Gaussian heatmap in [0, 1]."""
    pred = torch.sigmoid(pred_logits).clamp(eps, 1 - eps)
    pos_mask = (target == 1).float()
    neg_mask = 1.0 - pos_mask
    neg_weights = torch.pow(1 - target, beta)

    pos_loss = torch.log(pred) * torch.pow(1 - pred, alpha) * pos_mask
    neg_loss = torch.log(1 - pred) * torch.pow(pred, alpha) * neg_weights * neg_mask

    num_pos = pos_mask.sum()
    pos_loss, neg_loss = pos_loss.sum(), neg_loss.sum()
    return -neg_loss if num_pos == 0 else -(pos_loss + neg_loss) / num_pos


def train_head(model, processor, device, samples, epochs=3, lr=1e-3, progress_every=20):
    """Backbone stays frozen (extract_clip_features runs under no_grad); only the
    head's params get an optimizer. samples must be re-iterable (a list, not a
    one-shot generator) since it's walked once per epoch."""
    head = DetectionHead().to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = centernet_focal_loss
    history = []
    for epoch in range(epochs):
        head.train()
        epoch_loss, n = 0.0, 0
        for i, (sample, patch_rows, patch_cols, temporal_groups) in enumerate(pool_training_targets(samples)):
            normalized = normalize_volume(sample)
            clip = mip_clip(normalized)
            features = extract_clip_features(model, processor, clip, device)
            target = torch.from_numpy(
                build_heatmap_target(patch_rows, patch_cols, temporal_groups)
            ).to(device)

            pred = head(features)
            loss = loss_fn(pred, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n += 1
            if i % progress_every == 0:
                print(f"epoch {epoch} sample {i}: loss={loss.item():.4f}")
        mean_loss = epoch_loss / max(n, 1)
        history.append(mean_loss)
        print(f"epoch {epoch} mean loss: {mean_loss:.4f}")
    head.eval()
    return head, history
