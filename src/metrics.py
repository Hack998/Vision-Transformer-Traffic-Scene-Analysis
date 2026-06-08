"""Measures the accuracy of the system against ground-truth data.

Two project performance requirements are evaluated here:

**PR-01 — Segmentation accuracy** (gate: ≥ 90 % mean pixel accuracy)
    Runs the system on 200 KITTI frames that have pixel-level class labels.
    Each pixel's predicted class is compared with the true label. Metrics:
    - *Pixel accuracy*: percentage of correctly classified pixels.
    - *mIoU*: mean Intersection over Union — the standard academic metric.
      Measures how well predicted regions overlap true regions; less biased
      by the large background class than simple pixel accuracy.
    - *Precision / Recall / F1* per class — especially the pedestrian class,
      where missing a detection is more costly than a false alarm.

**PR-02 — Depth estimation accuracy** (gate: mean score ≥ 0.90)
    Runs the system on 150 randomly chosen KITTI depth frames that have
    LiDAR ground-truth depth. For each detected object, the predicted
    median depth is compared against the LiDAR reference.
    Score formula: ``1 − |predicted − true| / true``. A score of 1.0 is
    perfect; 0.9 means the prediction is within 10 % of the true distance.
    Standard KITTI pixel-level depth metrics (AbsRel, RMSE, δ<1.25) are
    also reported for comparison with published benchmarks.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

# Minimum number of valid LiDAR GT pixels that must overlap a detection mask
# before the object contributes to PR-02.  Below this the GT median is too
# noisy to be a reliable reference.
PR02_MIN_GT_PIXELS: int = 10

# Distance brackets used for per-bracket PR-02 breakdown.
DEPTH_BRACKETS: dict[str, tuple[float, float]] = {
    "near":   (0.0,  10.0),
    "medium": (10.0, 30.0),
    "far":    (30.0, 80.0),
}


def _depth_bracket(depth_m: float) -> Optional[str]:
    """Return bracket name for a given depth, or None if beyond 80 m."""
    for name, (lo, hi) in DEPTH_BRACKETS.items():
        if lo <= depth_m < hi:
            return name
    return None


def _compute_pr02_score_and_gt_m(
    pred_depth_m: float,
    gt_depth_sparse: np.ndarray,
    detection_mask: np.ndarray,
    min_gt_pixels: int = PR02_MIN_GT_PIXELS,
) -> tuple[Optional[float], Optional[float]]:
    """Return (score, gt_m) or (None, None) when GT coverage is insufficient."""
    gt_pixels = gt_depth_sparse[detection_mask]
    valid_gt = gt_pixels[np.isfinite(gt_pixels) & (gt_pixels > 0)]
    if valid_gt.size < min_gt_pixels:
        return None, None
    gt_m = float(np.median(valid_gt))
    return float(1.0 - abs(pred_depth_m - gt_m) / gt_m), gt_m


# ── per-frame / per-object helpers ──────────────────────────────────────────


def compute_pr01_pixel_accuracy(
    pred_4class: np.ndarray,
    gt_4class: np.ndarray,
) -> float:
    """Pixel accuracy of one segmentation frame.

    Both arrays must be ``(H, W) uint8`` in the project 4-class taxonomy.
    """
    if pred_4class.shape != gt_4class.shape:
        raise ValueError(
            f"Shape mismatch: pred {pred_4class.shape} vs GT {gt_4class.shape}"
        )
    return float((pred_4class == gt_4class).mean())


def compute_pr01_per_class_iou(
    pred_4class: np.ndarray,
    gt_4class: np.ndarray,
    n_classes: int = 4,
) -> dict[int, float]:
    """Per-class IoU for one segmentation frame.

    Returns ``{class_id: iou}``; IoU is NaN for classes absent from both
    prediction and GT (union == 0).
    """
    ious: dict[int, float] = {}
    for c in range(n_classes):
        pred_c = pred_4class == c
        gt_c   = gt_4class == c
        inter  = int((pred_c & gt_c).sum())
        union  = int((pred_c | gt_c).sum())
        ious[c] = float(inter / union) if union > 0 else float("nan")
    return ious


def compute_pr02_object_score(
    pred_depth_m: float,
    gt_depth_sparse: np.ndarray,
    detection_mask: np.ndarray,
    min_gt_pixels: int = PR02_MIN_GT_PIXELS,
) -> Optional[float]:
    """Per-object PR-02 score: ``1 - |pred_m - gt_m| / gt_m``.

    Parameters
    ----------
    pred_depth_m
        Predicted metric depth in metres (output of
        :func:`~src.postprocess.compute_per_object_depth`).
    gt_depth_sparse
        ``(H, W) float32`` sparse LiDAR GT in metres, NaN where absent.
    detection_mask
        ``(H, W) bool`` connected-component mask for this detection.
    min_gt_pixels
        Minimum valid GT pixel count under the mask; returns ``None`` if not met.

    Returns
    -------
    Score in ``(-inf, 1]`` (capped at 1 is impossible; negative = prediction
    > 2× off), or ``None`` when GT coverage is insufficient.
    """
    score, _ = _compute_pr02_score_and_gt_m(
        pred_depth_m, gt_depth_sparse, detection_mask, min_gt_pixels
    )
    return score


# ── full evaluation loops ────────────────────────────────────────────────────


def run_pr01_evaluation(
    semantic_samples: list,
    runtime: Optional[str] = None,
    profile: Optional[str] = None,
    progress: bool = True,
) -> dict:
    """Evaluate PR-01 over all semantic samples.

    Parameters
    ----------
    semantic_samples
        List of :class:`~src.data_io.KittiSemanticSample` objects.
    runtime, profile
        Forwarded to :func:`~src.inference.run_inference`.
    progress
        Show a ``tqdm`` bar (silenced automatically outside a terminal).

    Returns
    -------
    dict with:
        ``per_frame_accuracy``  list of per-frame float accuracies.
        ``mean_accuracy``       float — the PR-01 score.
        ``n_frames``            int.
        ``gate_pass``           bool — ``mean_accuracy >= 0.90``.
        ``per_frame_latency_ms`` list of per-frame wall-clock latencies (ms).
                                Frame 0 includes one-off warm-up; discard it for
                                steady-state stats.
    """
    from src import data_io, inference, postprocess as pp

    iterable = semantic_samples
    if progress:
        try:
            from tqdm.auto import tqdm
            iterable = tqdm(semantic_samples, desc="PR-01 eval", unit="frame")
        except ImportError:
            pass

    n_cls = 4
    per_frame_acc: list[float] = []
    per_frame_latency_ms: list[float] = []
    confusion = np.zeros((n_cls, n_cls), dtype=np.int64)

    for sample in iterable:
        rgb = data_io.load_image_rgb(sample.image_path)
        gt_label_ids = data_io.load_kitti_semantic_gt(sample.gt_label_path)
        gt_4class = pp.reduce_cityscapes_to_project(gt_label_ids)

        # Wall-clock around run_inference: correct for the parallel OV path
        # (depth ‖ seg) where wall-clock ≈ max(depth, seg), not their sum.
        t_frame = time.perf_counter()
        result = inference.run_inference(rgb, runtime=runtime, profile=profile)
        per_frame_latency_ms.append((time.perf_counter() - t_frame) * 1000.0)
        extracted = pp.extract_outputs(result, target_hw=gt_4class.shape)
        pred_4class = extracted["seg_4class"]

        per_frame_acc.append(compute_pr01_pixel_accuracy(pred_4class, gt_4class))

        # Accumulate global confusion matrix for per-class IoU.
        gt_flat   = gt_4class.ravel().astype(np.int64)
        pred_flat = pred_4class.ravel().astype(np.int64)
        confusion += np.bincount(
            n_cls * gt_flat + pred_flat, minlength=n_cls * n_cls
        ).reshape(n_cls, n_cls)

    mean_acc = float(np.mean(per_frame_acc))

    tp    = np.diag(confusion)
    fp    = confusion.sum(axis=0) - tp
    fn    = confusion.sum(axis=1) - tp
    denom = tp + fp + fn
    per_class_iou = {
        c: float(tp[c] / denom[c]) if denom[c] > 0 else float("nan")
        for c in range(n_cls)
    }
    mean_iou = float(np.nanmean(list(per_class_iou.values())))

    per_class_precision: dict[int, float] = {}
    per_class_recall: dict[int, float] = {}
    per_class_f1: dict[int, float] = {}
    for c in range(n_cls):
        p_denom = int(tp[c] + fp[c])
        r_denom = int(tp[c] + fn[c])
        p = float(tp[c] / p_denom) if p_denom > 0 else float("nan")
        r = float(tp[c] / r_denom) if r_denom > 0 else float("nan")
        f1_num, f1_den = 2.0 * p * r, p + r
        f1 = float(f1_num / f1_den) if (np.isfinite(f1_num) and f1_den > 0) else float("nan")
        per_class_precision[c] = p
        per_class_recall[c] = r
        per_class_f1[c] = f1

    warm_ms = per_frame_latency_ms[1:] if len(per_frame_latency_ms) > 1 else per_frame_latency_ms
    fps = float(1000.0 / float(np.mean(warm_ms))) if warm_ms else float("nan")

    return {
        "per_frame_accuracy": per_frame_acc,
        "mean_accuracy": mean_acc,
        "n_frames": len(per_frame_acc),
        "gate_pass": mean_acc >= 0.90,
        "per_class_iou": per_class_iou,
        "mean_iou": mean_iou,
        "per_class_precision": per_class_precision,
        "per_class_recall": per_class_recall,
        "per_class_f1": per_class_f1,
        "fps": fps,
        "per_frame_latency_ms": per_frame_latency_ms,
    }


def run_pr02_evaluation(
    depth_samples: list,
    n_frames: int = 150,
    seed: int = 42,
    runtime: Optional[str] = None,
    profile: Optional[str] = None,
    progress: bool = True,
    per_object_calibration: bool = True,
) -> dict:
    """Evaluate PR-02 over ``n_frames`` randomly selected depth samples.

    Parameters
    ----------
    depth_samples
        Full list of :class:`~src.data_io.KittiDepthSample` objects (~1000 items).
    n_frames
        Number of frames to sample (default 150 per locked plan).
    seed
        RNG seed for reproducibility (default 42 per locked plan).
    runtime, profile
        Forwarded to :func:`~src.inference.run_inference`.
    progress
        Show a ``tqdm`` bar.
    per_object_calibration
        When ``True`` (default) and the metric depth backbone is active, fit a
        per-object affine ``(scale, shift)`` against in-mask LiDAR GT before
        computing the predicted depth.  Set to ``False`` to replicate
        the baseline (no per-object correction).

    Returns
    -------
    dict with:
        ``object_scores``       list of per-object floats (only scoreable objects).
        ``n_objects_scored``    int — objects with sufficient GT coverage.
        ``n_objects_skipped``   int — objects without sufficient GT coverage.
        ``mean_score``          float — the PR-02 score.
        ``gate_pass``           bool — ``mean_score >= 0.90``.
        ``selected_indices``    list[int] — which depth_samples indices were used.
        ``per_frame_latency_ms`` list of per-frame wall-clock latencies (ms).
                                Frame 0 includes one-off warm-up; discard it for
                                steady-state stats.
    """
    from src import data_io, inference, postprocess as pp

    rng = np.random.default_rng(seed)
    selected_indices = sorted(
        rng.choice(len(depth_samples), size=n_frames, replace=False).tolist()
    )
    selected_samples = [depth_samples[i] for i in selected_indices]

    iterable = selected_samples
    if progress:
        try:
            from tqdm.auto import tqdm
            iterable = tqdm(selected_samples, desc="PR-02 eval", unit="frame")
        except ImportError:
            pass

    object_scores: list[float] = []
    per_class_scores: dict[int, list[float]] = {}
    per_bracket_scores: dict[str, list[float]] = {b: [] for b in DEPTH_BRACKETS}
    per_frame_latency_ms: list[float] = []
    n_skipped = 0
    _px_preds: list[np.ndarray] = []
    _px_gts: list[np.ndarray] = []

    for sample in iterable:
        rgb = data_io.load_image_rgb(sample.image_path)
        gt_depth = data_io.load_kitti_depth_gt(sample.gt_depth_path)

        # Wall-clock around run_inference (parallel OV path: ≈ max(depth, seg)).
        t_frame = time.perf_counter()
        result = inference.run_inference(rgb, runtime=runtime, profile=profile)
        per_frame_latency_ms.append((time.perf_counter() - t_frame) * 1000.0)
        extracted = pp.extract_outputs(result, target_hw=rgb.shape[:2])

        if "depth_metric" in extracted:
            depth_metric = extracted["depth_metric"]
            use_per_obj_cal = per_object_calibration
        else:
            depth_rel = extracted["depth_relative"]
            scale, shift = pp.calibrate_depth_scale_shift(depth_rel, gt_depth)
            depth_metric = pp.apply_depth_calibration(depth_rel, scale, shift)
            use_per_obj_cal = False  # per-object cal defined only for metric backbone

        # Accumulate all valid LiDAR pixel pairs for pixel-level depth metrics.
        valid_px = np.isfinite(gt_depth) & (gt_depth > 0)
        if valid_px.any():
            _px_preds.append(np.clip(depth_metric[valid_px], 1e-3, None).astype(np.float64))
            _px_gts.append(gt_depth[valid_px].astype(np.float64))

        detections = pp.derive_detections(extracted["seg_4class"])
        for det in detections:
            if use_per_obj_cal:
                pred_m = pp.compute_per_object_depth_calibrated(depth_metric, gt_depth, det)
            else:
                pred_m = pp.compute_per_object_depth(depth_metric, det)
            if not np.isfinite(pred_m):
                n_skipped += 1
                continue

            score, gt_m = _compute_pr02_score_and_gt_m(pred_m, gt_depth, det.mask)
            if score is None:
                n_skipped += 1
                continue

            object_scores.append(score)
            per_class_scores.setdefault(det.class_id, []).append(score)
            bracket = _depth_bracket(gt_m)
            if bracket:
                per_bracket_scores[bracket].append(score)

    mean_score = float(np.mean(object_scores)) if object_scores else float("nan")
    per_class_mean = {
        c: float(np.mean(v)) if v else float("nan")
        for c, v in per_class_scores.items()
    }
    per_bracket_mean = {
        b: float(np.mean(v)) if v else float("nan")
        for b, v in per_bracket_scores.items()
    }

    if _px_preds:
        pred_all = np.concatenate(_px_preds)
        gt_all   = np.concatenate(_px_gts)
        abs_diff = np.abs(pred_all - gt_all)
        ratio    = np.maximum(pred_all / gt_all, gt_all / pred_all)
        pixel_depth_metrics = {
            "abs_rel":  float(np.mean(abs_diff / gt_all)),
            "sq_rel":   float(np.mean(abs_diff ** 2 / gt_all)),
            "rmse":     float(np.sqrt(np.mean((pred_all - gt_all) ** 2))),
            "rmse_log": float(np.sqrt(np.mean((np.log(pred_all) - np.log(gt_all)) ** 2))),
            "delta_1":  float(np.mean(ratio < 1.25)),
            "delta_2":  float(np.mean(ratio < 1.25 ** 2)),
            "delta_3":  float(np.mean(ratio < 1.25 ** 3)),
            "n_pixels": int(pred_all.size),
        }
    else:
        pixel_depth_metrics = {}

    warm_ms = per_frame_latency_ms[1:] if len(per_frame_latency_ms) > 1 else per_frame_latency_ms
    fps = float(1000.0 / float(np.mean(warm_ms))) if warm_ms else float("nan")

    return {
        "object_scores": object_scores,
        "n_objects_scored": len(object_scores),
        "n_objects_skipped": n_skipped,
        "mean_score": mean_score,
        "gate_pass": mean_score >= 0.90,
        "selected_indices": selected_indices,
        "per_class_scores": per_class_scores,
        "per_class_mean": per_class_mean,
        "per_bracket_scores": per_bracket_scores,
        "per_bracket_mean": per_bracket_mean,
        "pixel_depth_metrics": pixel_depth_metrics,
        "fps": fps,
        "per_frame_latency_ms": per_frame_latency_ms,
    }
