"""Converts raw AI model outputs into human-readable detection results.

The AI segmentation model classifies every pixel into one of many categories
(19 for Cityscapes, 150 for ADE20K). This module:

1. **Collapses categories** — remaps the model's many categories to the 4
   project classes: background, pedestrian, vehicle, traffic_sign.
2. **Resizes outputs** — scales the model's lower-resolution predictions
   back up to the original camera image resolution.
3. **Finds object instances** — uses connected-component analysis to locate
   individual objects within each class region and derives axis-aligned
   bounding boxes for each one.
4. **Measures object depth** — computes the median depth (in metres) within
   each detected object's pixel mask.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


# --- Project taxonomy --------------------------------------------------------

CLASS_BACKGROUND: int = 0
CLASS_PEDESTRIAN: int = 1
CLASS_VEHICLE: int = 2
CLASS_TRAFFIC_SIGN: int = 3

PROJECT_CLASS_NAMES: dict[int, str] = {
    CLASS_BACKGROUND: "background",
    CLASS_PEDESTRIAN: "pedestrian",
    CLASS_VEHICLE: "vehicle",
    CLASS_TRAFFIC_SIGN: "traffic_sign",
}

# RGB visualization palette (uint8). Background is transparent-ish black.
PROJECT_CLASS_PALETTE: dict[int, tuple[int, int, int]] = {
    CLASS_BACKGROUND: (0, 0, 0),
    CLASS_PEDESTRIAN: (220, 20, 60),       # crimson
    CLASS_VEHICLE: (0, 0, 142),            # navy
    CLASS_TRAFFIC_SIGN: (220, 220, 0),     # yellow
}


# --- ADE20K (Intel/dpt-large-ade) -> project taxonomy -----------------------
#
# ADE150 indices verified at runtime against `seg_model.config.id2label` in
# Checkpoint 3. ADE20K has no dedicated `traffic_sign` class — we approximate
# it as `signboard ∪ traffic light`. Print the caveat once when first applied.

ADE_TO_PROJECT: dict[int, int] = {
    12: CLASS_PEDESTRIAN,        # person
    20: CLASS_VEHICLE,           # car
    80: CLASS_VEHICLE,           # bus
    83: CLASS_VEHICLE,           # truck
    102: CLASS_VEHICLE,          # van
    43: CLASS_TRAFFIC_SIGN,      # signboard  (proxy for traffic sign)
    136: CLASS_TRAFFIC_SIGN,     # traffic light  (proxy for traffic sign)
}

ADE_TO_PROJECT_CAVEAT: str = (
    "ADE20K has no dedicated 'traffic_sign' class. The mapping approximates it "
    "as 'signboard' (ADE 43) and 'traffic light' (ADE 136). Expect a "
    "precision/recall hit on the traffic_sign class versus a Cityscapes-trained "
    "model. See docs/plan.md, Checkpoint 6."
)


# --- Cityscapes (klemenko/kitti-dataset GT) -> project taxonomy -------------
#
# Cityscapes "labelIds" — see https://github.com/mcordts/cityscapesScripts.
# Pedestrians include riders (cyclists / motorcyclists). Bicycles and trains
# are mapped to vehicle.

CITYSCAPES_TO_PROJECT: dict[int, int] = {
    19: CLASS_TRAFFIC_SIGN,      # traffic light
    20: CLASS_TRAFFIC_SIGN,      # traffic sign
    24: CLASS_PEDESTRIAN,        # person
    25: CLASS_PEDESTRIAN,        # rider
    26: CLASS_VEHICLE,           # car
    27: CLASS_VEHICLE,           # truck
    28: CLASS_VEHICLE,           # bus
    29: CLASS_VEHICLE,           # caravan
    30: CLASS_VEHICLE,           # trailer
    31: CLASS_VEHICLE,           # train
    32: CLASS_VEHICLE,           # motorcycle
    33: CLASS_VEHICLE,           # bicycle
}

# --- SegFormer Cityscapes trainId -> project taxonomy ---------------
#
# SegFormer outputs trainIds (0-18), NOT labelIds.  The trainId ↔ labelId
# mapping is fixed by Cityscapes; only the subset relevant to the project
# taxonomy is listed here.

CITYSCAPES_TRAINID_TO_PROJECT: dict[int, int] = {
    6:  CLASS_TRAFFIC_SIGN,      # traffic light
    7:  CLASS_TRAFFIC_SIGN,      # traffic sign
    11: CLASS_PEDESTRIAN,        # person
    12: CLASS_PEDESTRIAN,        # rider
    13: CLASS_VEHICLE,           # car
    14: CLASS_VEHICLE,           # truck
    15: CLASS_VEHICLE,           # bus
    16: CLASS_VEHICLE,           # train
    17: CLASS_VEHICLE,           # motorcycle
    18: CLASS_VEHICLE,           # bicycle
}


# --- Helpers ----------------------------------------------------------------


def _build_lookup(mapping: dict[int, int], max_id: int) -> np.ndarray:
    """Compile a {src_id -> project_class} dict into a flat uint8 LUT array.

    Out-of-mapping ids fall through to ``CLASS_BACKGROUND``.
    """
    lut = np.full(max_id + 1, CLASS_BACKGROUND, dtype=np.uint8)
    for src, dst in mapping.items():
        if 0 <= src <= max_id:
            lut[src] = dst
    return lut


_ADE_LUT = _build_lookup(ADE_TO_PROJECT, max_id=255)
_CITYSCAPES_LUT = _build_lookup(CITYSCAPES_TO_PROJECT, max_id=255)
_CITYSCAPES_TRAINID_LUT = _build_lookup(CITYSCAPES_TRAINID_TO_PROJECT, max_id=255)


def reduce_ade_to_project(seg_argmax: np.ndarray) -> np.ndarray:
    """Collapse an ADE150 argmax map to the 4-class project taxonomy."""
    if seg_argmax.dtype != np.uint8:
        seg_argmax = seg_argmax.astype(np.uint8, copy=False)
    return _ADE_LUT[seg_argmax]


def reduce_cityscapes_to_project(label_ids: np.ndarray) -> np.ndarray:
    """Collapse Cityscapes labelIds (0-33) to the 4-class project taxonomy."""
    if label_ids.dtype != np.uint8:
        label_ids = label_ids.astype(np.uint8, copy=False)
    return _CITYSCAPES_LUT[label_ids]


def reduce_cityscapes_trainid_to_project(train_ids: np.ndarray) -> np.ndarray:
    """Collapse Cityscapes trainIds (0-18) to the 4-class project taxonomy.

    Used with SegFormer output; trainIds differ from labelIds.
    """
    if train_ids.dtype != np.uint8:
        train_ids = train_ids.astype(np.uint8, copy=False)
    return _CITYSCAPES_TRAINID_LUT[train_ids]


def resize_2d(array: np.ndarray, target_hw: tuple[int, int], interp: str = "bilinear") -> np.ndarray:
    """Resize a 2D array to ``(H_target, W_target)``.

    ``interp='bilinear'`` for continuous fields (depth, logits);
    ``interp='nearest'`` for class-id maps.
    """
    h_target, w_target = target_hw
    cv2_interp = cv2.INTER_NEAREST if interp == "nearest" else cv2.INTER_LINEAR
    out = cv2.resize(array, (w_target, h_target), interpolation=cv2_interp)
    return out


def extract_outputs(
    inference_result: dict,
    target_hw: tuple[int, int],
) -> dict:
    """Convert one ``run_inference`` result to image-resolution outputs.

    Parameters
    ----------
    inference_result
        Dict from :func:`src.inference.run_inference`.  Must contain either
        ``seg_logits`` ``(150, H_s, W_s)`` (ADE backbone) or
        ``seg_logits_cityscapes`` ``(19, H_s/4, W_s/4)`` (Cityscapes SegFormer),
         plus either ``depth_relative`` or ``depth_metric``.
    target_hw
        ``(H, W)`` of the original input image.

    Returns
    -------
    dict with:
        ``seg_argmax``   ``(H, W) uint8`` — full backbone argmax, resized.
        ``seg_4class``   ``(H, W) uint8`` — reduced 4-class label map.

        One of (depending on the depth backbone):
        ``depth_relative``  ``(H, W) float32``
        ``depth_metric``    ``(H, W) float32``
    """
    if "seg_logits_cityscapes" in inference_result:
        # SegFormer: logits at 1/4 input resolution, 19 Cityscapes trainId classes.
        seg_logits = inference_result["seg_logits_cityscapes"]   # (19, H/4, W/4)
        seg_argmax_low = np.argmax(seg_logits, axis=0).astype(np.uint8)
        seg_argmax = resize_2d(seg_argmax_low, target_hw, interp="nearest")
        seg_4class = reduce_cityscapes_trainid_to_project(seg_argmax)
    else:
        # DPT-large-ADE: logits at model resolution, 150 ADE20K classes.
        seg_logits = inference_result["seg_logits"]              # (150, H_s, W_s)
        seg_argmax_low = np.argmax(seg_logits, axis=0).astype(np.uint8)
        seg_argmax = resize_2d(seg_argmax_low, target_hw, interp="nearest")
        seg_4class = reduce_ade_to_project(seg_argmax)

    if "depth_metric" in inference_result:
        depth_raw = inference_result["depth_metric"]     # (H_d, W_d) metres
        depth_full = resize_2d(depth_raw.astype(np.float32, copy=False), target_hw, interp="bilinear")
        return {
            "seg_argmax": seg_argmax,
            "seg_4class": seg_4class,
            "depth_metric": depth_full,
        }
    else:
        depth = inference_result["depth_relative"]       # (H_d, W_d) MiDaS inverse depth
        depth_full = resize_2d(depth.astype(np.float32, copy=False), target_hw, interp="bilinear")
        return {
            "seg_argmax": seg_argmax,
            "seg_4class": seg_4class,
            "depth_relative": depth_full,
        }


def colorize_class_mask(mask_4class: np.ndarray) -> np.ndarray:
    """Convert a 4-class label map ``(H, W)`` to an RGB visualization ``(H, W, 3)``."""
    if mask_4class.ndim != 2:
        raise ValueError(f"mask_4class must be 2D, got {mask_4class.shape}")
    h, w = mask_4class.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, rgb in PROJECT_CLASS_PALETTE.items():
        out[mask_4class == cls_id] = rgb
    return out


# --- Object derivation (connected components) -------------------------------

# Below this many pixels we drop a connected component as noise. KITTI is
# 1216×352 ≈ 428k pixels; 200 px ≈ 0.05 % of the frame, e.g. a sign at ~50 m.
MIN_DETECTION_AREA: int = 200


@dataclass(frozen=True)
class Detection:
    """One connected-component object found in a 4-class segmentation map.

    Attributes
    ----------
    class_id     One of CLASS_PEDESTRIAN / CLASS_VEHICLE / CLASS_TRAFFIC_SIGN.
    class_name   Human-readable label from PROJECT_CLASS_NAMES.
    bbox         Axis-aligned bounding box ``(x, y, w, h)`` in image coordinates.
    area         Pixel count of the connected component.
    mask         Boolean array ``(H, W)`` selecting *this component's* pixels
                 only — distinct from the per-class binary mask, which would
                 fuse overlapping instances.
    """

    class_id: int
    class_name: str
    bbox: tuple[int, int, int, int]
    area: int
    mask: np.ndarray


def derive_detections(
    seg_4class: np.ndarray,
    min_area: int = MIN_DETECTION_AREA,
    classes: Optional[tuple[int, ...]] = None,
) -> list[Detection]:
    """Run 8-connectivity components per non-background class and return Detections.

    Parameters
    ----------
    seg_4class
        ``(H, W) uint8`` 4-class label map (output of :func:`extract_outputs`).
    min_area
        Components with strictly fewer pixels are dropped as noise.
    classes
        Restrict to a subset of project classes. ``None`` (default) iterates
        over ``(pedestrian, vehicle, traffic_sign)``.

    Returns
    -------
    Sorted list of :class:`Detection` (largest area first).
    """
    if seg_4class.ndim != 2:
        raise ValueError(f"seg_4class must be 2D, got {seg_4class.shape}")

    iter_classes = classes or (CLASS_PEDESTRIAN, CLASS_VEHICLE, CLASS_TRAFFIC_SIGN)

    detections: list[Detection] = []
    for class_id in iter_classes:
        binary = (seg_4class == class_id).astype(np.uint8)
        if binary.sum() == 0:
            continue
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        # Label 0 is the background of the binary; iterate from 1.
        for label_id in range(1, n_labels):
            x, y, w, h, area = stats[label_id]
            if int(area) < min_area:
                continue
            detections.append(Detection(
                class_id=int(class_id),
                class_name=PROJECT_CLASS_NAMES[class_id],
                bbox=(int(x), int(y), int(w), int(h)),
                area=int(area),
                mask=(labels == label_id),
            ))

    detections.sort(key=lambda d: d.area, reverse=True)
    return detections


def draw_detections(
    rgb_image: np.ndarray,
    detections: list[Detection],
    line_thickness: int = 2,
    font_scale: float = 0.5,
) -> np.ndarray:
    """Return a copy of ``rgb_image`` with bbox + class label drawn per Detection."""
    out = rgb_image.copy()
    for det in detections:
        x, y, w, h = det.bbox
        color = PROJECT_CLASS_PALETTE.get(det.class_id, (255, 255, 255))
        cv2.rectangle(out, (x, y), (x + w, y + h), color, line_thickness)
        label = f"{det.class_name}"
        # Place label just above the box; if too close to the top, drop it inside.
        text_y = y - 6 if y - 6 > 10 else y + 14
        cv2.putText(out, label, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, color, 1, lineType=cv2.LINE_AA)
    return out


# --- Metric depth calibration -----------------------------------------------
#
# MiDaS predicts *relative inverse depth*: d_pred ≈ alpha * (1/d_metric) + beta
# for unknown per-image constants alpha, beta. Given sparse LiDAR GT (metres),
# we recover (alpha, beta) via least squares and invert to obtain metric depth.
#
# Minimum overlap between prediction and GT to attempt calibration. Below this
# threshold we return the identity calibration (scale=1, shift=0) so callers
# always get a valid output, even on near-empty GT frames.
_MIN_CALIBRATION_PIXELS: int = 10


def calibrate_depth_scale_shift(
    depth_relative: np.ndarray,
    gt_depth_sparse: np.ndarray,
) -> tuple[float, float]:
    """Compute per-image (scale, shift) aligning MiDaS relative inverse depth to metric.

    The model predicts ``d_pred ≈ scale * (1/d_gt) + shift``. We solve for
    ``(scale, shift)`` via unconstrained least squares over the valid (finite,
    positive) GT pixels and return the coefficients so that metric depth can be
    recovered with :func:`apply_depth_calibration`.

    Parameters
    ----------
    depth_relative
        ``(H, W) float32`` MiDaS output from :func:`extract_outputs`.
    gt_depth_sparse
        ``(H, W) float32`` sparse LiDAR GT in metres, NaN where absent.
        Must share the same spatial dimensions as ``depth_relative``.

    Returns
    -------
    (scale, shift) : tuple[float, float]
        Calibration coefficients. Falls back to ``(1.0, 0.0)`` when fewer than
        :data:`_MIN_CALIBRATION_PIXELS` valid GT pixels are available.
    """
    if depth_relative.shape != gt_depth_sparse.shape:
        raise ValueError(
            f"Shape mismatch: depth {depth_relative.shape} vs GT {gt_depth_sparse.shape}"
        )

    valid_mask = np.isfinite(gt_depth_sparse) & (gt_depth_sparse > 0)
    if int(valid_mask.sum()) < _MIN_CALIBRATION_PIXELS:
        return 1.0, 0.0

    d_pred_valid = depth_relative[valid_mask].astype(np.float64)
    d_inv_gt_valid = (1.0 / gt_depth_sparse[valid_mask]).astype(np.float64)

    # Solve: [d_pred | 1] @ [scale, shift]^T = d_inv_gt  (least squares)
    design_matrix = np.column_stack([d_pred_valid, np.ones_like(d_pred_valid)])
    coeffs, _, _, _ = np.linalg.lstsq(design_matrix, d_inv_gt_valid, rcond=None)
    scale, shift = float(coeffs[0]), float(coeffs[1])
    return scale, shift


def apply_depth_calibration(
    depth_relative: np.ndarray,
    scale: float,
    shift: float,
) -> np.ndarray:
    """Convert MiDaS relative inverse depth to metric metres using (scale, shift).

    Computes ``d_metric = 1 / max(scale * d_pred + shift, eps)`` element-wise.
    Pixels where the affine transform would yield a non-positive inverse depth are
    clamped to ``eps = 1e-6`` (maps to ≈ 1 000 000 m) rather than returning inf/nan.

    Parameters
    ----------
    depth_relative
        ``(H, W) float32`` raw MiDaS output.
    scale, shift
        Coefficients from :func:`calibrate_depth_scale_shift`.

    Returns
    -------
    ``(H, W) float32`` metric depth in metres.
    """
    inv_depth = scale * depth_relative.astype(np.float32) + shift
    inv_depth_clamped = np.maximum(inv_depth, 1e-6)
    return (1.0 / inv_depth_clamped).astype(np.float32)


# Minimum valid GT pixels under a detection mask to attempt per-object calibration.
# Below this threshold the local LSQ is under-determined; fall back to the global prior.
_MIN_PER_OBJECT_CALIBRATION_PIXELS: int = 30


def calibrate_depth_per_object(
    depth_metric: np.ndarray,
    gt_depth_sparse: np.ndarray,
    detection_mask: np.ndarray,
    global_scale: float = 1.0,
    global_shift: float = 0.0,
    min_pixels: int = _MIN_PER_OBJECT_CALIBRATION_PIXELS,
    ridge_lambda: float = 1.0,
) -> tuple[float, float]:
    """Fit a per-object affine (scale, shift) aligning ``depth_metric`` to LiDAR GT.

    Solves ``depth_metric * scale + shift ≈ gt`` over valid GT pixels within
    ``detection_mask``.  Uses Tikhonov regularization toward the global prior
    ``(global_scale, global_shift)`` — prevents wild estimates when coverage is sparse.

    Falls back to ``(global_scale, global_shift)`` without fitting when fewer than
    ``min_pixels`` valid GT points overlap the mask.
    """
    gt_under = gt_depth_sparse[detection_mask]
    valid = np.isfinite(gt_under) & (gt_under > 0)
    if int(valid.sum()) < min_pixels:
        return global_scale, global_shift

    gt_valid = gt_under[valid].astype(np.float64)
    pred_valid = depth_metric[detection_mask][valid].astype(np.float64)

    # Augmented system for Tikhonov regularization toward (global_scale, global_shift):
    # min ||A*x - b||^2 + lambda*||x - x0||^2
    # Solved as: [A ; sqrt(lam)*I] @ x = [b ; sqrt(lam)*x0]
    sqrt_lam = float(ridge_lambda) ** 0.5
    A = np.column_stack([pred_valid, np.ones_like(pred_valid)])
    x0 = np.array([global_scale, global_shift], dtype=np.float64)
    A_aug = np.vstack([A, sqrt_lam * np.eye(2)])
    b_aug = np.concatenate([gt_valid, sqrt_lam * x0])
    coeffs, _, _, _ = np.linalg.lstsq(A_aug, b_aug, rcond=None)
    return float(coeffs[0]), float(coeffs[1])


def compute_per_object_depth_calibrated(
    depth_metric: np.ndarray,
    gt_depth_sparse: np.ndarray,
    detection: Detection,
    min_pixels: int = _MIN_PER_OBJECT_CALIBRATION_PIXELS,
    ridge_lambda: float = 1.0,
) -> float:
    """Median metric depth after per-object affine calibration against LiDAR GT.

    Fits a local ``(scale, shift)`` within ``detection.mask`` using
    :func:`calibrate_depth_per_object`, applies it to all mask pixels, and
    returns the median of the calibrated values.

    Returns ``nan`` if no finite positive pixels remain after calibration.
    """
    scale, shift = calibrate_depth_per_object(
        depth_metric, gt_depth_sparse, detection.mask,
        min_pixels=min_pixels, ridge_lambda=ridge_lambda,
    )
    calibrated = depth_metric[detection.mask].astype(np.float32) * scale + shift
    valid = calibrated[np.isfinite(calibrated) & (calibrated > 0)]
    if valid.size == 0:
        return float("nan")
    return float(np.median(valid))


def compute_per_object_depth(
    depth_metric: np.ndarray,
    detection: Detection,
) -> float:
    """Return the median metric depth (metres) within a Detection's connected-component mask.

    Using the full component mask (not the bounding box) avoids contamination from
    adjacent objects that share the same bbox region. The median is robust to the
    sparse LiDAR GT boundary effects and far-background leakage at object edges.

    Parameters
    ----------
    depth_metric
        ``(H, W) float32`` metric depth map from :func:`apply_depth_calibration`.
    detection
        A :class:`Detection` whose ``.mask`` was derived from the *same* image.

    Returns
    -------
    Median depth in metres, or ``nan`` if no valid (finite, positive) pixels exist
    under the mask.
    """
    pixels = depth_metric[detection.mask]
    valid_pixels = pixels[np.isfinite(pixels) & (pixels > 0)]
    if valid_pixels.size == 0:
        return float("nan")
    return float(np.median(valid_pixels))
