"""Tests for the accuracy-measurement functions — no models or datasets needed.

These tests verify the mathematical correctness of the metric computations
in isolation using small hand-crafted arrays, so they run in milliseconds
without any network access or hardware.

Covered:
- Distance bracket classification (near 0–10 m, medium 10–30 m, far 30–80 m).
- Pixel accuracy: percentage of correctly labelled pixels per frame.
- Per-class IoU: overlap quality for each of the 4 classes.
- Per-object depth score: how close the predicted distance is to the LiDAR GT.
"""
import math
import numpy as np
import pytest

from src.metrics import (
    DEPTH_BRACKETS,
    PR02_MIN_GT_PIXELS,
    _depth_bracket,
    _compute_pr02_score_and_gt_m,
    compute_pr01_pixel_accuracy,
    compute_pr01_per_class_iou,
    compute_pr02_object_score,
)


# ── _depth_bracket ────────────────────────────────────────────────────────────

# Verifies that objects are placed in the correct distance bracket
# (near / medium / far) based on their depth in metres.
class TestDepthBracket:
    def test_zero_is_near(self):
        assert _depth_bracket(0.0) == "near"

    def test_five_is_near(self):
        assert _depth_bracket(5.0) == "near"

    def test_boundary_10_is_medium(self):
        assert _depth_bracket(10.0) == "medium"

    def test_twenty_is_medium(self):
        assert _depth_bracket(20.0) == "medium"

    def test_boundary_30_is_far(self):
        assert _depth_bracket(30.0) == "far"

    def test_sixty_is_far(self):
        assert _depth_bracket(60.0) == "far"

    def test_boundary_80_is_none(self):
        assert _depth_bracket(80.0) is None

    def test_beyond_80_is_none(self):
        assert _depth_bracket(150.0) is None

    def test_brackets_cover_expected_keys(self):
        assert set(DEPTH_BRACKETS.keys()) == {"near", "medium", "far"}


# ── compute_pr01_pixel_accuracy ───────────────────────────────────────────────

# Verifies that pixel accuracy is computed correctly: perfect prediction = 1.0,
# all wrong = 0.0, half correct = 0.5, and mismatched image sizes raise an error.
class TestComputePr01PixelAccuracy:
    def test_perfect_prediction(self):
        arr = np.array([[0, 1, 2, 3]], dtype=np.uint8)
        assert compute_pr01_pixel_accuracy(arr, arr) == pytest.approx(1.0)

    def test_all_wrong(self):
        pred = np.zeros((4, 4), dtype=np.uint8)
        gt   = np.ones((4, 4), dtype=np.uint8)
        assert compute_pr01_pixel_accuracy(pred, gt) == pytest.approx(0.0)

    def test_half_correct(self):
        pred = np.array([[0, 0], [1, 1]], dtype=np.uint8)
        gt   = np.array([[0, 1], [0, 1]], dtype=np.uint8)
        assert compute_pr01_pixel_accuracy(pred, gt) == pytest.approx(0.5)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            compute_pr01_pixel_accuracy(
                np.zeros((3, 3), dtype=np.uint8),
                np.zeros((4, 4), dtype=np.uint8),
            )


# ── compute_pr01_per_class_iou ────────────────────────────────────────────────

# Verifies Intersection over Union per class: classes absent from both prediction
# and ground truth return NaN (not zero), and partial overlaps are scored correctly.
class TestComputePr01PerClassIou:
    def test_perfect_prediction_all_ones(self):
        arr = np.array([[0, 1, 2, 3]], dtype=np.uint8)
        iou = compute_pr01_per_class_iou(arr, arr)
        for c in range(4):
            assert iou[c] == pytest.approx(1.0), f"class {c}"

    def test_absent_class_is_nan(self):
        pred = np.zeros((4, 4), dtype=np.uint8)   # only background
        gt   = np.zeros((4, 4), dtype=np.uint8)
        iou  = compute_pr01_per_class_iou(pred, gt)
        assert math.isnan(iou[1])   # pedestrian absent from both
        assert math.isnan(iou[2])
        assert math.isnan(iou[3])
        assert iou[0] == pytest.approx(1.0)

    def test_false_positive_reduces_iou(self):
        # GT: all background; pred: half is class 1 → FP for class 1
        pred = np.array([[0, 0], [1, 1]], dtype=np.uint8)
        gt   = np.zeros((2, 2), dtype=np.uint8)
        iou  = compute_pr01_per_class_iou(pred, gt)
        assert iou[1] == pytest.approx(0.0)    # TP=0, FP=2 → 0/(0+2+0)=0

    def test_partial_overlap(self):
        # 2×2: top-left is class 1 in both (TP=1), top-right is class 1 only in pred (FP=1)
        pred = np.array([[1, 1], [0, 0]], dtype=np.uint8)
        gt   = np.array([[1, 0], [0, 0]], dtype=np.uint8)
        iou  = compute_pr01_per_class_iou(pred, gt)
        # IoU class 1: TP=1, FP=1, FN=0 → 1/2
        assert iou[1] == pytest.approx(0.5)

    def test_returns_all_four_classes(self):
        arr = np.zeros((2, 2), dtype=np.uint8)
        iou = compute_pr01_per_class_iou(arr, arr)
        assert set(iou.keys()) == {0, 1, 2, 3}


# ── compute_pr02_object_score ─────────────────────────────────────────────────

def _make_mask_gt(h=20, w=20, depth_val=10.0, n_valid=20):
    """Return (mask, gt_sparse) with n_valid valid GT pixels in the mask region."""
    mask = np.zeros((h, w), dtype=bool)
    mask[:5, :5] = True       # 25 px region
    gt = np.full((h, w), np.nan, dtype=np.float32)
    ys, xs = np.where(mask)
    for i in range(min(n_valid, len(ys))):
        gt[ys[i], xs[i]] = depth_val
    return mask, gt


# Verifies the per-object depth score: 1.0 = perfect, negative = prediction more
# than 2× off, and None when there aren't enough LiDAR pixels to score the object.
class TestComputePr02ObjectScore:
    def test_perfect_prediction_score_is_one(self):
        mask, gt = _make_mask_gt(depth_val=10.0)
        score = compute_pr02_object_score(10.0, gt, mask)
        assert score == pytest.approx(1.0)

    def test_double_error_score_is_negative(self):
        mask, gt = _make_mask_gt(depth_val=10.0)
        # pred=30 → |30-10|/10 = 2.0 → score = 1-2 = -1
        score = compute_pr02_object_score(30.0, gt, mask)
        assert score == pytest.approx(-1.0)

    def test_insufficient_gt_returns_none(self):
        mask, gt = _make_mask_gt(n_valid=PR02_MIN_GT_PIXELS - 1)
        score = compute_pr02_object_score(10.0, gt, mask)
        assert score is None

    def test_fifty_percent_error_gives_half_score(self):
        mask, gt = _make_mask_gt(depth_val=20.0)
        # pred=30 → |30-20|/20 = 0.5 → score = 0.5
        score = compute_pr02_object_score(30.0, gt, mask)
        assert score == pytest.approx(0.5)


# ── _compute_pr02_score_and_gt_m ──────────────────────────────────────────────

# Verifies that the ground-truth depth value used for scoring is the median
# (not the mean) of valid LiDAR pixels within the object's mask region.
class TestComputePr02ScoreAndGtM:
    def test_returns_correct_gt_m(self):
        mask, gt = _make_mask_gt(depth_val=15.0)
        score, gt_m = _compute_pr02_score_and_gt_m(15.0, gt, mask)
        assert gt_m == pytest.approx(15.0)
        assert score == pytest.approx(1.0)

    def test_returns_none_none_when_insufficient_gt(self):
        mask, gt = _make_mask_gt(n_valid=PR02_MIN_GT_PIXELS - 1)
        score, gt_m = _compute_pr02_score_and_gt_m(10.0, gt, mask)
        assert score is None and gt_m is None

    def test_gt_m_is_median_not_mean(self):
        h, w = 20, 20
        mask = np.zeros((h, w), dtype=bool)
        mask[:5, :] = True    # 100 px
        gt = np.full((h, w), np.nan, dtype=np.float32)
        # 50 pixels at 10m, 50 pixels at 20m → median = 15m
        ys, xs = np.where(mask)
        half = len(ys) // 2
        for i in range(half):
            gt[ys[i], xs[i]] = 10.0
        for i in range(half, len(ys)):
            gt[ys[i], xs[i]] = 20.0
        _, gt_m = _compute_pr02_score_and_gt_m(15.0, gt, mask)
        assert gt_m == pytest.approx(15.0, abs=1.0)
