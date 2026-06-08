"""Tests for the post-processing functions — no models or GPU required.

These tests verify that raw AI outputs are correctly transformed into the
final per-pixel and per-object results. All tests use small hand-crafted
NumPy arrays so they run instantly without any network or hardware access.

Covered:
- Class-label remapping: ADE20K → 4-class and Cityscapes → 4-class LUTs.
- Image resizing: bilinear for depth maps, nearest-neighbour for class maps.
- Output extraction: correct keys, shapes, and dtypes from simulated inference.
- Segmentation colourisation: each class gets the right RGB colour.
- Depth calibration: the MiDaS scale-and-shift formula and its inverse.
- Per-object depth: median over the connected-component mask, not the bbox.
- Object detection: connected components correctly split, sized, and sorted.
"""
import numpy as np
import pytest

from src.postprocess import (
    CLASS_BACKGROUND, CLASS_PEDESTRIAN, CLASS_VEHICLE, CLASS_TRAFFIC_SIGN,
    PROJECT_CLASS_PALETTE,
    reduce_ade_to_project,
    reduce_cityscapes_to_project,
    reduce_cityscapes_trainid_to_project,
    resize_2d,
    extract_outputs,
    colorize_class_mask,
    calibrate_depth_scale_shift,
    apply_depth_calibration,
    compute_per_object_depth,
    calibrate_depth_per_object,
    derive_detections,
    Detection,
)


# ── class-mapping LUTs ───────────────────────────────────────────────────────

# Verifies the ADE20K → 4-class remapping: person→pedestrian, car/bus/truck→vehicle,
# signboard/traffic light→traffic_sign, and everything else→background.
class TestReduceAdeToProject:
    def test_person_maps_to_pedestrian(self):
        arr = np.array([[12]], dtype=np.uint8)
        assert reduce_ade_to_project(arr)[0, 0] == CLASS_PEDESTRIAN

    def test_car_maps_to_vehicle(self):
        for ade_id in (20, 80, 83, 102):
            arr = np.array([[ade_id]], dtype=np.uint8)
            assert reduce_ade_to_project(arr)[0, 0] == CLASS_VEHICLE, f"ADE {ade_id}"

    def test_signboard_maps_to_traffic_sign(self):
        for ade_id in (43, 136):
            arr = np.array([[ade_id]], dtype=np.uint8)
            assert reduce_ade_to_project(arr)[0, 0] == CLASS_TRAFFIC_SIGN, f"ADE {ade_id}"

    def test_unknown_id_maps_to_background(self):
        arr = np.array([[0, 1, 99]], dtype=np.uint8)
        result = reduce_ade_to_project(arr)
        assert (result == CLASS_BACKGROUND).all()

    def test_output_dtype_is_uint8(self):
        arr = np.zeros((4, 4), dtype=np.uint8)
        assert reduce_ade_to_project(arr).dtype == np.uint8

    def test_int32_input_accepted(self):
        arr = np.array([[12]], dtype=np.int32)
        assert reduce_ade_to_project(arr)[0, 0] == CLASS_PEDESTRIAN


# Verifies the Cityscapes labelId → 4-class remapping used to convert ground-truth
# annotation files to the project taxonomy for PR-01 evaluation.
class TestReduceCityscapesToProject:
    def test_person_rider_map_to_pedestrian(self):
        for label_id in (24, 25):
            arr = np.array([[label_id]], dtype=np.uint8)
            assert reduce_cityscapes_to_project(arr)[0, 0] == CLASS_PEDESTRIAN

    def test_vehicle_ids_map_to_vehicle(self):
        for label_id in (26, 27, 28, 29, 30, 31, 32, 33):
            arr = np.array([[label_id]], dtype=np.uint8)
            assert reduce_cityscapes_to_project(arr)[0, 0] == CLASS_VEHICLE, f"labelId {label_id}"

    def test_traffic_sign_ids(self):
        for label_id in (19, 20):
            arr = np.array([[label_id]], dtype=np.uint8)
            assert reduce_cityscapes_to_project(arr)[0, 0] == CLASS_TRAFFIC_SIGN

    def test_unknown_maps_to_background(self):
        arr = np.array([[0, 1, 5, 255]], dtype=np.uint8)
        assert (reduce_cityscapes_to_project(arr) == CLASS_BACKGROUND).all()


# Verifies the Cityscapes trainId → 4-class remapping used with the SegFormer model
# output, which uses a different numbering scheme than the ground-truth label files.
class TestReduceCityscapesTrainidToProject:
    def test_person_rider(self):
        for tid in (11, 12):
            arr = np.array([[tid]], dtype=np.uint8)
            assert reduce_cityscapes_trainid_to_project(arr)[0, 0] == CLASS_PEDESTRIAN

    def test_vehicles(self):
        for tid in (13, 14, 15, 16, 17, 18):
            arr = np.array([[tid]], dtype=np.uint8)
            assert reduce_cityscapes_trainid_to_project(arr)[0, 0] == CLASS_VEHICLE

    def test_traffic_signs(self):
        for tid in (6, 7):
            arr = np.array([[tid]], dtype=np.uint8)
            assert reduce_cityscapes_trainid_to_project(arr)[0, 0] == CLASS_TRAFFIC_SIGN

    def test_background_trainids(self):
        for tid in (0, 1, 2, 3, 4, 5, 8, 9, 10):
            arr = np.array([[tid]], dtype=np.uint8)
            assert reduce_cityscapes_trainid_to_project(arr)[0, 0] == CLASS_BACKGROUND


# ── resize_2d ────────────────────────────────────────────────────────────────

# Verifies that the 2D array resize helper produces the correct output shape,
# preserves uniform depth values under bilinear interpolation, and preserves
# class integer IDs under nearest-neighbour interpolation.
class TestResize2d:
    def test_output_shape(self):
        arr = np.ones((10, 20), dtype=np.float32)
        out = resize_2d(arr, (50, 100))
        assert out.shape == (50, 100)

    def test_bilinear_preserves_uniform_value(self):
        arr = np.full((10, 10), 5.0, dtype=np.float32)
        out = resize_2d(arr, (20, 20), interp="bilinear")
        assert np.allclose(out, 5.0)

    def test_nearest_preserves_class_ids(self):
        arr = np.zeros((4, 4), dtype=np.uint8)
        arr[0, 0] = 2
        out = resize_2d(arr, (8, 8), interp="nearest")
        assert out.dtype == np.uint8
        assert out[0, 0] == 2


# ── extract_outputs ───────────────────────────────────────────────────────────

def _make_inference_result(seg_key, depth_key, h_seg=72, w_seg=256, h_d=518, w_d=518, n_seg=19):
    rng = np.random.default_rng(0)
    seg_logits = rng.random((n_seg, h_seg, w_seg), dtype=np.float32)
    depth = rng.random((h_d, w_d), dtype=np.float32).astype(np.float32)
    return {seg_key: seg_logits, depth_key: depth}


# Verifies that extract_outputs correctly resizes model outputs to the target
# image resolution and returns the expected keys and array dtypes.
class TestExtractOutputs:
    def test_cityscapes_metric_keys(self):
        result = _make_inference_result("seg_logits_cityscapes", "depth_metric")
        out = extract_outputs(result, (352, 1216))
        assert "seg_4class" in out
        assert "seg_argmax" in out
        assert "depth_metric" in out
        assert "depth_relative" not in out

    def test_ade_relative_keys(self):
        result = _make_inference_result("seg_logits", "depth_relative", n_seg=150)
        out = extract_outputs(result, (352, 1216))
        assert "seg_4class" in out
        assert "depth_relative" in out
        assert "depth_metric" not in out

    def test_output_shapes_match_target_hw(self):
        target = (352, 1216)
        result = _make_inference_result("seg_logits_cityscapes", "depth_metric")
        out = extract_outputs(result, target)
        assert out["seg_4class"].shape == target
        assert out["depth_metric"].shape == target

    def test_seg_4class_values_in_range(self):
        result = _make_inference_result("seg_logits_cityscapes", "depth_metric")
        out = extract_outputs(result, (100, 100))
        assert out["seg_4class"].min() >= 0
        assert out["seg_4class"].max() <= 3

    def test_seg_4class_dtype_is_uint8(self):
        result = _make_inference_result("seg_logits_cityscapes", "depth_metric")
        out = extract_outputs(result, (100, 100))
        assert out["seg_4class"].dtype == np.uint8


# ── colorize_class_mask ───────────────────────────────────────────────────────

# Verifies that each class ID is mapped to the correct RGB colour for display.
class TestColorizeClassMask:
    def test_output_shape(self):
        mask = np.zeros((10, 20), dtype=np.uint8)
        out = colorize_class_mask(mask)
        assert out.shape == (10, 20, 3)

    def test_background_color(self):
        mask = np.zeros((2, 2), dtype=np.uint8)
        out = colorize_class_mask(mask)
        assert (out == PROJECT_CLASS_PALETTE[CLASS_BACKGROUND]).all()

    def test_class_colors_applied_correctly(self):
        mask = np.array([[0, 1], [2, 3]], dtype=np.uint8)
        out = colorize_class_mask(mask)
        assert tuple(out[0, 0]) == PROJECT_CLASS_PALETTE[CLASS_BACKGROUND]
        assert tuple(out[0, 1]) == PROJECT_CLASS_PALETTE[CLASS_PEDESTRIAN]
        assert tuple(out[1, 0]) == PROJECT_CLASS_PALETTE[CLASS_VEHICLE]
        assert tuple(out[1, 1]) == PROJECT_CLASS_PALETTE[CLASS_TRAFFIC_SIGN]

    def test_raises_for_3d_input(self):
        with pytest.raises(ValueError):
            colorize_class_mask(np.zeros((4, 4, 3), dtype=np.uint8))


# ── depth calibration ─────────────────────────────────────────────────────────

def _make_depth_pair(h=20, w=20, scale=2.0, shift=0.5, seed=0):
    """Create a (depth_relative, gt_depth) pair that satisfies d_inv_gt = scale*d_pred + shift."""
    rng = np.random.default_rng(seed)
    d_pred = rng.random((h, w), dtype=np.float64).astype(np.float32) + 0.1
    inv_gt = scale * d_pred.astype(np.float64) + shift
    gt = (1.0 / np.maximum(inv_gt, 1e-6)).astype(np.float32)
    return d_pred, gt


# Verifies that the least-squares calibration correctly recovers a known scale
# and shift from synthetic data, and falls back gracefully when GT is absent.
class TestCalibrateDepthScaleShift:
    def test_recovers_known_scale_shift(self):
        d_pred, gt = _make_depth_pair(scale=3.0, shift=1.0)
        s, sh = calibrate_depth_scale_shift(d_pred, gt)
        assert abs(s - 3.0) < 0.05
        assert abs(sh - 1.0) < 0.05

    def test_fallback_when_no_valid_gt(self):
        d_pred = np.ones((10, 10), dtype=np.float32)
        gt = np.full((10, 10), np.nan, dtype=np.float32)
        s, sh = calibrate_depth_scale_shift(d_pred, gt)
        assert s == 1.0 and sh == 0.0

    def test_raises_on_shape_mismatch(self):
        with pytest.raises(ValueError):
            calibrate_depth_scale_shift(np.ones((5, 5)), np.ones((4, 5)))


# Verifies that applying the calibration coefficients produces the expected metric
# depth values and that the non-positive-depth guard never produces infinite values.
class TestApplyDepthCalibration:
    def test_identity_coefficients(self):
        d = np.array([[1.0, 2.0]], dtype=np.float32)
        # scale=1, shift=0 → inv_depth = d → metric = 1/d
        out = apply_depth_calibration(d, scale=1.0, shift=0.0)
        assert np.allclose(out, 1.0 / d)

    def test_negative_inv_depth_clamped(self):
        d = np.array([[1.0]], dtype=np.float32)
        # scale=-10, shift=0 → inv=-10 < 0 → clamped to 1e-6
        out = apply_depth_calibration(d, scale=-10.0, shift=0.0)
        assert out[0, 0] == pytest.approx(1.0 / 1e-6, rel=1e-4)

    def test_output_dtype_is_float32(self):
        d = np.ones((3, 3), dtype=np.float32)
        out = apply_depth_calibration(d, scale=1.0, shift=0.0)
        assert out.dtype == np.float32


# ── compute_per_object_depth ──────────────────────────────────────────────────

# Verifies that the per-object depth is the median of pixels within the
# connected-component mask, ignoring all pixels outside it.
class TestComputePerObjectDepth:
    def _make_det(self, h, w, y0, y1, x0, x1, class_id=CLASS_PEDESTRIAN):
        mask = np.zeros((h, w), dtype=bool)
        mask[y0:y1, x0:x1] = True
        area = int(mask.sum())
        return Detection(
            class_id=class_id,
            class_name="pedestrian",
            bbox=(x0, y0, x1 - x0, y1 - y0),
            area=area,
            mask=mask,
        )

    def test_returns_median_of_mask_pixels(self):
        depth = np.zeros((10, 10), dtype=np.float32)
        depth[2:5, 2:5] = 15.0
        det = self._make_det(10, 10, 2, 5, 2, 5)
        assert compute_per_object_depth(depth, det) == pytest.approx(15.0)

    def test_ignores_pixels_outside_mask(self):
        depth = np.full((10, 10), 99.0, dtype=np.float32)
        depth[2:5, 2:5] = 20.0
        det = self._make_det(10, 10, 2, 5, 2, 5)
        assert compute_per_object_depth(depth, det) == pytest.approx(20.0)


# ── calibrate_depth_per_object ────────────────────────────────────────────────

# Verifies per-object affine calibration: falls back to the global prior when
# too few LiDAR pixels are available, and recovers a correct scale otherwise.
class TestCalibrateDepthPerObject:
    def test_fallback_when_too_few_gt_pixels(self):
        h, w = 20, 20
        mask = np.zeros((h, w), dtype=bool)
        mask[0, 0] = True  # only 1 pixel — below min_pixels=30
        depth = np.ones((h, w), dtype=np.float32)
        gt = np.full((h, w), 10.0, dtype=np.float32)
        s, sh = calibrate_depth_per_object(depth, gt, mask)
        assert s == 1.0 and sh == 0.0

    def test_recovers_scale_with_enough_pixels(self):
        h, w = 20, 20
        mask = np.ones((h, w), dtype=bool)
        depth = np.full((h, w), 2.0, dtype=np.float32)
        gt = np.full((h, w), 10.0, dtype=np.float32)  # target: scale*2+shift=10 → scale=5,shift=0
        s, sh = calibrate_depth_per_object(depth, gt, mask, min_pixels=1)
        assert abs(s * 2.0 + sh - 10.0) < 0.1


# ── derive_detections ─────────────────────────────────────────────────────────

# Verifies that connected-component detection correctly finds objects, drops
# components below the minimum size threshold, ignores the background class,
# and returns detections sorted by area (largest first).
class TestDeriveDetections:
    def _seg_with_blob(self, h, w, class_id, y0, y1, x0, x1):
        seg = np.zeros((h, w), dtype=np.uint8)
        seg[y0:y1, x0:x1] = class_id
        return seg

    def test_single_pedestrian_blob_detected(self):
        seg = self._seg_with_blob(100, 100, CLASS_PEDESTRIAN, 10, 50, 10, 50)
        dets = derive_detections(seg, min_area=1)
        assert len(dets) == 1
        assert dets[0].class_id == CLASS_PEDESTRIAN

    def test_area_below_threshold_dropped(self):
        seg = self._seg_with_blob(100, 100, CLASS_VEHICLE, 10, 12, 10, 12)  # 4 px
        dets = derive_detections(seg, min_area=10)
        assert len(dets) == 0

    def test_background_class_not_detected(self):
        seg = np.zeros((50, 50), dtype=np.uint8)  # all background
        dets = derive_detections(seg, min_area=1)
        assert len(dets) == 0

    def test_detections_sorted_by_area_descending(self):
        seg = np.zeros((100, 200), dtype=np.uint8)
        seg[10:50, 10:50] = CLASS_PEDESTRIAN   # 40×40 = 1600 px
        seg[60:70, 60:70] = CLASS_PEDESTRIAN   # 10×10 = 100 px
        dets = derive_detections(seg, min_area=1)
        assert len(dets) == 2
        assert dets[0].area > dets[1].area

    def test_mask_shape_matches_input(self):
        h, w = 80, 120
        seg = self._seg_with_blob(h, w, CLASS_VEHICLE, 5, 30, 5, 30)
        dets = derive_detections(seg, min_area=1)
        assert dets[0].mask.shape == (h, w)
        assert dets[0].mask.dtype == bool

    def test_two_classes_both_detected(self):
        seg = np.zeros((100, 100), dtype=np.uint8)
        seg[10:40, 10:40] = CLASS_PEDESTRIAN
        seg[60:90, 60:90] = CLASS_VEHICLE
        dets = derive_detections(seg, min_area=1)
        class_ids = {d.class_id for d in dets}
        assert CLASS_PEDESTRIAN in class_ids
        assert CLASS_VEHICLE in class_ids
