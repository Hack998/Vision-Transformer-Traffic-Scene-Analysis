"""Tests for the inference utility functions — no models are downloaded or run.

These tests exercise the helper that computes what image resolution to use
when feeding a wide-format KITTI frame into the segmentation model. The
correct resolution must preserve the original aspect ratio and be divisible
by the model's patch size (32 pixels), otherwise the model will produce
distorted or incorrectly shaped output.
"""
import pytest
from src.inference import _ar_seg_size


# Verifies that the aspect-ratio-preserving resize helper always produces
# dimensions that are multiples of 32 and do not distort wide or tall images.
class TestArSegSize:
    def test_wide_image_long_edge_is_width(self):
        result = _ar_seg_size(352, 1216)
        assert result["width"] == 1024
        assert result["height"] < result["width"]

    def test_portrait_image_long_edge_is_height(self):
        result = _ar_seg_size(1216, 352)
        assert result["height"] == 1024
        assert result["height"] > result["width"]

    def test_square_image(self):
        result = _ar_seg_size(512, 512)
        assert result["height"] == result["width"]

    def test_both_dims_divisible_by_mul(self):
        for h, w in [(352, 1216), (375, 1242), (480, 640), (100, 300)]:
            r = _ar_seg_size(h, w)
            assert r["height"] % 32 == 0, f"height {r['height']} not mult of 32 for {h}x{w}"
            assert r["width"]  % 32 == 0, f"width {r['width']} not mult of 32 for {h}x{w}"

    def test_minimum_size_clamp(self):
        # Very small image must still produce at least mul×mul.
        result = _ar_seg_size(1, 1)
        assert result["height"] >= 32
        assert result["width"]  >= 32

    def test_custom_target_long(self):
        result = _ar_seg_size(352, 1216, target_long=512)
        assert result["width"] == 512

    def test_custom_mul(self):
        result = _ar_seg_size(352, 1216, mul=14)
        assert result["height"] % 14 == 0
        assert result["width"]  % 14 == 0

    def test_aspect_ratio_preserved_within_one_mul(self):
        h, w = 352, 1216
        r = _ar_seg_size(h, w)
        original_ratio = w / h
        result_ratio   = r["width"] / r["height"]
        # Allow up to one mul (32px) rounding error relative to long edge.
        assert abs(result_ratio - original_ratio) / original_ratio < 0.1

    def test_returns_dict_with_correct_keys(self):
        result = _ar_seg_size(100, 200)
        assert set(result.keys()) == {"height", "width"}
