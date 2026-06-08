"""Tests for the model-loading utilities — no downloads or GPU required.

These tests verify the correctness of an internal fix applied to the
ADE20K segmentation model: certain internal residual layers ship with
random uninitialised weights that must be zeroed out before the model
is used. If this fix is not applied correctly, those layers add random
noise to the output and reduce accuracy.

All tests use a small dummy model that mirrors the relevant structure
of the real model, so no network access or GPU is needed.
"""
import torch
import torch.nn as nn
import pytest

from src.models import _init_residual_layer1_as_identity


def _make_dummy_dpt_neck():
    """Minimal model that mirrors the residual_layer1 naming pattern."""
    class FusionLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.residual_layer1 = nn.Sequential(
                nn.Conv2d(32, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, 32, 3, padding=1),
                nn.BatchNorm2d(32),
            )

    class Neck(nn.Module):
        def __init__(self):
            super().__init__()
            self.fusion_stage = nn.ModuleDict({
                "layers": nn.ModuleList([FusionLayer(), FusionLayer()])
            })

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.neck = Neck()
            # An unrelated Conv that must NOT be patched.
            self.head = nn.Conv2d(32, 4, 1)

    return DummyModel()


# Verifies that after the fix: all Conv2d weights are zero, BatchNorm layers
# are set to pass-through (weight=1, bias=0), and no unrelated layers are changed.
class TestInitResidualLayer1AsIdentity:
    def setup_method(self):
        self.model = _make_dummy_dpt_neck()
        # Confirm weights are non-zero before patching.
        for name, m in self.model.named_modules():
            if "residual_layer1" in name and isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)  # ensure non-zero

    def test_all_conv_weights_zeroed(self):
        _init_residual_layer1_as_identity(self.model)
        for name, m in self.model.named_modules():
            if "residual_layer1" in name and isinstance(m, nn.Conv2d):
                assert m.weight.data.abs().max() == 0.0, f"{name} not zeroed"

    def test_conv_bias_zeroed(self):
        for name, m in self.model.named_modules():
            if "residual_layer1" in name and isinstance(m, nn.Conv2d):
                if m.bias is not None:
                    nn.init.normal_(m.bias)
        _init_residual_layer1_as_identity(self.model)
        for name, m in self.model.named_modules():
            if "residual_layer1" in name and isinstance(m, nn.Conv2d):
                if m.bias is not None:
                    assert m.bias.data.abs().max() == 0.0, f"{name} bias not zeroed"

    def test_bn_weight_is_one(self):
        _init_residual_layer1_as_identity(self.model)
        for name, m in self.model.named_modules():
            if "residual_layer1" in name and isinstance(m, nn.BatchNorm2d):
                assert (m.weight.data == 1.0).all(), f"{name} BN weight != 1"

    def test_bn_bias_is_zero(self):
        _init_residual_layer1_as_identity(self.model)
        for name, m in self.model.named_modules():
            if "residual_layer1" in name and isinstance(m, nn.BatchNorm2d):
                assert (m.bias.data == 0.0).all(), f"{name} BN bias != 0"

    def test_bn_running_stats_are_identity(self):
        _init_residual_layer1_as_identity(self.model)
        for name, m in self.model.named_modules():
            if "residual_layer1" in name and isinstance(m, nn.BatchNorm2d):
                assert (m.running_mean == 0.0).all(), f"{name} running_mean != 0"
                assert (m.running_var  == 1.0).all(), f"{name} running_var != 1"

    def test_unrelated_layers_not_modified(self):
        original_head_weight = self.model.head.weight.data.clone()
        _init_residual_layer1_as_identity(self.model)
        assert torch.equal(self.model.head.weight.data, original_head_weight), \
            "head conv was incorrectly modified"

    def test_identity_residual_passes_through_input(self):
        """With zeroed convs + identity BN, output of the residual block = input."""
        _init_residual_layer1_as_identity(self.model)
        layer = self.model.neck.fusion_stage["layers"][0].residual_layer1
        # Put BN in eval so running stats are used (not batch stats).
        layer.eval()
        x = torch.randn(1, 32, 8, 8)
        with torch.no_grad():
            out = layer(x)
        # Conv(0)*x = 0, BN(identity)(0) ≈ 0 → residual output is 0.
        # The residual block here is just the Sequential (no skip inside),
        # so output should be near-zero (all convs are zero).
        assert out.abs().max() < 1e-5, f"Sequential output not zero: {out.abs().max()}"
