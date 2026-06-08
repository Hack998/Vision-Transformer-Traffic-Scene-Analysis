"""Loads and caches the AI models for depth estimation and segmentation.

All loaders in this module are *lazy*: they only download and initialise a
model the first time that model is actually needed, then cache it in memory
so later calls return instantly. This avoids loading gigabyte-sized weights
at startup just to run a single phase.

Two model sets are managed here:

**Depth estimation — Depth Anything V2 (Large, outdoor)**
    Predicts how far away each pixel is, in metres. Available as a standard
    PyTorch model (for cloud GPUs) and as an OpenVINO IR (for the local
    Intel Iris Xe GPU).

**Semantic segmentation — SegFormer-B5 (Cityscapes)**
    Classifies every pixel as one of 19 traffic-scene categories. Available
    in the same two formats.

The correct model variant is selected automatically based on available
hardware (CUDA GPU → PyTorch; Intel iGPU → OpenVINO).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from src import config


def get_seg_backbone() -> str:
    """Return ``'cityscapes'`` or ``'ade'`` from the ``SEG_BACKBONE`` env var.

    Default is ``'ade'`` (DPT-large-ADE).
    Set ``SEG_BACKBONE=cityscapes`` to activate SegFormer-B5 Cityscapes.
    """
    backbone = os.environ.get("SEG_BACKBONE", "ade")
    if backbone not in ("cityscapes", "ade"):
        raise ValueError(
            f"Unknown SEG_BACKBONE={backbone!r}. Valid: 'cityscapes', 'ade'."
        )
    return backbone


def get_depth_backbone() -> str:
    """Return ``'metric'`` or ``'relative'`` from the ``DEPTH_BACKBONE`` env var.

    Default is ``'relative'`` (DPT-Hybrid MiDaS).
    Set ``DEPTH_BACKBONE=metric`` to activate the Depth Anything V2 metric model.
    """
    backbone = os.environ.get("DEPTH_BACKBONE", "relative")
    if backbone not in ("metric", "relative"):
        raise ValueError(
            f"Unknown DEPTH_BACKBONE={backbone!r}. Valid: 'metric', 'relative'."
        )
    return backbone


def select_model_profile() -> str:
    """Return the active profile string.

    Order: ``MODEL_PROFILE`` env var → CUDA available → local default.
    """
    override = os.environ.get("MODEL_PROFILE")
    if override:
        if override not in config.DPT_DEPTH_HF_BY_PROFILE:
            raise ValueError(
                f"Unknown MODEL_PROFILE={override!r}. "
                f"Valid: {sorted(config.DPT_DEPTH_HF_BY_PROFILE)}."
            )
        return override

    try:
        import torch
        if torch.cuda.is_available():
            return config.MODEL_PROFILE_CLOUD
    except ImportError:
        pass
    return config.MODEL_PROFILE_LOCAL


def get_depth_repo(profile: str | None = None) -> str:
    """HF repo ID for the depth checkpoint of the given profile."""
    profile = profile or select_model_profile()
    return config.DPT_DEPTH_HF_BY_PROFILE[profile]


def get_seg_repo() -> str:
    """HF repo ID for the segmentation checkpoint (profile-independent)."""
    return config.DPT_SEG_HF


@lru_cache(maxsize=2)
def load_depth_processor(profile: str | None = None):
    """Return a cached ``DPTImageProcessor`` for the depth model."""
    from transformers import DPTImageProcessor
    profile = profile or select_model_profile()
    return DPTImageProcessor.from_pretrained(get_depth_repo(profile))


@lru_cache(maxsize=1)
def load_seg_processor():
    """Return a cached ``DPTImageProcessor`` for the segmentation model."""
    from transformers import DPTImageProcessor
    return DPTImageProcessor.from_pretrained(get_seg_repo())


def select_torch_device():
    """Return ``torch.device('cuda')`` if a CUDA GPU is present, else CPU.

    Intel XPUs / Iris Xe go through OpenVINO in Checkpoint 4, not torch.
    """
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@lru_cache(maxsize=2)
def load_depth_model_torch(profile: str | None = None):
    """Return a cached ``DPTForDepthEstimation`` in eval mode on CPU.

    First call triggers a ~470 MB (hybrid) or ~1.3 GB (large) download from
    HF Hub into ``~/.cache/huggingface/hub/``. Subsequent calls are instant.
    Move to a target device with ``model.to(device)`` outside this loader.
    """
    from transformers import DPTForDepthEstimation
    profile = profile or select_model_profile()
    model = DPTForDepthEstimation.from_pretrained(get_depth_repo(profile))
    model.eval()
    return model


def _init_residual_layer1_as_identity(model) -> None:
    """Zero out uninitialised residual connections in the ADE20K segmentation model.

    The ADE20K model ships with certain internal shortcut layers that were
    never trained and contain random noise. Setting their weights to zero
    makes them mathematically invisible (output = input + 0), which prevents
    random noise from corrupting the early inference passes.
    """
    import torch.nn as nn
    for name, module in model.named_modules():
        if "residual_layer1" not in name:
            continue
        if isinstance(module, nn.Conv2d):
            nn.init.zeros_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
            module.running_mean.zero_()
            module.running_var.fill_(1.0)


@lru_cache(maxsize=1)
def load_seg_model_torch():
    """Load the ADE20K segmentation model in PyTorch.

    Downloads ~1.3 GB on the first call; subsequent calls return the cached
    instance instantly. Applies the identity-residual fix to eliminate the
    uninitialised noise layers before returning.
    """
    from transformers import DPTForSemanticSegmentation
    model = DPTForSemanticSegmentation.from_pretrained(get_seg_repo())
    _init_residual_layer1_as_identity(model)
    model.eval()
    return model


# --- OpenVINO --------------------------------------------------------------


# Fixed input sizes match the DPTImageProcessor output shapes from Phase 2.
OV_DEPTH_INPUT_HW: tuple[int, int] = (384, 384)
OV_SEG_INPUT_HW: tuple[int, int] = (480, 480)

# Default OpenVINO compile-target. ``AUTO`` picks GPU (Iris Xe) when the user
# is in the ``render`` group and ``intel-opencl-icd`` / ``intel-level-zero-gpu``
# are installed; otherwise falls back to CPU silently. Set ``OV_DEVICE=GPU``
# in the env to force GPU and fail loudly if unavailable.
OV_DEFAULT_DEVICE: str = "AUTO"


def get_ov_device() -> str:
    """Return the OpenVINO compile-target string from the ``OV_DEVICE`` env var."""
    return os.environ.get("OV_DEVICE", OV_DEFAULT_DEVICE)


def select_runtime() -> str:
    """Return ``'cuda'`` | ``'openvino'`` | ``'cpu'`` for runtime inference."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    try:
        import openvino  # noqa: F401
        return "openvino"
    except ImportError:
        return "cpu"


def ov_ir_dir(profile: str | None = None, kind: str = "depth") -> Path:
    """Cache directory for an OpenVINO IR conversion."""
    profile = profile or select_model_profile()
    if kind == "depth":
        repo = get_depth_repo(profile)
    elif kind == "seg":
        repo = get_seg_repo()
    else:
        raise ValueError(f"kind must be 'depth' or 'seg', got {kind!r}")
    return config.MODELS_OV_DIR / repo.replace("/", "_")


class _OVCompiledModel:
    """Forward-pass wrapper over an OpenVINO compiled model.

    Call signature: ``ov_model(pixel_values_np)`` where ``pixel_values_np`` is a
    contiguous ``np.float32`` array of shape ``[B, 3, H, W]``. Returns the first
    (and only) model output as ``np.ndarray``.
    """

    def __init__(self, compiled):
        self._compiled = compiled

    def __call__(self, pixel_values):
        return self._compiled([pixel_values])[self._compiled.output(0)]

    @property
    def device(self) -> str:
        try:
            value = self._compiled.get_property("EXECUTION_DEVICES")
            return value if isinstance(value, str) else ", ".join(value)
        except Exception:
            return "unknown"


@lru_cache(maxsize=8)
def _compile_ov_ir(xml_path: str, device: str) -> _OVCompiledModel:
    """Compile an OpenVINO model file for the specified hardware device.

    The compiled binary is cached to disk (``models/ov_cache/``) so that
    the expensive first-run GPU compilation (~20-30 s) is only done once.
    All subsequent runs reload the cached binary in ~1-2 s. The model is
    compiled in low-latency mode (one frame at a time), which is optimal
    for the single-frame inference this pipeline performs.
    """
    import openvino as ov
    config.MODELS_OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    core = ov.Core()
    core.set_property({"CACHE_DIR": str(config.MODELS_OV_CACHE_DIR)})
    model = core.read_model(xml_path)
    compiled = core.compile_model(
        model, device_name=device, config={"PERFORMANCE_HINT": "LATENCY"}
    )
    return _OVCompiledModel(compiled)


def _save_ir(torch_module, example_input, ir_dir: Path) -> None:
    """Convert ``torch_module`` to OpenVINO IR and persist to ``ir_dir``.

    Idempotent: skips conversion if ``openvino_model.xml`` already exists.
    """
    import openvino as ov
    xml_path = ir_dir / "openvino_model.xml"
    if xml_path.is_file():
        return
    ir_dir.mkdir(parents=True, exist_ok=True)
    ov_model = ov.convert_model(torch_module, example_input=example_input)
    ov.save_model(ov_model, str(xml_path))


def _convert_depth_to_ov(profile: str, ir_dir: Path) -> None:
    if (ir_dir / "openvino_model.xml").is_file():
        return
    import torch

    class _DepthForExport(torch.nn.Module):
        def __init__(self, hf_model):
            super().__init__()
            self.hf_model = hf_model

        def forward(self, pixel_values):
            return self.hf_model(pixel_values=pixel_values).predicted_depth

    hf_model = load_depth_model_torch(profile)
    wrapped = _DepthForExport(hf_model).eval()
    h, w = OV_DEPTH_INPUT_HW
    example = torch.zeros(1, 3, h, w)
    _save_ir(wrapped, example, ir_dir)


def _convert_seg_to_ov(ir_dir: Path) -> None:
    if (ir_dir / "openvino_model.xml").is_file():
        return
    import torch

    class _SegForExport(torch.nn.Module):
        def __init__(self, hf_model):
            super().__init__()
            self.hf_model = hf_model

        def forward(self, pixel_values):
            return self.hf_model(pixel_values=pixel_values).logits

    hf_model = load_seg_model_torch()
    wrapped = _SegForExport(hf_model).eval()
    h, w = OV_SEG_INPUT_HW
    example = torch.zeros(1, 3, h, w)
    _save_ir(wrapped, example, ir_dir)


@lru_cache(maxsize=2)
def load_depth_model_ov(profile: str | None = None, device: str | None = None) -> _OVCompiledModel:
    """OpenVINO-compiled depth model. Converts and caches IR on first call.

    ``device`` is passed verbatim to ``openvino.Core.compile_model`` — common
    values: ``"AUTO"``, ``"CPU"``, ``"GPU"``, ``"AUTO:GPU,CPU"``. ``None``
    resolves via ``get_ov_device()`` (env-var ``OV_DEVICE`` → ``"AUTO"``).
    """
    profile = profile or select_model_profile()
    device = device or get_ov_device()
    ir_dir = ov_ir_dir(profile, "depth")
    _convert_depth_to_ov(profile, ir_dir)
    return _compile_ov_ir(str(ir_dir / "openvino_model.xml"), device)


@lru_cache(maxsize=1)
def load_seg_model_ov(device: str | None = None) -> _OVCompiledModel:
    """OpenVINO-compiled segmentation model. Converts and caches IR on first call."""
    device = device or get_ov_device()
    ir_dir = ov_ir_dir(None, "seg")
    _convert_seg_to_ov(ir_dir)
    return _compile_ov_ir(str(ir_dir / "openvino_model.xml"), device)


# --- Depth Anything V2 (metric depth backbone) -------------------------------
# Outputs depth directly in metres. No extra calibration step needed because
# the model was fine-tuned on KITTI outdoor sequences.


@lru_cache(maxsize=1)
def load_depth_metric_processor():
    """Cached ``AutoImageProcessor`` for the metric depth model (518×518 inputs)."""
    from transformers import AutoImageProcessor
    return AutoImageProcessor.from_pretrained(config.DEPTH_METRIC_HF)


@lru_cache(maxsize=1)
def load_depth_metric_model_torch():
    """Cached ``AutoModelForDepthEstimation`` for the metric backbone in eval mode on CPU."""
    from transformers import AutoModelForDepthEstimation
    model = AutoModelForDepthEstimation.from_pretrained(config.DEPTH_METRIC_HF)
    model.eval()
    return model


def ov_ir_dir_metric() -> Path:
    """Cache directory for the metric depth model OV IR."""
    return config.MODELS_OV_DIR / config.DEPTH_METRIC_HF.replace("/", "_")


def _convert_depth_metric_to_ov(ir_dir: Path) -> None:
    if (ir_dir / "openvino_model.xml").is_file():
        return
    import torch

    class _DepthMetricForExport(torch.nn.Module):
        def __init__(self, hf_model):
            super().__init__()
            self.hf_model = hf_model

        def forward(self, pixel_values):
            return self.hf_model(pixel_values=pixel_values).predicted_depth

    hf_model = load_depth_metric_model_torch()
    wrapped = _DepthMetricForExport(hf_model).eval()
    h, w = config.OV_DEPTH_METRIC_INPUT_HW
    example = torch.zeros(1, 3, h, w)
    _save_ir(wrapped, example, ir_dir)


@lru_cache(maxsize=1)
def load_depth_metric_model_ov(device: str | None = None) -> _OVCompiledModel:
    """OpenVINO-compiled metric depth model. Converts and caches IR on first call."""
    device = device or get_ov_device()
    ir_dir = ov_ir_dir_metric()
    _convert_depth_metric_to_ov(ir_dir)
    return _compile_ov_ir(str(ir_dir / "openvino_model.xml"), device)


# --- SegFormer-B5 Cityscapes (segmentation backbone) -------------------------
# Classifies every pixel into one of 19 Cityscapes traffic-scene categories.
# Outputs a probability map at 1/4 the input resolution; resized back up in
# postprocess.py.


@lru_cache(maxsize=1)
def load_seg_cityscapes_processor():
    """Cached ``SegformerImageProcessor`` for the Cityscapes seg model."""
    from transformers import SegformerImageProcessor
    return SegformerImageProcessor.from_pretrained(config.SEG_CITYSCAPES_HF)


@lru_cache(maxsize=1)
def load_seg_cityscapes_model_torch():
    """Cached ``SegformerForSemanticSegmentation`` in eval mode on CPU."""
    from transformers import SegformerForSemanticSegmentation
    model = SegformerForSemanticSegmentation.from_pretrained(config.SEG_CITYSCAPES_HF)
    model.eval()
    return model


def ov_ir_dir_seg_cityscapes() -> Path:
    """Cache directory for the Cityscapes seg model OV IR."""
    return config.MODELS_OV_DIR / config.SEG_CITYSCAPES_HF.replace("/", "_")


def _convert_seg_cityscapes_to_ov(ir_dir: Path) -> None:
    if (ir_dir / "openvino_model.xml").is_file():
        return
    import torch

    class _SegCityscapesForExport(torch.nn.Module):
        def __init__(self, hf_model):
            super().__init__()
            self.hf_model = hf_model

        def forward(self, pixel_values):
            return self.hf_model(pixel_values=pixel_values).logits

    hf_model = load_seg_cityscapes_model_torch()
    wrapped = _SegCityscapesForExport(hf_model).eval()
    h, w = config.OV_SEG_CITYSCAPES_INPUT_HW
    example = torch.zeros(1, 3, h, w)
    _save_ir(wrapped, example, ir_dir)


@lru_cache(maxsize=1)
def load_seg_cityscapes_model_ov(device: str | None = None) -> _OVCompiledModel:
    """OpenVINO-compiled Cityscapes seg model. Converts and caches IR on first call."""
    device = device or get_ov_device()
    ir_dir = ov_ir_dir_seg_cityscapes()
    _convert_seg_cityscapes_to_ov(ir_dir)
    return _compile_ov_ir(str(ir_dir / "openvino_model.xml"), device)


# --- INT8 quantisation (optional, deferred) ----------------------------------
# Reduces model weights from 32-bit floats to 8-bit integers, roughly halving
# memory use and speeding up inference. Requires ≥16 GB RAM for the 335 M-param
# depth model; deferred on the local machine.


def get_ov_precision() -> str:
    """Return ``'int8'`` or ``'fp32'`` from the ``OV_PRECISION`` env var.

    Default is ``'fp32'``.  Set ``OV_PRECISION=int8`` to use the quantized IRs
    (requires :func:`quantize_depth_ir` and :func:`quantize_seg_ir` to have run
    at least once to populate ``models/ov_int8/``).
    """
    prec = os.environ.get("OV_PRECISION", "fp32").lower()
    if prec not in ("fp32", "int8"):
        raise ValueError(f"Unknown OV_PRECISION={prec!r}. Valid: 'fp32', 'int8'.")
    return prec


def ov_int8_dir_metric() -> Path:
    """Cache directory for the INT8 metric depth OV IR."""
    return config.MODELS_OV_INT8_DIR / config.DEPTH_METRIC_HF.replace("/", "_")


def ov_int8_dir_seg_cityscapes() -> Path:
    """Cache directory for the INT8 Cityscapes seg OV IR."""
    return config.MODELS_OV_INT8_DIR / config.SEG_CITYSCAPES_HF.replace("/", "_")


def quantize_depth_ir(
    calibration_data: list,
    int8_dir: Path | None = None,
) -> Path:
    """Quantize the FP32 metric depth OV IR to INT8 using NNCF PTQ.

    Parameters
    ----------
    calibration_data
        List of ``np.float32`` arrays of shape ``(1, 3, 518, 518)``.
    int8_dir
        Output directory; defaults to :func:`ov_int8_dir_metric`.

    Returns
    -------
    ``Path`` to the INT8 IR directory (idempotent — returns immediately if
    ``openvino_model.xml`` already exists there).
    """
    import nncf
    import openvino as ov

    int8_dir = int8_dir or ov_int8_dir_metric()
    xml_out = int8_dir / "openvino_model.xml"
    if xml_out.is_file():
        return int8_dir

    int8_dir.mkdir(parents=True, exist_ok=True)
    fp32_model = ov.Core().read_model(str(ov_ir_dir_metric() / "openvino_model.xml"))
    # NNCF requires every tensor to have a name; patch any unnamed outputs.
    for i, out in enumerate(fp32_model.outputs):
        if not out.get_names():
            out.tensor.set_names({f"output_{i}"})
    dataset = nncf.Dataset(calibration_data)
    quantized = nncf.quantize(
        fp32_model,
        dataset,
        preset=nncf.QuantizationPreset.MIXED,
        subset_size=len(calibration_data),
    )
    ov.serialize(quantized, str(xml_out))
    return int8_dir


def quantize_seg_ir(
    calibration_data: list,
    int8_dir: Path | None = None,
) -> Path:
    """Quantize the FP32 Cityscapes seg OV IR to INT8 using NNCF PTQ.

    Parameters
    ----------
    calibration_data
        List of ``np.float32`` arrays of shape ``(1, 3, 512, 512)``.
    int8_dir
        Output directory; defaults to :func:`ov_int8_dir_seg_cityscapes`.

    Returns
    -------
    ``Path`` to the INT8 IR directory (idempotent).
    """
    import nncf
    import openvino as ov

    int8_dir = int8_dir or ov_int8_dir_seg_cityscapes()
    xml_out = int8_dir / "openvino_model.xml"
    if xml_out.is_file():
        return int8_dir

    int8_dir.mkdir(parents=True, exist_ok=True)
    fp32_model = ov.Core().read_model(str(ov_ir_dir_seg_cityscapes() / "openvino_model.xml"))
    dataset = nncf.Dataset(calibration_data)
    quantized = nncf.quantize(
        fp32_model,
        dataset,
        preset=nncf.QuantizationPreset.MIXED,
        subset_size=len(calibration_data),
    )
    ov.serialize(quantized, str(xml_out))
    return int8_dir


@lru_cache(maxsize=1)
def load_depth_metric_model_ov_int8(device: str | None = None) -> _OVCompiledModel:
    """OpenVINO-compiled INT8 metric depth model.

    Raises ``FileNotFoundError`` if the INT8 IR has not been generated yet —
    run :func:`quantize_depth_ir` first.
    """
    device = device or get_ov_device()
    xml_path = ov_int8_dir_metric() / "openvino_model.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(
            f"INT8 depth IR not found at {ov_int8_dir_metric()}. "
            "Run models.quantize_depth_ir(calibration_data) first."
        )
    return _compile_ov_ir(str(xml_path), device)


@lru_cache(maxsize=1)
def load_seg_cityscapes_model_ov_int8(device: str | None = None) -> _OVCompiledModel:
    """OpenVINO-compiled INT8 Cityscapes seg model.

    Raises ``FileNotFoundError`` if the INT8 IR has not been generated yet —
    run :func:`quantize_seg_ir` first.
    """
    device = device or get_ov_device()
    xml_path = ov_int8_dir_seg_cityscapes() / "openvino_model.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(
            f"INT8 seg IR not found at {ov_int8_dir_seg_cityscapes()}. "
            "Run models.quantize_seg_ir(calibration_data) first."
        )
    return _compile_ov_ir(str(xml_path), device)
