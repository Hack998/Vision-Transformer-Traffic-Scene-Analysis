"""Project-wide constants and directory paths.

This is the single source of truth for every hard-coded value in the project:
AI model checkpoint names, dataset identifiers, folder locations on disk, and
fixed numerical constants such as the image resolution required by each model.

Every other source module imports these values at startup. Nothing expensive
happens here — no data is downloaded, no models are loaded, no hardware is
touched.
"""

from __future__ import annotations

from pathlib import Path

# --- Reproducibility ---------------------------------------------------------
# Fixed seed used everywhere random choices are made (dataset frame sampling,
# NumPy, PyTorch). Ensures all evaluation runs produce identical results.
RANDOM_SEED: int = 42

# --- AI model checkpoints ----------------------------------------------------
# Model identifiers on the Hugging Face Hub. The code downloads these
# automatically on first use and caches them in ~/.cache/huggingface/hub/.
# "Profile" controls which depth model to use depending on hardware.
MODEL_PROFILE_LOCAL: str = "hybrid_local"
MODEL_PROFILE_CLOUD: str = "large_cloud"

# Hugging Face checkpoint IDs per profile.
DPT_DEPTH_HF_BY_PROFILE: dict[str, str] = {
    MODEL_PROFILE_LOCAL: "Intel/dpt-hybrid-midas",
    MODEL_PROFILE_CLOUD: "Intel/dpt-large",
}
# Segmentation checkpoint — ADE20K head.
DPT_SEG_HF: str = "Intel/dpt-large-ade"

# Segmentation model — SegFormer-B5 trained on Cityscapes (19 traffic categories).
# Used in the current default pipeline.
SEG_CITYSCAPES_HF: str = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
# SegFormer outputs at 1/4 of the input resolution; 512×512 input fits the
# integrated GPU memory and still gives good accuracy on KITTI frames.
OV_SEG_CITYSCAPES_INPUT_HW: tuple[int, int] = (512, 512)

# Depth model — Depth Anything V2 (Large), fine-tuned on outdoor KITTI data.
# Outputs depth directly in metres — no separate calibration step is needed.
DEPTH_METRIC_HF: str = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
# The model expects 518×518 square inputs (37 patches × 14 px per patch).
OV_DEPTH_METRIC_INPUT_HW: tuple[int, int] = (518, 518)

# --- Filesystem layout -------------------------------------------------------
# All paths are resolved relative to this file so the project works correctly
# regardless of where Python is launched from (e.g. the notebook/ folder).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_OV_DIR: Path = PROJECT_ROOT / "models" / "ov"
MODELS_OV_INT8_DIR: Path = PROJECT_ROOT / "models" / "ov_int8"
# On-disk cache for compiled OpenVINO kernels. The first run compiles the
# model for the specific GPU hardware (~20-30 s); subsequent runs reload the
# compiled binary faster, making startup much faster after the first time.
MODELS_OV_CACHE_DIR: Path = PROJECT_ROOT / "models" / "ov_cache"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"

# --- Kaggle dataset identifiers ----------------------------------------------
# These are the public Kaggle dataset names used to download the KITTI data
# automatically. Override by setting the corresponding environment variables
# before the first dataset call if you have placed the data manually.
KITTI_DEPTH_KAGGLE_SLUG: str = "awsaf49/kitti-depth-estimation-selection"
KITTI_SEMANTIC_KAGGLE_SLUG: str = "klemenko/kitti-dataset"
