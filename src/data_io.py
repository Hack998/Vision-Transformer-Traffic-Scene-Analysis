"""Finds and loads the KITTI traffic image datasets.

The system uses two KITTI datasets:

* **Depth dataset** (``kitti-depth-estimation-selection``) — real traffic
  photographs each paired with a sparse depth map recorded by the car's
  LiDAR sensor. Used to measure how accurately the AI estimates distance
  to objects (PR-02 evaluation).

* **Semantic dataset** (``klemenko/kitti-dataset``) — 200 traffic images
  with pixel-level class labels (pedestrian, vehicle, traffic sign,
  background). Used to measure how accurately the AI classifies each
  pixel (PR-01 evaluation).

**Automatic dataset discovery:** On Kaggle the datasets are already mounted
and are found directly. On Colab or a local machine they are downloaded
automatically using the Kaggle API. You can also point to manually placed
data by setting the ``KITTI_DEPTH_ROOT`` or ``KITTI_SEMANTIC_ROOT``
environment variables.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src import config


@dataclass(frozen=True)
class KittiDepthSample:
    image_path: Path
    gt_depth_path: Path


@dataclass(frozen=True)
class KittiSemanticSample:
    image_path: Path
    gt_label_path: Path


def detect_environment() -> str:
    """Return ``'kaggle'``, ``'colab'`` or ``'local'``."""
    if Path("/kaggle/input").is_dir() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return "kaggle"
    if "google.colab" in sys.modules:
        return "colab"
    return "local"


def _slug(env_var: str, default: str) -> str:
    return os.environ.get(env_var, default)


def _kagglehub_download(slug: str) -> Path:
    """Download a Kaggle dataset via :mod:`kagglehub` and return its root path."""
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "kagglehub is required for local/Colab dataset download. "
            "Install with `pip install kagglehub` and place a kaggle.json "
            "API token at ~/.kaggle/kaggle.json — or download the data "
            "manually and set KITTI_DEPTH_ROOT / KITTI_SEMANTIC_ROOT."
        ) from exc
    return Path(kagglehub.dataset_download(slug))


def _find_paired_siblings(root: Path, name_a: str, name_b: str) -> Path | None:
    """Return the parent directory under ``root`` whose direct children include
    sub-directories named ``name_a`` *and* ``name_b``. ``None`` if not found.
    """
    if not root.is_dir():
        return None
    for cand in root.rglob(name_a):
        if cand.is_dir() and (cand.parent / name_b).is_dir():
            return cand.parent
    return None


def _resolve_root(
    env_override: str,
    name_a: str,
    name_b: str,
    kaggle_search_paths: tuple[Path, ...],
    cache_dir: Path,
    kagglehub_slug_default: str,
    kagglehub_slug_env_var: str,
    description: str,
) -> Path:
    """Generic resolver shared by depth and semantic datasets.

    Search order:
      1. ``$<env_override>`` (manual override).
      2. Kaggle-attached input dirs (only when running on Kaggle).
      3. Local cache directory (``cache_dir``).
      4. ``kagglehub.dataset_download(<slug>)`` then search the result.
    """
    override = os.environ.get(env_override)
    if override:
        return Path(override)

    if detect_environment() == "kaggle":
        for cand in kaggle_search_paths:
            target = _find_paired_siblings(cand, name_a, name_b)
            if target is not None:
                return target
        raise FileNotFoundError(
            f"Cannot locate {description} in /kaggle/input. "
            f"Attach the dataset to the kernel."
        )

    target = _find_paired_siblings(cache_dir, name_a, name_b)
    if target is not None:
        return target

    slug = _slug(kagglehub_slug_env_var, kagglehub_slug_default)
    downloaded = _kagglehub_download(slug)
    target = _find_paired_siblings(downloaded, name_a, name_b)
    if target is None:
        raise FileNotFoundError(
            f"Cannot locate {description} under {downloaded}. "
            f"Verify the slug or set {env_override} manually."
        )
    return target


def resolve_kitti_depth_root() -> Path:
    """Return a directory that has ``image/`` and ``groundtruth_depth/`` siblings."""
    return _resolve_root(
        env_override="KITTI_DEPTH_ROOT",
        name_a="image",
        name_b="groundtruth_depth",
        kaggle_search_paths=(
            Path("/kaggle/input/kitti-depth-estimation-selection"),
            Path("/kaggle/input"),
        ),
        cache_dir=config.DATA_DIR / "kitti_depth",
        kagglehub_slug_default=config.KITTI_DEPTH_KAGGLE_SLUG,
        kagglehub_slug_env_var="KITTI_DEPTH_KAGGLE_SLUG",
        description="KITTI depth selection (image/ + groundtruth_depth/)",
    )


def resolve_kitti_semantic_root() -> Path:
    """Return a directory that has ``image_2/`` and ``semantic/`` siblings."""
    return _resolve_root(
        env_override="KITTI_SEMANTIC_ROOT",
        name_a="image_2",
        name_b="semantic",
        kaggle_search_paths=(Path("/kaggle/input"),),
        cache_dir=config.DATA_DIR / "kitti_semantic",
        kagglehub_slug_default=config.KITTI_SEMANTIC_KAGGLE_SLUG,
        kagglehub_slug_env_var="KITTI_SEMANTIC_KAGGLE_SLUG",
        description="KITTI semantic seg (image_2/ + semantic/)",
    )


def list_kitti_depth_samples(root: Path | None = None) -> list[KittiDepthSample]:
    """Pair RGB images with sparse LiDAR depth GT.

    KITTI selection filename convention::

        2011_09_26_drive_0002_sync_image_0000000005_image_02.png
        2011_09_26_drive_0002_sync_groundtruth_depth_0000000005_image_02.png
    """
    if root is None:
        root = resolve_kitti_depth_root()
    image_dir = root / "image"
    gt_dir = root / "groundtruth_depth"
    if not image_dir.is_dir() or not gt_dir.is_dir():
        raise FileNotFoundError(f"Expected {image_dir} and {gt_dir} to exist.")

    samples: list[KittiDepthSample] = []
    for image_path in sorted(image_dir.glob("*.png")):
        gt_name = image_path.name.replace("_sync_image_", "_sync_groundtruth_depth_")
        gt_path = gt_dir / gt_name
        if gt_path.exists():
            samples.append(KittiDepthSample(image_path, gt_path))
    if not samples:
        raise FileNotFoundError(f"No paired depth samples found under {root}.")
    return samples


def list_kitti_semantic_samples(root: Path | None = None) -> list[KittiSemanticSample]:
    """Pair RGB training frames with their Cityscapes-style label IDs."""
    if root is None:
        root = resolve_kitti_semantic_root()
    image_dir = root / "image_2"
    label_dir = root / "semantic"
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"Expected {image_dir} and {label_dir} to exist.")

    samples: list[KittiSemanticSample] = []
    for image_path in sorted(image_dir.glob("*.png")):
        label_path = label_dir / image_path.name
        if label_path.exists():
            samples.append(KittiSemanticSample(image_path, label_path))
    if not samples:
        raise FileNotFoundError(f"No paired semantic samples found under {root}.")
    return samples


def load_image_rgb(path: Path) -> np.ndarray:
    """Read an image as an RGB ``np.uint8`` array of shape ``(H, W, 3)``."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_kitti_depth_gt(path: Path) -> np.ndarray:
    """Decode KITTI depth GT (uint16 PNG, value = ``meters * 256``).

    Pixels with raw value 0 indicate no LiDAR return; they become ``np.nan``
    in the returned ``float32`` metric-meter array.
    """
    raw = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH)
    if raw is None:
        raise FileNotFoundError(path)
    meters = raw.astype(np.float32) / 256.0
    meters[raw == 0] = np.nan
    return meters


def load_kitti_semantic_gt(path: Path) -> np.ndarray:
    """Cityscapes-style semantic label IDs as ``np.uint8`` ``(H, W)``."""
    arr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise FileNotFoundError(path)
    return arr
