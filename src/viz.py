"""Produces annotated visualisations from the pipeline outputs.

For each processed frame, this module creates a three-panel output image:
1. The original camera photo with coloured bounding boxes and distance labels
   drawn on every detected object (e.g. "pedestrian 8.3 m").
2. The 4-class segmentation overlay — background, pedestrians, vehicles, and
   traffic signs each coloured distinctly.
3. The metric depth heatmap — closer objects are brighter (warm colours),
   farther objects are darker (cool colours), clipped to the 0.5–80 m range
   of the car's LiDAR sensor.

The three functions here cover the three use-cases:
- ``render_frame`` — build the annotated arrays in memory (no files written).
- ``save_detection_visualization`` — save a PNG to the ``outputs/`` folder.
- ``show_frame_inline`` — display the panels in a Jupyter notebook.
- ``generate_demo_video`` — stitch multiple frames into an MP4 video.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from src import config
from src.postprocess import (
    Detection,
    PROJECT_CLASS_PALETTE,
    colorize_class_mask,
    compute_per_object_depth,
)


# ── drawing constants ────────────────────────────────────────────────────────

_BOX_THICKNESS: int = 2
_FONT_SCALE: float = 0.5
_FONT_THICKNESS: int = 1
_LIDAR_MAX_M: float = 80.0
_DEPTH_MIN_M: float = 0.5


def _draw_labeled_boxes(
    rgb_image: np.ndarray,
    detections: list[Detection],
    depth_metric: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return a copy of ``rgb_image`` with bboxes and distance labels overlaid.

    If ``depth_metric`` is provided, each label reads ``"<class> <d.d>m"``.
    Otherwise it reads ``"<class>"``.
    """
    import cv2

    out = rgb_image.copy()
    for det in detections:
        x, y, w, h = det.bbox
        color = PROJECT_CLASS_PALETTE.get(det.class_id, (255, 255, 255))
        cv2.rectangle(out, (x, y), (x + w, y + h), color, _BOX_THICKNESS)

        if depth_metric is not None:
            d_m = compute_per_object_depth(depth_metric, det)
            label = f"{det.class_name} {d_m:.1f}m" if np.isfinite(d_m) else det.class_name
        else:
            label = det.class_name

        text_y = y - 6 if y - 6 > 10 else y + 14
        cv2.putText(
            out, label, (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX, _FONT_SCALE, color,
            _FONT_THICKNESS, lineType=cv2.LINE_AA,
        )
    return out


def render_frame(
    rgb_image: np.ndarray,
    seg_4class: np.ndarray,
    depth_metric: np.ndarray,
    detections: list[Detection],
) -> dict:
    """Build all annotated arrays for one frame.

    Parameters
    ----------
    rgb_image
        ``(H, W, 3) uint8`` original RGB frame.
    seg_4class
        ``(H, W) uint8`` 4-class label map at original resolution.
    depth_metric
        ``(H, W) float32`` calibrated metric depth in metres.
    detections
        List of :class:`~src.postprocess.Detection` from :func:`~src.postprocess.derive_detections`.

    Returns
    -------
    dict with:
        ``annotated_rgb``   ``(H, W, 3) uint8`` — boxes + distance labels on the original RGB.
        ``seg_overlay``     ``(H, W, 3) uint8`` — coloured 4-class segmentation mask.
        ``depth_display``   ``(H, W) float32``  — depth clipped to [0.5, 80] m for display.
    """
    annotated_rgb = _draw_labeled_boxes(rgb_image, detections, depth_metric)
    seg_overlay = colorize_class_mask(seg_4class)
    depth_display = np.clip(depth_metric, _DEPTH_MIN_M, _LIDAR_MAX_M).astype(np.float32)
    return {
        "annotated_rgb": annotated_rgb,
        "seg_overlay": seg_overlay,
        "depth_display": depth_display,
    }


def save_detection_visualization(
    rgb_image: np.ndarray,
    seg_4class: np.ndarray,
    depth_metric: np.ndarray,
    detections: list[Detection],
    output_path: Optional[Path] = None,
    frame_name: str = "frame",
) -> Path:
    """Write a 3-panel PNG to ``outputs/``.

    Panels (top to bottom):
    1. Original RGB with detection boxes and ``"<class> <d.d>m"`` labels.
    2. 4-class segmentation overlay.
    3. Calibrated depth map (``plasma_r`` colormap, clipped to 0.5–80 m).

    Parameters
    ----------
    rgb_image, seg_4class, depth_metric, detections
        Same as :func:`render_frame`.
    output_path
        If given, write here instead of the default ``outputs/<frame_name>_viz.png``.
    frame_name
        Stem used to construct the default output filename.

    Returns
    -------
    :class:`pathlib.Path` of the written PNG file.
    """
    import matplotlib.figure
    import matplotlib.backends.backend_agg

    panels = render_frame(rgb_image, seg_4class, depth_metric, detections)

    if output_path is None:
        config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        output_path = config.OUTPUTS_DIR / f"{frame_name}_viz.png"

    n_det = len(detections)
    h, w = rgb_image.shape[:2]
    fig_w = max(10, w / 80)
    fig = matplotlib.figure.Figure(figsize=(fig_w, fig_w * 3 * h / w))
    matplotlib.backends.backend_agg.FigureCanvasAgg(fig)
    axes = fig.subplots(3, 1)

    axes[0].imshow(panels["annotated_rgb"])
    axes[0].set_title(f"{frame_name} — detections ({n_det} objects)")
    axes[0].axis("off")

    axes[1].imshow(panels["seg_overlay"])
    axes[1].set_title("4-class segmentation (bg / pedestrian / vehicle / traffic_sign)")
    axes[1].axis("off")

    im = axes[2].imshow(panels["depth_display"], cmap="plasma_r",
                        vmin=_DEPTH_MIN_M, vmax=_LIDAR_MAX_M)
    axes[2].set_title("Metric depth — warmer = closer  [0.5–80 m]")
    axes[2].axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.015, pad=0.02, label="metres")

    fig.tight_layout()
    fig.savefig(str(output_path), dpi=120, bbox_inches="tight")
    return output_path


def show_frame_inline(
    rgb_image: np.ndarray,
    seg_4class: np.ndarray,
    depth_metric: np.ndarray,
    detections: list[Detection],
    frame_name: str = "frame",
) -> None:
    """Render the 3-panel figure inline (for Jupyter).  Does not save a file."""
    import matplotlib.pyplot as plt

    panels = render_frame(rgb_image, seg_4class, depth_metric, detections)

    h, w = rgb_image.shape[:2]
    fig_w = max(12, w / 80)
    fig, axes = plt.subplots(3, 1, figsize=(fig_w, fig_w * 3 * h / w))

    axes[0].imshow(panels["annotated_rgb"])
    axes[0].set_title(f"{frame_name} — detections ({len(detections)} objects)")
    axes[0].axis("off")

    axes[1].imshow(panels["seg_overlay"])
    axes[1].set_title("4-class segmentation")
    axes[1].axis("off")

    im = axes[2].imshow(panels["depth_display"], cmap="plasma_r",
                        vmin=_DEPTH_MIN_M, vmax=_LIDAR_MAX_M)
    axes[2].set_title("Metric depth  [0.5–80 m]")
    axes[2].axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.015, pad=0.02, label="metres")

    plt.tight_layout()
    plt.show()


# ── Demo video ───────────────────────────────────────────────────────────────


def _depth_to_bgr(depth_display: np.ndarray) -> np.ndarray:
    """Map a clipped float32 depth map to a uint8 BGR image via plasma_r."""
    import matplotlib.cm as cm
    norm = (depth_display - _DEPTH_MIN_M) / (_LIDAR_MAX_M - _DEPTH_MIN_M)
    norm = np.clip(norm, 0.0, 1.0)
    # plasma_r: low values (far) → dark purple, high values (close) → yellow
    rgba = (cm.plasma_r(norm) * 255).astype(np.uint8)   # RGBA uint8
    return rgba[:, :, [2, 1, 0]]                          # RGB → BGR, drop alpha


def _composite_video_frame(
    annotated_rgb: np.ndarray,
    depth_display: np.ndarray,
) -> np.ndarray:
    """Build one video frame: annotated RGB (left) | depth map (right), side-by-side.

    Both panels are resized to the same height if they differ (they shouldn't for
    KITTI, but guards against off-by-one rounding). Output is BGR uint8 for cv2.
    """
    import cv2

    h, w = annotated_rgb.shape[:2]
    # Convert RGB → BGR for cv2
    left_bgr  = annotated_rgb[:, :, ::-1].copy()
    right_bgr = _depth_to_bgr(depth_display)

    if right_bgr.shape[0] != h:
        right_bgr = cv2.resize(right_bgr, (w, h), interpolation=cv2.INTER_LINEAR)

    return np.concatenate([left_bgr, right_bgr], axis=1)  # (H, 2W, 3) BGR


def generate_demo_video(
    rgb_images: list[np.ndarray],
    seg_4class_list: list[np.ndarray],
    depth_metric_list: list[np.ndarray],
    detections_list: list[list[Detection]],
    output_path: Optional[Path] = None,
    fps: float = 5.0,
) -> Path:
    """Write an MP4 demo video to ``outputs/demo.mp4``.

    Each video frame is a side-by-side composite:
    * **Left panel** — annotated RGB with class boxes and ``"<class> <d.d>m"`` labels.
    * **Right panel** — calibrated depth map colourised via the ``plasma_r`` LUT
      (warmer = closer, clipped to 0.5–80 m).

    Parameters
    ----------
    rgb_images
        Sequence of ``(H, W, 3) uint8`` RGB frames.
    seg_4class_list
        Parallel sequence of ``(H, W) uint8`` 4-class label maps.
    depth_metric_list
        Parallel sequence of ``(H, W) float32`` calibrated metric depth maps.
    detections_list
        Parallel sequence of :class:`~src.postprocess.Detection` lists.
    output_path
        Destination path. Defaults to ``outputs/demo.mp4``.
    fps
        Playback frame rate (default 5 fps — each frame is slow to process so a
        low rate keeps the video watchable without interpolated frames).

    Returns
    -------
    :class:`pathlib.Path` of the written video file.

    Raises
    ------
    RuntimeError
        If the cv2 ``VideoWriter`` fails to open (codec unavailable).
    """
    import cv2

    if output_path is None:
        config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        output_path = config.OUTPUTS_DIR / "demo.mp4"

    # Build frame list first so we can derive the codec-compatible size.
    video_frames: list[np.ndarray] = []
    for rgb, seg, depth, dets in zip(
        rgb_images, seg_4class_list, depth_metric_list, detections_list
    ):
        panels = render_frame(rgb, seg, depth, dets)
        frame_bgr = _composite_video_frame(panels["annotated_rgb"], panels["depth_display"])
        video_frames.append(frame_bgr)

    if not video_frames:
        raise ValueError("No frames to encode.")

    frame_h, frame_w = video_frames[0].shape[:2]

    # Try mp4v (widely supported); fall back to MJPG (AVI) if the codec is absent.
    fourcc_mp4  = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc_mp4, fps, (frame_w, frame_h))
    if not writer.isOpened():
        output_path = output_path.with_suffix(".avi")
        fourcc_avi = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(output_path), fourcc_avi, fps, (frame_w, frame_h))
    if not writer.isOpened():
        raise RuntimeError(
            "cv2.VideoWriter failed to open. Check that OpenCV was built with "
            "video-write support (opencv-contrib-python or system package)."
        )

    for frame in video_frames:
        writer.write(frame)
    writer.release()

    return output_path
