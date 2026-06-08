"""Interactive web demo for the Vision Transformer traffic-scene analysis system.

Starts a local web server with a simple browser interface where anyone can
upload a traffic-scene photograph and receive:
- A metric depth heatmap showing estimated distance to every pixel.
- A colour-coded segmentation map (pedestrians, vehicles, traffic signs).
- The original photo annotated with bounding boxes and distance labels.
- A table listing every detected object with its class and estimated distance.
- Timing information showing how long each step took.

Usage:
    python3 demo.py
    Open http://127.0.0.1:7860 in a browser.

Best results are achieved with images similar to KITTI (forward-facing
dashcam view, outdoor road scene, daytime).
"""
import os
import time

# cv2 must be imported before openvino — importing them in the wrong order
# causes a libtiff symbol conflict that crashes at runtime on Linux.
import cv2  # noqa: F401 — side-effect import ordering fix
import numpy as np
import matplotlib
import gradio as gr

# Depth colourmap range, matching the notebook (cells phase-1 / phase-8).
DEPTH_MIN_M = 0.5    # closer than 0.5 m would be a calibration artefact
DEPTH_MAX_M = 80.0   # KITTI LiDAR sensor range ceiling

import src.postprocess as pp
from src.inference import run_inference

# Use the best-performing model configuration — the same one used in the final
# evaluation that passed both accuracy gates.
os.environ.setdefault("DEPTH_BACKBONE", "metric")
os.environ.setdefault("SEG_BACKBONE", "cityscapes")
os.environ.setdefault("OV_DEVICE", "GPU")


def _depth_to_rgb(depth: np.ndarray, is_metric: bool) -> np.ndarray:
    """Colourise a float32 depth map, matching the notebook's convention.

    Metric backbone: clip to [0.5, 80] m and apply ``plasma_r`` (near = bright,
    far = dark). Relative backbone: min-max normalise and apply ``inferno``.
    """
    if is_metric:
        clipped = np.clip(depth, DEPTH_MIN_M, DEPTH_MAX_M)
        normalised = (clipped - DEPTH_MIN_M) / (DEPTH_MAX_M - DEPTH_MIN_M)
        cmap = matplotlib.colormaps["plasma_r"]
    else:
        d_min, d_max = float(depth.min()), float(depth.max())
        normalised = (depth - d_min) / (d_max - d_min + 1e-8)
        cmap = matplotlib.colormaps["inferno"]
    return (cmap(normalised)[:, :, :3] * 255).astype(np.uint8)


def _detections_to_markdown(detections: list[pp.Detection], depth_map: np.ndarray) -> str:
    if not detections:
        return "_No objects detected._"
    lines = ["| # | Class | BBox (x,y,w,h) | Area (px) | Depth (m) |",
             "|---|-------|---------------|-----------|-----------|"]
    for i, det in enumerate(detections, 1):
        depth_m = pp.compute_per_object_depth(depth_map, det)
        depth_str = f"{depth_m:.1f}" if not np.isnan(depth_m) else "—"
        x, y, w, h = det.bbox
        lines.append(f"| {i} | {det.class_name} | ({x}, {y}, {w}, {h}) | {det.area} | {depth_str} |")
    return "\n".join(lines)


def _draw_detections_with_depth(
    rgb_image: np.ndarray,
    detections: list[pp.Detection],
    depth_map: np.ndarray,
    line_thickness: int = 2,
    font_scale: float = 0.5,
) -> np.ndarray:
    """Draw bboxes with class name + metric depth label on a copy of rgb_image."""
    out = rgb_image.copy()
    for det in detections:
        x, y, w, h = det.bbox
        color = pp.PROJECT_CLASS_PALETTE.get(det.class_id, (255, 255, 255))
        cv2.rectangle(out, (x, y), (x + w, y + h), color, line_thickness)

        depth_m = pp.compute_per_object_depth(depth_map, det)
        depth_str = f"{depth_m:.1f}m" if not np.isnan(depth_m) else ""
        label = f"{det.class_name} {depth_str}".strip()

        text_y = y - 6 if y - 6 > 10 else y + 14
        cv2.putText(out, label, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, color, 1, lineType=cv2.LINE_AA)
    return out


def predict(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str]:
    """Run the full analysis pipeline on one uploaded image.

    Steps: preprocess → depth inference ‖ segmentation inference (parallel)
    → extract outputs at original resolution → find objects → annotate.
    Returns the three output images, a Markdown detections table, and a
    timing summary string for display in the web interface.
    """
    rgb = image.astype(np.uint8)
    h, w = rgb.shape[:2]

    t0 = time.perf_counter()
    result = run_inference(rgb, runtime="openvino")
    inference_s = time.perf_counter() - t0

    outputs = pp.extract_outputs(result, target_hw=(h, w))

    depth_key = "depth_metric" if "depth_metric" in outputs else "depth_relative"
    depth_map = outputs[depth_key]

    seg_rgb   = pp.colorize_class_mask(outputs["seg_4class"])
    depth_rgb = _depth_to_rgb(depth_map, is_metric=(depth_key == "depth_metric"))

    detections  = pp.derive_detections(outputs["seg_4class"])
    annotated   = _draw_detections_with_depth(rgb, detections, depth_map)
    boxes_table = _detections_to_markdown(detections, depth_map)

    total_s = time.perf_counter() - t0
    timing_md = (
        f"**Inference:** {inference_s:.1f}s "
        f"(depth {result['depth_latency_ms'] / 1000:.1f}s ‖ "
        f"seg {result['seg_latency_ms'] / 1000:.1f}s)  •  "
        f"**Total (with post-processing):** {total_s:.1f}s  •  "
        f"**Device:** {result['device']}"
    )

    return depth_rgb, seg_rgb, annotated, boxes_table, timing_md


with gr.Blocks(title="ViT Dense Prediction Demo") as demo:
    gr.Markdown("## Vision Transformer — Depth + Segmentation Demo")
    gr.Markdown(
        "Upload a traffic-scene image (KITTI-style works best). "
        "The pipeline runs metric depth estimation (DA-V2) and semantic "
        "segmentation (SegFormer-B5 Cityscapes) in parallel via OpenVINO."
    )

    with gr.Row():
        input_image = gr.Image(label="Input image", type="numpy")
        run_btn     = gr.Button("Run inference", variant="primary")

    with gr.Row():
        out_depth  = gr.Image(label="Depth (plasma_r — near=bright, far=dark, matches notebook)")
        out_seg    = gr.Image(label="Segmentation (4-class)")
        out_annot  = gr.Image(label="Detections (bounding boxes)")

    out_timing = gr.Markdown()
    out_table  = gr.Markdown(label="Detected objects")

    run_btn.click(
        fn=predict,
        inputs=[input_image],
        outputs=[out_depth, out_seg, out_annot, out_table, out_timing],
    )


def _warmup() -> None:
    """Pre-compile the OpenVINO models before the first user request.

    Without this, the very first button click would take 20-30 extra seconds
    while the GPU compiles the AI models. Running a dummy frame at startup
    moves that cost to server launch instead, so the user's first click is fast.
    On subsequent launches the compiled binary is reloaded from the on-disk
    cache (``models/ov_cache/``).
    """
    print("Warming up models (compiling + first inference)…", flush=True)
    t0 = time.perf_counter()
    dummy = np.zeros((352, 1216, 3), dtype=np.uint8)  # KITTI-ish frame size
    run_inference(dummy, runtime="openvino")
    print(f"Warmup done in {time.perf_counter() - t0:.1f}s — first click will be fast.",
          flush=True)


if __name__ == "__main__":
    _warmup()
    demo.launch()
