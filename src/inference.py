"""Runs both AI models on a single image and returns their raw outputs.

The main function, ``run_inference(rgb_image)``, accepts any standard RGB
photograph and runs depth estimation and semantic segmentation simultaneously,
returning a dictionary with the results. The function automatically selects
the fastest available hardware backend:

* **Intel GPU (Iris Xe) via OpenVINO** — used on the local machine. Both
  models run in parallel on the GPU, which is roughly twice as fast as
  running them sequentially.
* **CUDA GPU** — used on Colab / Kaggle cloud notebooks.
* **CPU fallback** — used when neither GPU option is available.

The caller does not need to know which backend is active — the returned
dictionary always has the same keys regardless of how the inference ran.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable, Optional

import numpy as np

from src import models


def _ar_seg_size(h: int, w: int, target_long: int = 1024, mul: int = 32) -> dict:
    """Return {"height": H, "width": W} that preserves AR, multiples of mul."""
    scale = target_long / max(h, w)
    return {
        "height": max(mul, round(h * scale / mul) * mul),
        "width":  max(mul, round(w * scale / mul) * mul),
    }


def run_inference(
    rgb_image: np.ndarray,
    runtime: Optional[str] = None,
    profile: Optional[str] = None,
) -> dict:
    """Run depth + segmentation on a single RGB frame.

    Parameters
    ----------
    rgb_image
        ``np.uint8`` array of shape ``(H, W, 3)`` in RGB order.
    runtime
        ``'cuda' | 'openvino' | 'cpu'`` or ``None`` (auto).
    profile
        ``'hybrid_local' | 'large_cloud'`` or ``None`` (auto).

    Returns
    -------
    dict with keys:
        ``depth_metric`` OR ``depth_relative``
            ``np.float32`` ``(H_d, W_d)``.
        ``seg_logits_cityscapes`` OR ``seg_logits``
            ``np.float32`` logits.
            Key is ``seg_logits_cityscapes`` when ``SEG_BACKBONE=cityscapes``
            (shape ``(19, H_s/4, W_s/4)``); ``seg_logits`` when ``SEG_BACKBONE=ade``
            (shape ``(150, H_s, W_s)``).
        ``depth_latency_ms``, ``seg_latency_ms``, ``runtime``, ``device``.
    """
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"rgb_image must be (H, W, 3), got {rgb_image.shape}")

    runtime = runtime or models.select_runtime()
    profile = profile or models.select_model_profile()
    depth_backbone = models.get_depth_backbone()
    seg_backbone = models.get_seg_backbone()

    # --- processors -----------------------------------------------------------
    if depth_backbone == "metric":
        depth_proc = models.load_depth_metric_processor()
    else:
        depth_proc = models.load_depth_processor(profile)

    if seg_backbone == "cityscapes":
        seg_proc = models.load_seg_cityscapes_processor()
    else:
        seg_proc = models.load_seg_processor()

    depth_inputs = depth_proc(images=rgb_image, return_tensors="pt")["pixel_values"]
    if seg_backbone == "cityscapes":
        h, w = rgb_image.shape[:2]
        seg_inputs = seg_proc(
            images=rgb_image, size=_ar_seg_size(h, w), return_tensors="pt"
        )["pixel_values"]
    else:
        seg_inputs = seg_proc(images=rgb_image, return_tensors="pt")["pixel_values"]

    # --- forward pass ---------------------------------------------------------
    if runtime == "openvino":
        precision = models.get_ov_precision()
        if precision == "int8":
            if depth_backbone != "metric" or seg_backbone != "cityscapes":
                raise RuntimeError(
                    "OV_PRECISION=int8 requires DEPTH_BACKBONE=metric and "
                    "SEG_BACKBONE=cityscapes. Run quantize_depth_ir / quantize_seg_ir first."
                )
            ov_depth = models.load_depth_metric_model_ov_int8()
            ov_seg   = models.load_seg_cityscapes_model_ov_int8()
        else:
            if depth_backbone == "metric":
                ov_depth = models.load_depth_metric_model_ov()
            else:
                ov_depth = models.load_depth_model_ov(profile)
            if seg_backbone == "cityscapes":
                ov_seg = models.load_seg_cityscapes_model_ov()
            else:
                ov_seg = models.load_seg_model_ov()

        depth_np = depth_inputs.numpy().astype(np.float32, copy=False)
        seg_np = seg_inputs.numpy().astype(np.float32, copy=False)

        def _timed(model, inputs):
            t0 = time.perf_counter()
            out = model(inputs)
            return out, (time.perf_counter() - t0) * 1000.0

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_depth = pool.submit(_timed, ov_depth, depth_np)
            f_seg   = pool.submit(_timed, ov_seg,   seg_np)
            depth_out, depth_lat = f_depth.result()
            seg_out,   seg_lat   = f_seg.result()

        device_name = ov_depth.device

    else:  # 'cuda' or 'cpu'
        import torch

        torch_device = (
            models.select_torch_device() if runtime == "cuda" else torch.device("cpu")
        )

        if depth_backbone == "metric":
            depth_model = models.load_depth_metric_model_torch()
        else:
            depth_model = models.load_depth_model_torch(profile)

        if seg_backbone == "cityscapes":
            seg_model = models.load_seg_cityscapes_model_torch()
        else:
            seg_model = models.load_seg_model_torch()

        if torch_device.type == "cuda":
            depth_model = depth_model.to(torch_device)
            seg_model = seg_model.to(torch_device)

        depth_inputs_t = depth_inputs.to(torch_device)
        seg_inputs_t = seg_inputs.to(torch_device)

        with torch.inference_mode():
            t0 = time.perf_counter()
            d = depth_model(pixel_values=depth_inputs_t).predicted_depth
            if torch_device.type == "cuda":
                torch.cuda.synchronize()
            depth_lat = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            s = seg_model(pixel_values=seg_inputs_t).logits
            if torch_device.type == "cuda":
                torch.cuda.synchronize()
            seg_lat = (time.perf_counter() - t0) * 1000.0

        depth_out = d.cpu().numpy()
        seg_out = s.cpu().numpy()
        device_name = str(torch_device)

    depth_key = "depth_metric" if depth_backbone == "metric" else "depth_relative"
    seg_key = "seg_logits_cityscapes" if seg_backbone == "cityscapes" else "seg_logits"
    return {
        depth_key: depth_out[0].astype(np.float32, copy=False),
        seg_key: seg_out[0].astype(np.float32, copy=False),
        "depth_latency_ms": float(depth_lat),
        "seg_latency_ms": float(seg_lat),
        "runtime": runtime,
        "device": device_name,
    }


def run_inference_batch(
    rgb_images: Iterable[np.ndarray],
    runtime: Optional[str] = None,
    profile: Optional[str] = None,
    progress: bool = True,
) -> list[dict]:
    """Run :func:`run_inference` over a sequence of frames."""
    rgb_list = list(rgb_images)
    iterable = rgb_list
    if progress:
        try:
            from tqdm.auto import tqdm
            iterable = tqdm(rgb_list, desc="inference", unit="frame")
        except ImportError:
            iterable = rgb_list

    return [run_inference(img, runtime=runtime, profile=profile) for img in iterable]
