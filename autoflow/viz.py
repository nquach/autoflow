"""Optical-flow visualization helpers."""

from __future__ import annotations

import numpy as np
import torch


def flow_to_rgb(flow: np.ndarray) -> np.ndarray:
    """Convert (2, H, W) or (H, W, 2) flow to an RGB uint8 image."""
    if flow.ndim == 3 and flow.shape[0] == 2:
        u, v = flow[0], flow[1]
    else:
        u, v = flow[..., 0], flow[..., 1]
    mag = np.sqrt(u * u + v * v)
    ang = np.arctan2(v, u)
    hsv = np.zeros(u.shape + (3,), dtype=np.float32)
    hsv[..., 0] = (ang + np.pi) / (2 * np.pi)
    hsv[..., 1] = 1.0
    scale = np.percentile(mag, 99) if np.any(mag) else 1.0
    hsv[..., 2] = np.clip(mag / max(scale, 1e-6), 0.0, 1.0)
    return (hsv_to_rgb(hsv) * 255.0).astype(np.uint8)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    i = np.floor(h * 6.0).astype(np.int32)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i = i % 6
    rgb = np.zeros(hsv.shape, dtype=np.float32)
    choices = [
        (v, t, p),
        (q, v, p),
        (p, v, t),
        (p, q, v),
        (t, p, v),
        (v, p, q),
    ]
    for idx, (r, g, b) in enumerate(choices):
        mask = i == idx
        rgb[..., 0][mask] = r[mask]
        rgb[..., 1][mask] = g[mask]
        rgb[..., 2][mask] = b[mask]
    return rgb


def tensor_image_to_uint8(image: torch.Tensor) -> np.ndarray:
    array = image.detach().cpu()
    if array.ndim == 4:
        array = array[0]
    array = array.permute(1, 2, 0).numpy()
    return np.clip(array, 0, 255).astype(np.uint8)
