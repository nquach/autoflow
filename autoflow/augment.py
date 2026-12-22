"""Geometric and photometric augmentations for RAFT training."""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F

from autoflow.warp import resize_flow


def _rand_uniform(low: float, high: float) -> float:
    return random.uniform(low, high)


def maybe_flip(images: list[torch.Tensor], horizontal: bool, vertical: bool) -> list[torch.Tensor]:
    if horizontal and random.random() < 0.5:
        images = [torch.flip(img, dims=[-1]) for img in images]
    if vertical and random.random() < 0.5:
        images = [torch.flip(img, dims=[-2]) for img in images]
    return images


def maybe_flip_flow(
    image1: torch.Tensor,
    image2: torch.Tensor,
    flow: torch.Tensor,
    mask: torch.Tensor,
    horizontal: bool,
    vertical: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if horizontal and random.random() < 0.5:
        image1 = torch.flip(image1, dims=[-1])
        image2 = torch.flip(image2, dims=[-1])
        flow = torch.flip(flow, dims=[-1]).clone()
        flow[:, 0] *= -1
        mask = torch.flip(mask, dims=[-1])
    if vertical and random.random() < 0.5:
        image1 = torch.flip(image1, dims=[-2])
        image2 = torch.flip(image2, dims=[-2])
        flow = torch.flip(flow, dims=[-2]).clone()
        flow[:, 1] *= -1
        mask = torch.flip(mask, dims=[-2])
    return image1, image2, flow, mask


def random_scale_stretch(
    images: list[torch.Tensor],
    min_scale: float = 0.9,
    max_scale: float = 1.2,
    stretch_prob: float = 0.8,
) -> list[torch.Tensor]:
    scale = _rand_uniform(min_scale, max_scale)
    stretch_x = 1.0
    stretch_y = 1.0
    if random.random() < stretch_prob:
        stretch_x = _rand_uniform(0.95, 1.05)
        stretch_y = _rand_uniform(0.95, 1.05)
    _, _, height, width = images[0].shape
    new_h = max(8, int(round(height * scale * stretch_y)))
    new_w = max(8, int(round(width * scale * stretch_x)))
    return [
        F.interpolate(img, size=(new_h, new_w), mode="bilinear", align_corners=False)
        for img in images
    ]


def random_scale_stretch_flow(
    image1: torch.Tensor,
    image2: torch.Tensor,
    flow: torch.Tensor,
    mask: torch.Tensor,
    min_scale: float = 0.9,
    max_scale: float = 1.2,
    stretch_prob: float = 0.8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    scale = _rand_uniform(min_scale, max_scale)
    stretch_x = 1.0
    stretch_y = 1.0
    if random.random() < stretch_prob:
        stretch_x = _rand_uniform(0.95, 1.05)
        stretch_y = _rand_uniform(0.95, 1.05)
    _, _, height, width = image1.shape
    new_h = max(8, int(round(height * scale * stretch_y)))
    new_w = max(8, int(round(width * scale * stretch_x)))
    image1 = F.interpolate(image1, size=(new_h, new_w), mode="bilinear", align_corners=False)
    image2 = F.interpolate(image2, size=(new_h, new_w), mode="bilinear", align_corners=False)
    flow = resize_flow(flow, (new_h, new_w))
    mask = F.interpolate(mask, size=(new_h, new_w), mode="nearest")
    return image1, image2, flow, mask


def ensure_min_size(images: list[torch.Tensor], min_h: int, min_w: int) -> list[torch.Tensor]:
    _, _, height, width = images[0].shape
    if height >= min_h and width >= min_w:
        return images
    new_h = max(height, min_h)
    new_w = max(width, min_w)
    return [
        F.interpolate(img, size=(new_h, new_w), mode="bilinear", align_corners=False)
        for img in images
    ]


def random_crop_params(height: int, width: int, crop_h: int, crop_w: int) -> tuple[int, int]:
    if height < crop_h or width < crop_w:
        raise ValueError(f"Crop {(crop_h, crop_w)} exceeds image {(height, width)}")
    top = 0 if height == crop_h else random.randint(0, height - crop_h)
    left = 0 if width == crop_w else random.randint(0, width - crop_w)
    return top, left


def crop_images(images: list[torch.Tensor], top: int, left: int, crop_h: int, crop_w: int) -> list[torch.Tensor]:
    return [img[..., top : top + crop_h, left : left + crop_w] for img in images]


def photometric_augment(
    images: list[torch.Tensor],
    brightness: float = 0.3,
    contrast: float = 0.3,
    gamma: float = 0.3,
    hue: float = 0.0,
    saturation: float = 0.0,
) -> list[torch.Tensor]:
    """Apply the same photometric jitter to every image. Inputs are [0, 255]."""
    out = [img / 255.0 for img in images]
    if brightness > 0:
        delta = _rand_uniform(-brightness, brightness)
        out = [img + delta for img in out]
    if contrast > 0:
        factor = 1.0 + _rand_uniform(-contrast, contrast)
        mean = [img.mean(dim=(1, 2, 3), keepdim=True) for img in out]
        out = [(img - m) * factor + m for img, m in zip(out, mean)]
    if saturation > 0 or hue > 0:
        out = [_hue_saturation(img, hue, saturation) for img in out]
    if gamma > 0:
        g = 1.0 + _rand_uniform(-gamma, gamma)
        out = [img.clamp(1e-4, 1.0).pow(g) for img in out]
    return [(img.clamp(0.0, 1.0) * 255.0) for img in out]


def _hue_saturation(image: torch.Tensor, hue: float, saturation: float) -> torch.Tensor:
    r, g, b = image[:, 0:1], image[:, 1:2], image[:, 2:3]
    maxc, _ = image.max(dim=1, keepdim=True)
    minc, _ = image.min(dim=1, keepdim=True)
    delta = (maxc - minc).clamp_min(1e-6)
    sat = torch.where(maxc > 0, delta / maxc.clamp_min(1e-6), torch.zeros_like(maxc))
    if saturation > 0:
        sat = (sat * (1.0 + _rand_uniform(-saturation, saturation))).clamp(0.0, 1.0)
        image = minc + (image - minc) * (sat / (sat.new_tensor(1.0) - (1.0 - sat) + 1e-6)).clamp(0.0, 4.0)
        image = image.clamp(0.0, 1.0)
    if hue > 0:
        shift = _rand_uniform(-hue, hue)
        angle = shift * 3.14159265
        cos_a, sin_a = float(torch.cos(torch.tensor(angle))), float(torch.sin(torch.tensor(angle)))
        r2 = r * cos_a + g * sin_a
        g2 = g * cos_a - r * sin_a
        image = torch.cat((r2, g2, b), dim=1).clamp(0.0, 1.0)
    return image


def random_erase(
    images: list[torch.Tensor],
    prob: float = 0.5,
    max_erasures: int = 3,
) -> list[torch.Tensor]:
    if random.random() >= prob:
        return images
    out = [img.clone() for img in images]
    _, _, height, width = out[0].shape
    n = random.randint(1, max_erasures)
    for _ in range(n):
        eh = random.randint(max(1, height // 20), max(2, height // 5))
        ew = random.randint(max(1, width // 20), max(2, width // 5))
        top = random.randint(0, max(0, height - eh))
        left = random.randint(0, max(0, width - ew))
        fill = torch.rand(out[0].shape[0], out[0].shape[1], 1, 1, device=out[0].device) * 255.0
        for img in out:
            img[:, :, top : top + eh, left : left + ew] = fill
    return out


def crop_flow(flow: torch.Tensor, top: int, left: int, crop_h: int, crop_w: int) -> torch.Tensor:
    return flow[..., top : top + crop_h, left : left + crop_w]


def randaugment_pair(
    image1: torch.Tensor,
    image2: torch.Tensor,
    flow: torch.Tensor,
    mask: torch.Tensor,
    n_ops: int = 2,
    magnitude: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """RandAugment-style jitter used while pretraining on rendered pairs."""
    ops = ["rotate", "scale", "squeeze", "translate", "noise"]
    chosen = random.sample(ops, k=min(n_ops, len(ops)))
    for op in chosen:
        if op == "scale":
            image1, image2, flow, mask = random_scale_stretch_flow(
                image1, image2, flow, mask, min_scale=1.0 - 0.2 * magnitude, max_scale=1.0 + 0.3 * magnitude
            )
        elif op == "squeeze":
            image1, image2, flow, mask = random_scale_stretch_flow(
                image1,
                image2,
                flow,
                mask,
                min_scale=1.0,
                max_scale=1.0,
                stretch_prob=1.0,
            )
        elif op == "noise":
            sigma = 8.0 * magnitude
            image1 = (image1 + torch.randn_like(image1) * sigma).clamp(0, 255)
            image2 = (image2 + torch.randn_like(image2) * sigma).clamp(0, 255)
        elif op == "translate":
            _, _, height, width = image1.shape
            dx = int(round(_rand_uniform(-magnitude, magnitude) * 0.1 * width))
            dy = int(round(_rand_uniform(-magnitude, magnitude) * 0.1 * height))
            image1 = torch.roll(image1, shifts=(dy, dx), dims=(-2, -1))
            image2 = torch.roll(image2, shifts=(dy, dx), dims=(-2, -1))
            flow = torch.roll(flow, shifts=(dy, dx), dims=(-2, -1))
            mask = torch.roll(mask, shifts=(dy, dx), dims=(-2, -1))
        elif op == "rotate":
            angle = _rand_uniform(-15.0 * magnitude, 15.0 * magnitude)
            image1, image2, flow, mask = _rotate_pair(image1, image2, flow, mask, angle)
    return image1, image2, flow, mask


def _rotate_pair(
    image1: torch.Tensor,
    image2: torch.Tensor,
    flow: torch.Tensor,
    mask: torch.Tensor,
    angle_deg: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if abs(angle_deg) < 1e-3:
        return image1, image2, flow, mask
    theta = torch.tensor(angle_deg * 3.14159265 / 180.0, device=image1.device, dtype=image1.dtype)
    cos_a = torch.cos(theta)
    sin_a = torch.sin(theta)
    rot = torch.zeros(image1.shape[0], 2, 3, device=image1.device, dtype=image1.dtype)
    rot[:, 0, 0] = cos_a
    rot[:, 0, 1] = -sin_a
    rot[:, 1, 0] = sin_a
    rot[:, 1, 1] = cos_a
    grid = F.affine_grid(rot, image1.shape, align_corners=True)
    image1 = F.grid_sample(image1, grid, mode="bilinear", padding_mode="border", align_corners=True)
    image2 = F.grid_sample(image2, grid, mode="bilinear", padding_mode="border", align_corners=True)
    flow = F.grid_sample(flow, grid, mode="bilinear", padding_mode="border", align_corners=True)
    mask = F.grid_sample(mask, grid, mode="nearest", padding_mode="border", align_corners=True)
    flow_x = flow[:, 0:1] * cos_a + flow[:, 1:2] * sin_a
    flow_y = -flow[:, 0:1] * sin_a + flow[:, 1:2] * cos_a
    flow = torch.cat((flow_x, flow_y), dim=1)
    return image1, image2, flow, mask
