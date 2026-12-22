"""Flow warping helpers, including full-image warping."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def coords_grid(batch: int, height: int, width: int, device, dtype) -> torch.Tensor:
    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )
    grid = torch.stack((xs, ys), dim=0)
    return grid.unsqueeze(0).repeat(batch, 1, 1, 1)


def warp(image: torch.Tensor, flow: torch.Tensor, padding_mode: str = "border") -> torch.Tensor:
    """Warp `image` toward the flow's source frame with bilinear sampling.

    image: (B, C, H, W)
    flow:  (B, 2, H, W) with flow[:, 0] = dx, flow[:, 1] = dy
    """
    batch, _, height, width = image.shape
    grid = coords_grid(batch, height, width, image.device, image.dtype) + flow
    grid_x = 2.0 * grid[:, 0] / max(width - 1, 1) - 1.0
    grid_y = 2.0 * grid[:, 1] / max(height - 1, 1) - 1.0
    sample_grid = torch.stack((grid_x, grid_y), dim=-1)
    return F.grid_sample(
        image,
        sample_grid,
        mode="bilinear",
        padding_mode=padding_mode,
        align_corners=True,
    )


def warp_full_image(
    image_full: torch.Tensor,
    flow_crop: torch.Tensor,
    crop_y: torch.Tensor,
    crop_x: torch.Tensor,
    padding_mode: str = "border",
) -> torch.Tensor:
    """Warp an uncropped frame using flow predicted on a crop."""
    batch, _, crop_h, crop_w = flow_crop.shape
    _, _, full_h, full_w = image_full.shape
    device, dtype = image_full.device, image_full.dtype

    ys, xs = torch.meshgrid(
        torch.arange(crop_h, device=device, dtype=dtype),
        torch.arange(crop_w, device=device, dtype=dtype),
        indexing="ij",
    )
    xs = xs.unsqueeze(0).expand(batch, -1, -1)
    ys = ys.unsqueeze(0).expand(batch, -1, -1)

    crop_x = crop_x.to(device=device, dtype=dtype).view(batch, 1, 1)
    crop_y = crop_y.to(device=device, dtype=dtype).view(batch, 1, 1)
    sample_x = xs + crop_x + flow_crop[:, 0]
    sample_y = ys + crop_y + flow_crop[:, 1]

    grid_x = 2.0 * sample_x / max(full_w - 1, 1) - 1.0
    grid_y = 2.0 * sample_y / max(full_h - 1, 1) - 1.0
    sample_grid = torch.stack((grid_x, grid_y), dim=-1)
    return F.grid_sample(
        image_full,
        sample_grid,
        mode="bilinear",
        padding_mode=padding_mode,
        align_corners=True,
    )


def in_frame_mask(
    flow_crop: torch.Tensor,
    crop_y: torch.Tensor,
    crop_x: torch.Tensor,
    full_h: int,
    full_w: int,
) -> torch.Tensor:
    """1 where the warped sample lands inside the uncropped frame."""
    batch, _, crop_h, crop_w = flow_crop.shape
    device, dtype = flow_crop.device, flow_crop.dtype
    ys, xs = torch.meshgrid(
        torch.arange(crop_h, device=device, dtype=dtype),
        torch.arange(crop_w, device=device, dtype=dtype),
        indexing="ij",
    )
    xs = xs.unsqueeze(0).expand(batch, -1, -1)
    ys = ys.unsqueeze(0).expand(batch, -1, -1)
    crop_x = crop_x.to(device=device, dtype=dtype).view(batch, 1, 1)
    crop_y = crop_y.to(device=device, dtype=dtype).view(batch, 1, 1)
    sample_x = xs + crop_x + flow_crop[:, 0]
    sample_y = ys + crop_y + flow_crop[:, 1]
    inside = (
        (sample_x >= 0)
        & (sample_x <= full_w - 1)
        & (sample_y >= 0)
        & (sample_y <= full_h - 1)
    )
    return inside.to(dtype).unsqueeze(1)


def resize_flow(flow: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Bilinearly resize a flow field and scale vector magnitudes."""
    _, _, height, width = flow.shape
    new_h, new_w = size
    if (height, width) == (new_h, new_w):
        return flow
    resized = F.interpolate(flow, size=size, mode="bilinear", align_corners=True)
    resized[:, 0] *= new_w / max(width, 1)
    resized[:, 1] *= new_h / max(height, 1)
    return resized
