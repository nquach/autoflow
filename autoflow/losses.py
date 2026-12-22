"""Self-supervised AutoFlow / SMURF losses and supervised RAFT sequence loss."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from autoflow.warp import in_frame_mask, warp, warp_full_image


def charbonnier(x: torch.Tensor, eps: float = 0.001, alpha: float = 0.5) -> torch.Tensor:
    return (x * x + eps * eps).pow(alpha)


def rgb_to_gray(image: torch.Tensor) -> torch.Tensor:
    weights = image.new_tensor([0.2989, 0.5870, 0.1140]).view(1, 3, 1, 1)
    if image.shape[1] == 1:
        return image
    return (image * weights).sum(dim=1, keepdim=True)


def census_transform(image: torch.Tensor, patch_size: int = 7) -> torch.Tensor:
    """Soft census transform on a grayscale image. Returns (B, P*P-1, H, W)."""
    gray = rgb_to_gray(image)
    radius = patch_size // 2
    padded = F.pad(gray, (radius, radius, radius, radius), mode="replicate")
    patches = F.unfold(padded, kernel_size=patch_size)
    batch, _, height, width = gray.shape
    patches = patches.view(batch, patch_size * patch_size, height, width)
    center = gray
    diff = patches - center
    keep = [i for i in range(patch_size * patch_size) if i != (patch_size * patch_size) // 2]
    diff = diff[:, keep]
    return diff / torch.sqrt(0.81 + diff * diff)


def census_distance(image1: torch.Tensor, image2: torch.Tensor, patch_size: int = 7) -> torch.Tensor:
    census1 = census_transform(image1, patch_size)
    census2 = census_transform(image2, patch_size)
    dist = (census1 - census2).abs().mean(dim=1, keepdim=True)
    return charbonnier(dist, eps=0.01, alpha=0.4)


def range_map(flow: torch.Tensor) -> torch.Tensor:
    """Wang range map: bilinear splat of source pixels into the target frame."""
    batch, _, height, width = flow.shape
    device, dtype = flow.device, flow.dtype
    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )
    dest_x = xs.unsqueeze(0) + flow[:, 0]
    dest_y = ys.unsqueeze(0) + flow[:, 1]

    x0 = torch.floor(dest_x)
    y0 = torch.floor(dest_y)
    x1 = x0 + 1
    y1 = y0 + 1
    wx1 = dest_x - x0
    wy1 = dest_y - y0
    wx0 = 1.0 - wx1
    wy0 = 1.0 - wy1

    maps = []
    for i in range(batch):
        acc = torch.zeros(height * width, device=device, dtype=dtype)
        corners = (
            (y0[i], x0[i], wy0[i] * wx0[i]),
            (y0[i], x1[i], wy0[i] * wx1[i]),
            (y1[i], x0[i], wy1[i] * wx0[i]),
            (y1[i], x1[i], wy1[i] * wx1[i]),
        )
        for y, x, weight in corners:
            valid = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
            if not valid.any():
                continue
            idx = (y.clamp(0, height - 1) * width + x.clamp(0, width - 1)).long()
            acc.scatter_add_(0, idx[valid].reshape(-1), weight[valid].reshape(-1))
        maps.append(acc.view(1, height, width))
    return torch.stack(maps, dim=0)


def range_map_full(
    flow_crop: torch.Tensor,
    crop_y: torch.Tensor,
    crop_x: torch.Tensor,
    full_h: int,
    full_w: int,
) -> torch.Tensor:
    batch, _, crop_h, crop_w = flow_crop.shape
    device, dtype = flow_crop.device, flow_crop.dtype
    ys, xs = torch.meshgrid(
        torch.arange(crop_h, device=device, dtype=dtype),
        torch.arange(crop_w, device=device, dtype=dtype),
        indexing="ij",
    )
    crop_x = crop_x.to(device=device, dtype=dtype).view(batch, 1, 1)
    crop_y = crop_y.to(device=device, dtype=dtype).view(batch, 1, 1)
    dest_x = xs.unsqueeze(0) + crop_x + flow_crop[:, 0]
    dest_y = ys.unsqueeze(0) + crop_y + flow_crop[:, 1]

    x0 = torch.floor(dest_x)
    y0 = torch.floor(dest_y)
    x1 = x0 + 1
    y1 = y0 + 1
    wx1 = dest_x - x0
    wy1 = dest_y - y0
    wx0 = 1.0 - wx1
    wy0 = 1.0 - wy1

    maps = []
    for i in range(batch):
        acc = torch.zeros(full_h * full_w, device=device, dtype=dtype)
        corners = (
            (y0[i], x0[i], wy0[i] * wx0[i]),
            (y0[i], x1[i], wy0[i] * wx1[i]),
            (y1[i], x0[i], wy1[i] * wx0[i]),
            (y1[i], x1[i], wy1[i] * wx1[i]),
        )
        for y, x, weight in corners:
            valid = (x >= 0) & (x <= full_w - 1) & (y >= 0) & (y <= full_h - 1)
            if not valid.any():
                continue
            idx = (y.clamp(0, full_h - 1) * full_w + x.clamp(0, full_w - 1)).long()
            acc.scatter_add_(0, idx[valid].reshape(-1), weight[valid].reshape(-1))
        maps.append(acc.view(1, full_h, full_w))
    return torch.stack(maps, dim=0)


def wang_occlusion_mask(flow_backward: torch.Tensor) -> torch.Tensor:
    coverage = range_map(flow_backward.detach())
    return coverage.clamp(0.0, 1.0)


def wang_occlusion_mask_full(
    flow_backward_crop: torch.Tensor,
    crop_y: torch.Tensor,
    crop_x: torch.Tensor,
    full_h: int,
    full_w: int,
) -> torch.Tensor:
    coverage_full = range_map_full(
        flow_backward_crop.detach(), crop_y, crop_x, full_h, full_w
    )
    crops = []
    for i in range(flow_backward_crop.shape[0]):
        y = int(crop_y[i].item())
        x = int(crop_x[i].item())
        h, w = flow_backward_crop.shape[-2:]
        crops.append(coverage_full[i : i + 1, :, y : y + h, x : x + w])
    coverage = torch.cat(crops, dim=0)
    return coverage.clamp(0.0, 1.0)


def _image_gradients(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dx = image[:, :, :, 1:] - image[:, :, :, :-1]
    dy = image[:, :, 1:, :] - image[:, :, :-1, :]
    return dx, dy


def edge_aware_smoothness(
    flow: torch.Tensor,
    image: torch.Tensor,
    order: int = 1,
    edge_lambda: float = 150.0,
) -> torch.Tensor:
    image01 = image / 255.0 if image.max() > 1.5 else image
    img_dx, img_dy = _image_gradients(image01)
    weight_x = torch.exp(-edge_lambda / 3.0 * img_dx.abs().mean(dim=1, keepdim=True))
    weight_y = torch.exp(-edge_lambda / 3.0 * img_dy.abs().mean(dim=1, keepdim=True))

    flow_dx, flow_dy = _image_gradients(flow)
    if order == 2:
        flow_dx, _ = _image_gradients(flow_dx)
        _, flow_dy = _image_gradients(flow_dy)
        weight_x = weight_x[:, :, :, 1:]
        weight_y = weight_y[:, :, 1:, :]

    smooth_x = charbonnier(flow_dx, eps=0.001, alpha=0.5).mean(dim=1, keepdim=True)
    smooth_y = charbonnier(flow_dy, eps=0.001, alpha=0.5).mean(dim=1, keepdim=True)
    weight_x = weight_x[..., : smooth_x.shape[-2], : smooth_x.shape[-1]]
    weight_y = weight_y[..., : smooth_y.shape[-2], : smooth_y.shape[-1]]
    return (weight_x * smooth_x).mean() + (weight_y * smooth_y).mean()


def photometric_loss(
    image1: torch.Tensor,
    image2_or_warped: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    distance = census_distance(image1 / 255.0, image2_or_warped / 255.0)
    weighted = distance * mask
    denom = mask.sum().clamp_min(1.0)
    return weighted.sum() / denom


def self_supervision_loss(student_flow: torch.Tensor, teacher_flow: torch.Tensor) -> torch.Tensor:
    diff = student_flow - teacher_flow.detach()
    return charbonnier(diff, eps=0.001, alpha=0.5).mean()


def sequence_weights(n_iters: int, gamma: float = 0.8) -> list[float]:
    return [gamma ** (n_iters - 1 - i) for i in range(n_iters)]


def unsupervised_iteration_loss(
    image1_crop: torch.Tensor,
    image2_crop: torch.Tensor,
    image1_full: torch.Tensor,
    image2_full: torch.Tensor,
    flow_fw: torch.Tensor,
    flow_bw: torch.Tensor,
    crop_y: torch.Tensor,
    crop_x: torch.Tensor,
    teacher_fw: torch.Tensor | None,
    teacher_bw: torch.Tensor | None,
    selfsup_weight: float,
    smooth_weight: float = 0.6,
    photo_weight: float = 1.0,
    full_image_warp: bool = True,
    smooth_order: int = 1,
) -> dict[str, torch.Tensor]:
    """Photometric + smoothness + optional self-supervision for one RAFT iteration."""
    full_h, full_w = image1_full.shape[-2:]

    if full_image_warp:
        warped2 = warp_full_image(image2_full, flow_fw, crop_y, crop_x)
        warped1 = warp_full_image(image1_full, flow_bw, crop_y, crop_x)
        occ_fw = wang_occlusion_mask_full(flow_bw, crop_y, crop_x, full_h, full_w)
        occ_bw = wang_occlusion_mask_full(flow_fw, crop_y, crop_x, full_h, full_w)
        inside_fw = in_frame_mask(flow_fw, crop_y, crop_x, full_h, full_w)
        inside_bw = in_frame_mask(flow_bw, crop_y, crop_x, full_h, full_w)
    else:
        warped2 = warp(image2_crop, flow_fw)
        warped1 = warp(image1_crop, flow_bw)
        occ_fw = wang_occlusion_mask(flow_bw)
        occ_bw = wang_occlusion_mask(flow_fw)
        zeros_y = torch.zeros_like(crop_y)
        zeros_x = torch.zeros_like(crop_x)
        inside_fw = in_frame_mask(flow_fw, zeros_y, zeros_x, image1_crop.shape[-2], image1_crop.shape[-1])
        inside_bw = in_frame_mask(flow_bw, zeros_y, zeros_x, image1_crop.shape[-2], image1_crop.shape[-1])

    mask_fw = (occ_fw * inside_fw).detach()
    mask_bw = (occ_bw * inside_bw).detach()

    photo = 0.5 * (
        photometric_loss(image1_crop, warped2, mask_fw)
        + photometric_loss(image2_crop, warped1, mask_bw)
    )
    smooth = 0.5 * (
        edge_aware_smoothness(flow_fw, image1_crop, order=smooth_order)
        + edge_aware_smoothness(flow_bw, image2_crop, order=smooth_order)
    )
    total = photo_weight * photo + smooth_weight * smooth
    selfsup = flow_fw.new_zeros(())
    if teacher_fw is not None and teacher_bw is not None and selfsup_weight > 0:
        selfsup = 0.5 * (
            self_supervision_loss(flow_fw, teacher_fw)
            + self_supervision_loss(flow_bw, teacher_bw)
        )
        total = total + selfsup_weight * selfsup
    return {
        "loss": total,
        "photo": photo.detach(),
        "smooth": smooth.detach(),
        "selfsup": selfsup.detach() if torch.is_tensor(selfsup) else selfsup,
    }


def sequence_unsupervised_loss(
    flows_fw: list[torch.Tensor],
    flows_bw: list[torch.Tensor],
    image1_crop: torch.Tensor,
    image2_crop: torch.Tensor,
    image1_full: torch.Tensor,
    image2_full: torch.Tensor,
    crop_y: torch.Tensor,
    crop_x: torch.Tensor,
    teacher_fw: torch.Tensor | None,
    teacher_bw: torch.Tensor | None,
    selfsup_weight: float,
    gamma: float = 0.8,
    **kwargs,
) -> dict[str, torch.Tensor]:
    weights = sequence_weights(len(flows_fw), gamma)
    total = flows_fw[0].new_zeros(())
    photo = flows_fw[0].new_zeros(())
    smooth = flows_fw[0].new_zeros(())
    selfsup = flows_fw[0].new_zeros(())
    weight_sum = 0.0
    for weight, flow_fw, flow_bw in zip(weights, flows_fw, flows_bw):
        parts = unsupervised_iteration_loss(
            image1_crop,
            image2_crop,
            image1_full,
            image2_full,
            flow_fw,
            flow_bw,
            crop_y,
            crop_x,
            teacher_fw,
            teacher_bw,
            selfsup_weight,
            **kwargs,
        )
        total = total + weight * parts["loss"]
        photo = photo + weight * parts["photo"]
        smooth = smooth + weight * parts["smooth"]
        selfsup = selfsup + weight * parts["selfsup"]
        weight_sum += weight
    scale = 1.0 / max(weight_sum, 1e-6)
    return {
        "loss": total * scale,
        "photo": photo * scale,
        "smooth": smooth * scale,
        "selfsup": selfsup * scale,
    }


def sequence_supervised_loss(
    flows: list[torch.Tensor],
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    gamma: float = 0.8,
    charbonnier_loss: bool = False,
) -> torch.Tensor:
    """RAFT sequence loss. Supervised AutoFlow pretrain uses L1; multi-frame uses Charbonnier."""
    weights = sequence_weights(len(flows), gamma)
    total = flows[0].new_zeros(())
    weight_sum = 0.0
    if mask is None:
        mask = torch.ones(
            target.shape[0], 1, target.shape[-2], target.shape[-1], device=target.device, dtype=target.dtype
        )
    mask = mask.clamp(0.0, 1.0)
    denom = mask.sum().clamp_min(1.0)
    for weight, flow in zip(weights, flows):
        if charbonnier_loss:
            per_pixel = charbonnier(flow - target, eps=0.001, alpha=0.5).mean(dim=1, keepdim=True)
        else:
            per_pixel = (flow - target).abs().mean(dim=1, keepdim=True)
        total = total + weight * (per_pixel * mask).sum() / denom
        weight_sum += weight
    return total / max(weight_sum, 1e-6)


@torch.no_grad()
def search_metric(
    image1: torch.Tensor,
    image2: torch.Tensor,
    flow_fw: torch.Tensor,
    flow_bw: torch.Tensor,
    student_fw: torch.Tensor | None = None,
    teacher_crop_fw: torch.Tensor | None = None,
    smooth_weight: float = 0.6,
    distill_weight: float = 4.0,
) -> dict[str, float]:
    """Self-AutoFlow search metric on the final RAFT flow (paper Eq. 2)."""
    warped2 = warp(image2, flow_fw)
    warped1 = warp(image1, flow_bw)
    occ_fw = wang_occlusion_mask(flow_bw)
    occ_bw = wang_occlusion_mask(flow_fw)
    photo = 0.5 * (
        photometric_loss(image1, warped2, occ_fw) + photometric_loss(image2, warped1, occ_bw)
    )
    smooth = 0.5 * (
        edge_aware_smoothness(flow_fw, image1) + edge_aware_smoothness(flow_bw, image2)
    )
    distill = flow_fw.new_zeros(())
    if student_fw is not None and teacher_crop_fw is not None:
        distill = self_supervision_loss(student_fw, teacher_crop_fw)
    total = photo + smooth_weight * smooth + distill_weight * distill
    return {
        "metric": float(total),
        "photo": float(photo),
        "smooth": float(smooth),
        "distill": float(distill),
    }
