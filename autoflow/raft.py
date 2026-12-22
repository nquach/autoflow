"""Torchvision RAFT loading and fine-tuning helpers."""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn
from torchvision.models.optical_flow import (
    Raft_Large_Weights,
    Raft_Small_Weights,
    raft_large,
    raft_small,
)


def images_to_raft_input(images: torch.Tensor) -> torch.Tensor:
    """Map RGB images in [0, 255] to the [-1, 1] range expected by torchvision RAFT."""
    return images / 127.5 - 1.0


def load_raft(model_name: str = "raft_small", pretrained: bool = True) -> nn.Module:
    name = model_name.lower()
    if name in {"raft_large", "large"}:
        weights = Raft_Large_Weights.DEFAULT if pretrained else None
        model = raft_large(weights=weights, progress=True)
    elif name in {"raft_small", "small"}:
        weights = Raft_Small_Weights.DEFAULT if pretrained else None
        model = raft_small(weights=weights, progress=True)
    else:
        raise ValueError(f"Unknown RAFT model '{model_name}'. Use raft_large or raft_small.")
    return model


def freeze_batch_norm(model: nn.Module) -> None:
    """Keep pretrained BatchNorm statistics fixed during fine-tuning."""
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
            for param in module.parameters():
                param.requires_grad = False


def set_train_mode(model: nn.Module) -> None:
    model.train()
    freeze_batch_norm(model)


def predict_flows(
    model: nn.Module,
    image1: torch.Tensor,
    image2: torch.Tensor,
    num_iters: int = 12,
) -> list[torch.Tensor]:
    """Run RAFT and return the iterative flow predictions at full resolution."""
    return model(images_to_raft_input(image1), images_to_raft_input(image2), num_flow_updates=num_iters)


RAFT_MIN_SIZE = 128


def ensure_raft_min_size(tensor: torch.Tensor, min_size: int = RAFT_MIN_SIZE) -> torch.Tensor:
    """Upsample so both spatial dims are at least `min_size` (RAFT correlation pyramid)."""
    height, width = tensor.shape[-2:]
    if height >= min_size and width >= min_size:
        return tensor
    scale = max(min_size / max(height, 1), min_size / max(width, 1))
    new_h = max(min_size, int(round(height * scale)))
    new_w = max(min_size, int(round(width * scale)))
    return torch.nn.functional.interpolate(
        tensor, size=(new_h, new_w), mode="bilinear", align_corners=False
    )


def pad_to_multiple(tensor: torch.Tensor, multiple: int = 8) -> tuple[torch.Tensor, tuple[int, int]]:
    height, width = tensor.shape[-2:]
    pad_h = (multiple - height % multiple) % multiple
    pad_w = (multiple - width % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return tensor, (height, width)
    padded = nn.functional.pad(tensor, (0, pad_w, 0, pad_h), mode="replicate")
    return padded, (height, width)


def unpad(tensor: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    height, width = size
    return tensor[..., :height, :width]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def trainable_parameters(model: nn.Module) -> Iterable[nn.Parameter]:
    return (p for p in model.parameters() if p.requires_grad)
