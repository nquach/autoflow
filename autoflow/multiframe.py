"""Multi-frame Self-AutoFlow: per-triplet tiny inversion nets and fused pseudo-labels."""

from __future__ import annotations

import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from autoflow.losses import wang_occlusion_mask
from autoflow.raft import ensure_raft_min_size, pad_to_multiple, predict_flows, unpad
from autoflow.warp import resize_flow


class TinyInversionNet(nn.Module):
    """Three 3x3 convs with 16, 16, 2 channels. Input is backward flow + coords."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 2, kernel_size=3, padding=1),
        )

    def forward(self, flow_bw: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((flow_bw, coords), dim=1))


def normalized_coords(batch: int, height: int, width: int, device, dtype) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack((grid_x, grid_y), dim=0).unsqueeze(0)
    return coords.repeat(batch, 1, 1, 1)


def train_tiny_inversion(
    flow_bw: torch.Tensor,
    flow_fw: torch.Tensor,
    mask: torch.Tensor,
    steps: int = 400,
    lr: float = 0.01,
) -> torch.Tensor:
    """Fit a tiny net on one triplet and return the predicted forward flow."""
    device = flow_fw.device
    model = TinyInversionNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    coords = normalized_coords(flow_fw.shape[0], flow_fw.shape[-2], flow_fw.shape[-1], device, flow_fw.dtype)
    mask = mask.clamp(0.0, 1.0)
    decay_every = max(1, steps // 20)
    for step in range(steps):
        pred = model(flow_bw, coords)
        error = torch.sqrt(((pred - flow_fw) ** 2).sum(dim=1, keepdim=True) + 1e-12)
        loss = (error * mask).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % decay_every == 0:
            for group in optimizer.param_groups:
                group["lr"] *= 0.5
    with torch.no_grad():
        return model(flow_bw, coords)


def fuse_flows(
    flow_fw: torch.Tensor,
    flow_bw: torch.Tensor,
    predicted_fw: torch.Tensor,
    mask_fw: torch.Tensor,
    mask_bw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    fused = flow_fw * mask_fw + predicted_fw * (1.0 - mask_fw) * mask_bw
    fused_mask = (mask_fw + mask_bw).clamp(0.0, 1.0)
    return fused, fused_mask


@torch.no_grad()
def estimate_pair_flows(model, image1, image2, num_iters: int):
    orig_size = image1.shape[-2:]
    image1 = ensure_raft_min_size(image1)
    image2 = ensure_raft_min_size(image2)
    image1_pad, size = pad_to_multiple(image1)
    image2_pad, _ = pad_to_multiple(image2)
    flow_fw = unpad(predict_flows(model, image1_pad, image2_pad, num_iters)[-1], size)
    flow_bw = unpad(predict_flows(model, image2_pad, image1_pad, num_iters)[-1], size)
    if flow_fw.shape[-2:] != orig_size:
        flow_fw = resize_flow(flow_fw, orig_size)
        flow_bw = resize_flow(flow_bw, orig_size)
    return flow_fw, flow_bw


def label_path(label_dir: str, stem: str, t: int) -> str:
    return os.path.join(label_dir, f"{stem}_t{t:04d}.npz")


def generate_multiframe_labels(
    model,
    dataset,
    label_dir: str,
    device: torch.device,
    num_iters: int = 12,
    tiny_steps: int = 400,
    max_triplets: int | None = None,
) -> str:
    """Run RAFT on triplets, fuse with a per-triplet tiny net, cache labels."""
    os.makedirs(label_dir, exist_ok=True)
    model.eval()
    n = len(dataset) if max_triplets is None else min(len(dataset), max_triplets)
    index = []
    for i in tqdm(range(n), desc="Multi-frame labels"):
        sample = dataset[i]
        stem, t = sample["stem"], int(sample["t"])
        out_path = label_path(label_dir, stem, t)
        index.append({"stem": stem, "t": t, "path": sample["path"], "label": out_path})
        if os.path.exists(out_path):
            continue
        frames = sample["frames"].to(device)
        prev_f, cur_f, next_f = frames[0:1], frames[1:2], frames[2:3]
        flow_fw, flow_bw_from_next = estimate_pair_flows(model, cur_f, next_f, num_iters)
        flow_bw, _ = estimate_pair_flows(model, cur_f, prev_f, num_iters)
        mask_fw = wang_occlusion_mask(flow_bw_from_next)
        mask_bw = wang_occlusion_mask(flow_fw)
        valid = (mask_fw * mask_bw).clamp(0.0, 1.0)
        predicted = train_tiny_inversion(flow_bw, flow_fw, valid, steps=tiny_steps)
        fused, fused_mask = fuse_flows(flow_fw, flow_bw, predicted, mask_fw, mask_bw)
        np.savez_compressed(
            out_path,
            flow=fused.squeeze(0).cpu().numpy().astype(np.float32),
            mask=fused_mask.squeeze(0).cpu().numpy().astype(np.float32),
            stem=stem,
            t=t,
            path=sample["path"],
        )
    index_path = os.path.join(label_dir, "index.json")
    with open(index_path, "w", encoding="utf-8") as handle:
        json.dump(index, handle, indent=2)
    return index_path


class MultiFrameLabelDataset(torch.utils.data.Dataset):
    def __init__(self, cine_dataset, label_dir: str):
        self.cine_dataset = cine_dataset
        index_path = os.path.join(label_dir, "index.json")
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Missing label index {index_path}")
        with open(index_path, encoding="utf-8") as handle:
            raw = json.load(handle)
        self.items = [item for item in raw if os.path.exists(item["label"])]
        if not self.items:
            raise RuntimeError(f"No fused labels found in {label_dir}")
        self._lookup = {}
        for i, (clip_idx, t) in enumerate(cine_dataset.samples):
            clip = cine_dataset.clips[clip_idx]
            self._lookup[(clip.stem, t)] = i

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        item = self.items[index]
        key = (item["stem"], int(item["t"]))
        if key not in self._lookup:
            raise KeyError(f"Label {key} has no matching cine triplet")
        sample = self.cine_dataset[self._lookup[key]]
        packed = np.load(item["label"])
        flow = torch.from_numpy(packed["flow"]).float()
        mask = torch.from_numpy(packed["mask"]).float()
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        frames = sample["frames"]
        image1 = frames[1]
        image2 = frames[2]
        if flow.shape[-2:] != image1.shape[-2:]:
            flow_b = resize_flow(flow.unsqueeze(0), image1.shape[-2:])[0]
            mask = F.interpolate(mask.unsqueeze(0), size=image1.shape[-2:], mode="nearest")[0]
            flow = flow_b
        return {
            "image1": image1,
            "image2": image2,
            "flow": flow,
            "mask": mask,
            "stem": item["stem"],
            "t": int(item["t"]),
        }


def collate_labels(batch):
    return {
        "image1": torch.stack([b["image1"] for b in batch], dim=0),
        "image2": torch.stack([b["image2"] for b in batch], dim=0),
        "flow": torch.stack([b["flow"] for b in batch], dim=0),
        "mask": torch.stack([b["mask"] for b in batch], dim=0),
        "stem": [b["stem"] for b in batch],
        "t": torch.tensor([b["t"] for b in batch], dtype=torch.long),
    }
