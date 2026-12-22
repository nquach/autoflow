#!/usr/bin/env python3
"""Run a fine-tuned Self-AutoFlow RAFT checkpoint on a DICOM cine and save flow maps."""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from autoflow.dicom_dataset import frames_to_tensor, load_cine, resize_movie
from autoflow.raft import ensure_raft_min_size, load_raft, pad_to_multiple, predict_flows, unpad
from autoflow.trainer import load_checkpoint, select_device
from autoflow.viz import flow_to_rgb, tensor_image_to_uint8
from autoflow.warp import resize_flow


def parse_args():
    parser = argparse.ArgumentParser(description="Infer optical flow on a DICOM cine.")
    parser.add_argument("--dicom_path", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./infer_outputs")
    parser.add_argument("--model", type=str, default="raft_small", choices=["raft_small", "raft_large"])
    parser.add_argument("--num_iters", type=int, default=12)
    parser.add_argument("--max_side", type=int, default=384)
    parser.add_argument("--max_pairs", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


@torch.no_grad()
def infer_pair(model, image1, image2, num_iters):
    orig_size = image1.shape[-2:]
    image1 = ensure_raft_min_size(image1)
    image2 = ensure_raft_min_size(image2)
    image1_pad, size = pad_to_multiple(image1)
    image2_pad, _ = pad_to_multiple(image2)
    flow = unpad(predict_flows(model, image1_pad, image2_pad, num_iters)[-1], size)
    if flow.shape[-2:] != orig_size:
        flow = resize_flow(flow, orig_size)
    return flow


def main():
    args = parse_args()
    device = select_device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    movie = load_cine(args.dicom_path, skip_3d=False)
    if movie is None:
        raise RuntimeError(f"Could not read a multi-frame cine from {args.dicom_path}")
    movie = resize_movie(movie, args.max_side)
    frames = frames_to_tensor(movie).to(device)

    ckpt = load_checkpoint(args.checkpoint, device)
    model_name = args.model
    if isinstance(ckpt.get("args"), dict) and ckpt["args"].get("model"):
        model_name = ckpt["args"]["model"]
    model = load_raft(model_name, pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    n_pairs = min(args.max_pairs, frames.shape[0] - 1)
    for t in range(n_pairs):
        image1 = frames[t : t + 1]
        image2 = frames[t + 1 : t + 2]
        flow = infer_pair(model, image1, image2, args.num_iters)[0].cpu().numpy()
        rgb = flow_to_rgb(flow)
        overlay = tensor_image_to_uint8(image1)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(overlay)
        axes[0].set_title(f"Frame {t}")
        axes[1].imshow(tensor_image_to_uint8(image2))
        axes[1].set_title(f"Frame {t+1}")
        axes[2].imshow(rgb)
        axes[2].set_title("Flow")
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        out_png = os.path.join(args.output_dir, f"flow_{t:04d}.png")
        fig.savefig(out_png, dpi=120)
        plt.close(fig)
        np.save(os.path.join(args.output_dir, f"flow_{t:04d}.npy"), flow)
        print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
