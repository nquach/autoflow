#!/usr/bin/env python3
"""Shape checks and a short synthetic Self-AutoFlow training smoke test."""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from autoflow.dicom_dataset import DicomCineDataset, load_cine, make_synthetic_cine, write_synthetic_dicom
from autoflow.losses import census_transform, search_metric, sequence_unsupervised_loss, wang_occlusion_mask
from autoflow.renderer import RenderHParams, render_pair
from autoflow.warp import warp, warp_full_image


def test_warp_and_losses():
    image1 = torch.rand(1, 3, 64, 80) * 255
    image2 = torch.rand(1, 3, 64, 80) * 255
    flow = torch.zeros(1, 2, 64, 80)
    warped = warp(image2, flow)
    assert warped.shape == image2.shape
    full = torch.rand(1, 3, 80, 96) * 255
    crop_flow = torch.zeros(1, 2, 64, 80)
    warped_full = warp_full_image(full, crop_flow, torch.tensor([8.0]), torch.tensor([8.0]))
    assert warped_full.shape == (1, 3, 64, 80)
    census = census_transform(image1 / 255.0)
    assert census.shape[1] == 48
    mask = wang_occlusion_mask(flow)
    assert mask.shape == (1, 1, 64, 80)
    parts = sequence_unsupervised_loss(
        [flow, flow],
        [flow, flow],
        image1,
        image2,
        image1,
        image2,
        torch.tensor([0.0]),
        torch.tensor([0.0]),
        flow,
        flow,
        selfsup_weight=4.0,
        full_image_warp=False,
        smooth_weight=0.6,
    )
    assert torch.isfinite(parts["loss"])
    metric = search_metric(image1, image2, flow, flow, student_fw=flow, teacher_crop_fw=flow)
    assert np.isfinite(metric["metric"])


def test_renderer():
    bank = [make_synthetic_cine(n_frames=1, height=128, width=160, seed=i)[0] for i in range(3)]
    image1, image2, flow = render_pair(RenderHParams(), bank, 128, 160, np.random.default_rng(0))
    assert image1.shape == (128, 160, 3)
    assert image2.shape == (128, 160, 3)
    assert flow.shape == (2, 128, 160)
    assert np.isfinite(flow).all()


def test_dicom_roundtrip():
    movie = make_synthetic_cine(n_frames=5, height=64, width=80, seed=1)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "cine.dcm")
        write_synthetic_dicom(path, movie)
        loaded = load_cine(path)
        assert loaded is not None
        assert loaded.shape[0] == 5
        dataset = DicomCineDataset(tmp, mode="triplet", max_side=80)
        sample = dataset[0]
        assert sample["frames"].shape[0] == 3
        bank = dataset.appearance_bank()
        assert len(bank) >= 1


def test_short_train():
    from autoflow.trainer import run_training
    from train_autoflow import parse_args

    with tempfile.TemporaryDirectory() as tmp:
        args = parse_args(
            [
                "--synthetic_clips",
                "2",
                "--output_dir",
                tmp,
                "--stage",
                "all",
                "--max_steps",
                "2",
                "--search_iters",
                "1",
                "--search_candidates",
                "2",
                "--search_eval_pairs",
                "2",
                "--tiny_steps",
                "3",
                "--max_triplets",
                "2",
                "--num_iters",
                "2",
                "--crop_h",
                "128",
                "--crop_w",
                "128",
                "--max_side",
                "160",
                "--model",
                "raft_small",
                "--ckpt_every",
                "1",
                "--device",
                "cpu",
                "--no_amp",
            ]
        )
        run_training(args)
        assert os.path.exists(os.path.join(tmp, "search", "top3.json"))
        assert os.path.exists(os.path.join(tmp, "pretrain_final.pt"))
        assert os.path.exists(os.path.join(tmp, "ssl_final.pt"))
        assert os.path.exists(os.path.join(tmp, "labels", "index.json"))
        assert os.path.exists(os.path.join(tmp, "autoflow_raft_final.pt"))


if __name__ == "__main__":
    test_warp_and_losses()
    test_renderer()
    test_dicom_roundtrip()
    test_short_train()
    print("smoke tests passed")
