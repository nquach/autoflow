#!/usr/bin/env python3
"""Fine-tune RAFT on unlabeled cine DICOMs with Self-supervised AutoFlow."""

from __future__ import annotations

import argparse
import os
import sys

from autoflow.trainer import run_training


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Self-supervised AutoFlow: search, pretrain, and fine-tune RAFT on cine DICOMs."
    )
    parser.add_argument("--dicom_dir", type=str, default="", help="Folder of multi-frame cine DICOMs.")
    parser.add_argument("--output_dir", type=str, default="./outputs", help="Checkpoints, logs, search trials, and labels.")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["search", "pretrain", "ssl", "labels", "multiframe", "all"],
        help="search = render HP search, pretrain = supervised S-AF, ssl = cine self-supervision, "
        "labels = multi-frame fusion, multiframe = pseudo-label retrain, all = full pipeline.",
    )
    parser.add_argument("--model", type=str, default="raft_small", choices=["raft_small", "raft_large"])
    parser.add_argument("--no_pretrained", action="store_true", help="Start from random RAFT weights.")
    parser.add_argument("--crop_h", type=int, default=256)
    parser.add_argument("--crop_w", type=int, default=320)
    parser.add_argument("--max_side", type=int, default=384, help="Resize frames so the long side is at most this.")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_iters", type=int, default=12, help="RAFT recurrent iterations.")
    parser.add_argument("--search_iters", type=int, default=2)
    parser.add_argument("--search_candidates", type=int, default=4)
    parser.add_argument("--search_train_steps", type=int, default=150)
    parser.add_argument("--search_eval_pairs", type=int, default=8)
    parser.add_argument("--search_lr", type=float, default=1e-4)
    parser.add_argument("--pretrain_steps", type=int, default=1500)
    parser.add_argument("--ssl_steps", type=int, default=2000)
    parser.add_argument("--multiframe_steps", type=int, default=1000)
    parser.add_argument("--tiny_steps", type=int, default=400, help="Tiny inversion-net steps per triplet.")
    parser.add_argument("--max_triplets", type=int, default=None)
    parser.add_argument("--max_clips", type=int, default=None)
    parser.add_argument("--appearance_frames", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4, help="Supervised pretrain learning rate.")
    parser.add_argument("--ssl_lr", type=float, default=2e-4, help="SSL and multi-frame learning rate.")
    parser.add_argument("--gamma", type=float, default=0.8)
    parser.add_argument("--photo_weight", type=float, default=1.0)
    parser.add_argument("--smooth_weight", type=float, default=0.6)
    parser.add_argument("--distill_weight", type=float, default=4.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no_amp", action="store_false", dest="amp")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--ckpt_every", type=int, default=200)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=str, default="", help="Checkpoint file or output directory.")
    parser.add_argument("--auto_resume", action="store_true", help="Resume from output_dir/*_latest.pt if present.")
    parser.add_argument("--flip_horizontal", action="store_true", default=True)
    parser.add_argument("--no_flip_horizontal", action="store_false", dest="flip_horizontal")
    parser.add_argument("--flip_vertical", action="store_true", default=False)
    parser.add_argument("--hue", type=float, default=0.0, help="Hue jitter. Keep 0 for grayscale cines.")
    parser.add_argument("--saturation", type=float, default=0.0)
    parser.add_argument("--erase_prob", type=float, default=0.5)
    parser.add_argument("--no_full_image_warp", action="store_true")
    parser.add_argument(
        "--synthetic_clips",
        type=int,
        default=0,
        help="If > 0, train on generated moving-blob cines instead of DICOMs.",
    )
    parser.add_argument("--max_steps", type=int, default=None, help="Override stage step counts for smoke tests.")
    args = parser.parse_args(argv)

    if args.max_steps is not None:
        args.search_train_steps = args.max_steps
        args.pretrain_steps = args.max_steps
        args.ssl_steps = args.max_steps
        args.multiframe_steps = args.max_steps
    if args.synthetic_clips <= 0 and not args.dicom_dir:
        parser.error("Provide --dicom_dir or --synthetic_clips.")
    if args.dicom_dir and not os.path.isdir(args.dicom_dir) and args.synthetic_clips <= 0:
        parser.error(f"--dicom_dir does not exist: {args.dicom_dir}")
    if args.crop_h % 8 or args.crop_w % 8:
        parser.error("--crop_h and --crop_w must be divisible by 8.")
    if args.crop_h < 128 or args.crop_w < 128:
        parser.error("--crop_h and --crop_w must be at least 128 for RAFT.")
    if args.search_candidates < 1 or args.search_iters < 1:
        parser.error("--search_candidates and --search_iters must be at least 1.")
    return args


def main(argv=None):
    args = parse_args(argv)
    run_training(args)


if __name__ == "__main__":
    sys.exit(main())
