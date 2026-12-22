"""Self-supervised AutoFlow training stages for cine DICOM videos."""

from __future__ import annotations

import json
import os
from argparse import Namespace

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from autoflow.augment import (
    crop_flow,
    crop_images,
    ensure_min_size,
    maybe_flip,
    maybe_flip_flow,
    photometric_augment,
    random_crop_params,
    random_erase,
    random_scale_stretch,
    random_scale_stretch_flow,
    randaugment_pair,
)
from autoflow.dicom_dataset import DicomCineDataset, collate_samples
from autoflow.losses import search_metric, sequence_supervised_loss, sequence_unsupervised_loss
from autoflow.multiframe import MultiFrameLabelDataset, collate_labels, generate_multiframe_labels
from autoflow.raft import (
    RAFT_MIN_SIZE,
    ensure_raft_min_size,
    freeze_batch_norm,
    load_raft,
    pad_to_multiple,
    predict_flows,
    set_train_mode,
    unpad,
)
from autoflow.renderer import RenderHParams, RenderedPairDataset, collate_rendered
from autoflow.search import load_top3, run_search
from autoflow.warp import resize_flow


def make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (TypeError, AttributeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def selfsup_weight_at(step: int, total_steps: int, max_weight: float = 4.0) -> float:
    start = 0.4 * total_steps
    ramp = max(1.0, 0.1 * total_steps)
    if step < start:
        return 0.0
    if step < start + ramp:
        return max_weight * (step - start) / ramp
    return max_weight


def learning_rate_at(step: int, total_steps: int, base_lr: float) -> float:
    decay_start = 0.8 * total_steps
    if step < decay_start or total_steps <= decay_start:
        return base_lr
    progress = (step - decay_start) / max(1.0, total_steps - decay_start)
    return base_lr * (0.001 ** progress)


def save_checkpoint(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str, map_location) -> dict:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def crop_size_for_frames(height: int, width: int, crop_h: int, crop_w: int) -> tuple[int, int]:
    crop_h = min(crop_h, height)
    crop_w = min(crop_w, width)
    crop_h = max(8, crop_h - crop_h % 8)
    crop_w = max(8, crop_w - crop_w % 8)
    return crop_h, crop_w


def make_cine_dataset(args: Namespace, mode: str) -> DicomCineDataset:
    synthetic_size = (max(args.crop_h, 128), max(args.crop_w, 128))
    return DicomCineDataset(
        dicom_dir=args.dicom_dir,
        mode=mode,
        max_side=args.max_side,
        max_clips=args.max_clips,
        synthetic_clips=args.synthetic_clips,
        synthetic_size=synthetic_size,
    )


def appearance_bank_from_args(args: Namespace) -> list:
    dataset = make_cine_dataset(args, "pair")
    return dataset.appearance_bank(max_frames=args.appearance_frames)


def build_model(args: Namespace, device: torch.device, pretrained: bool | None = None):
    use_pretrained = (not args.no_pretrained) if pretrained is None else pretrained
    model = load_raft(args.model, pretrained=use_pretrained)
    model.to(device)
    freeze_batch_norm(model)
    return model


def maybe_resume(args: Namespace, model, optimizer, scaler, device, stage: str):
    start_step = 0
    resume_path = args.resume
    if resume_path and os.path.isdir(resume_path):
        candidate = os.path.join(resume_path, f"{stage}_latest.pt")
        resume_path = candidate if os.path.exists(candidate) else None
    if not resume_path:
        candidate = os.path.join(args.output_dir, f"{stage}_latest.pt")
        if args.auto_resume and os.path.exists(candidate):
            resume_path = candidate
    if resume_path and os.path.exists(resume_path):
        ckpt = load_checkpoint(resume_path, device)
        ckpt_stage = ckpt.get("stage")
        if ckpt_stage and ckpt_stage != stage:
            print(f"Skipping resume file {resume_path} because it belongs to {ckpt_stage}")
            return 0
        model.load_state_dict(ckpt["model"])
        if optimizer is not None and "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt.get("step", 0))
        print(f"Resumed {stage} from {resume_path} at step {start_step}")
    return start_step


def load_stage_checkpoint(args: Namespace, model, device, names: list[str]) -> str:
    for name in names:
        path = name if os.path.isabs(name) or os.path.exists(name) else os.path.join(args.output_dir, name)
        if os.path.exists(path):
            ckpt = load_checkpoint(path, device)
            model.load_state_dict(ckpt["model"])
            print(f"Loaded weights from {path}")
            return path
    raise FileNotFoundError(f"None of the checkpoints exist: {names}")


def prepare_supervised_batch(batch, args: Namespace, device: torch.device, augment: bool = True):
    image1 = batch["image1"].to(device)
    image2 = batch["image2"].to(device)
    flow = batch["flow"].to(device)
    mask = batch["mask"].to(device)
    if augment:
        image1, image2, flow, mask = maybe_flip_flow(
            image1, image2, flow, mask, args.flip_horizontal, args.flip_vertical
        )
        image1, image2, flow, mask = randaugment_pair(image1, image2, flow, mask)
        image1, image2, flow, mask = random_scale_stretch_flow(image1, image2, flow, mask)
    image1 = ensure_raft_min_size(image1)
    image2 = ensure_raft_min_size(image2)
    if flow.shape[-2:] != image1.shape[-2:]:
        flow = resize_flow(flow, image1.shape[-2:])
        mask = torch.nn.functional.interpolate(mask, size=image1.shape[-2:], mode="nearest")
    crop_h, crop_w = crop_size_for_frames(
        image1.shape[-2], image1.shape[-1], max(args.crop_h, RAFT_MIN_SIZE), max(args.crop_w, RAFT_MIN_SIZE)
    )
    if image1.shape[-2] < crop_h or image1.shape[-1] < crop_w:
        new_h = max(image1.shape[-2], crop_h)
        new_w = max(image1.shape[-1], crop_w)
        image1 = torch.nn.functional.interpolate(image1, size=(new_h, new_w), mode="bilinear", align_corners=False)
        image2 = torch.nn.functional.interpolate(image2, size=(new_h, new_w), mode="bilinear", align_corners=False)
        flow = resize_flow(flow, (new_h, new_w))
        mask = torch.nn.functional.interpolate(mask, size=(new_h, new_w), mode="nearest")
    top, left = random_crop_params(image1.shape[-2], image1.shape[-1], crop_h, crop_w)
    image1_c, image2_c = crop_images([image1, image2], top, left, crop_h, crop_w)
    flow_c = crop_flow(flow, top, left, crop_h, crop_w)
    mask_c = crop_flow(mask, top, left, crop_h, crop_w)
    if augment:
        image1_c, image2_c = photometric_augment(
            [image1_c, image2_c], hue=args.hue, saturation=args.saturation
        )
    return image1_c, image2_c, flow_c, mask_c


def train_supervised(
    args: Namespace,
    hparams_list: list[RenderHParams],
    steps: int,
    output_dir: str,
    stage: str,
    init_checkpoint: str | None = None,
    lr: float | None = None,
) -> str:
    device = select_device(args.device)
    bank = appearance_bank_from_args(args)
    height = max(args.crop_h, RAFT_MIN_SIZE)
    width = max(args.crop_w, RAFT_MIN_SIZE)
    dataset = RenderedPairDataset(
        hparams_list,
        bank,
        length=max(steps * max(args.batch_size, 1), 32),
        height=height,
        width=width,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_rendered,
    )
    model = build_model(args, device)
    if init_checkpoint and os.path.exists(init_checkpoint):
        ckpt = load_checkpoint(init_checkpoint, device)
        model.load_state_dict(ckpt["model"])
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr or args.lr, betas=(0.9, 0.999), eps=1e-8
    )
    use_amp = bool(args.amp and device.type == "cuda")
    scaler = make_grad_scaler(use_amp)
    start_step = 0
    if stage == "pretrain":
        start_step = maybe_resume(args, model, optimizer, scaler, device, stage)
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, f"{stage}_log.jsonl")
    data_iter = iter(loader)
    progress = tqdm(range(start_step, steps), desc=stage)
    set_train_mode(model)
    base_lr = lr or args.lr
    for step in progress:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)
        cur_lr = learning_rate_at(step, steps, base_lr)
        for group in optimizer.param_groups:
            group["lr"] = cur_lr
        image1, image2, target, mask = prepare_supervised_batch(batch, args, device, augment=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            flows = predict_flows(model, image1, image2, args.num_iters)
        flows = [flow.float() for flow in flows]
        loss = sequence_supervised_loss(flows, target.float(), mask.float(), gamma=args.gamma)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        freeze_batch_norm(model)
        progress.set_postfix(loss=float(loss.detach()), lr=cur_lr)
        if (step + 1) % args.log_every == 0 or step == start_step:
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": step + 1, "loss": float(loss.detach()), "lr": cur_lr}) + "\n")
        if stage == "pretrain" and ((step + 1) % args.ckpt_every == 0 or (step + 1) == steps):
            payload = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if use_amp else None,
                "step": step + 1,
                "stage": stage,
                "args": vars(args),
            }
            save_checkpoint(os.path.join(args.output_dir, f"{stage}_latest.pt"), payload)
    final_path = os.path.join(output_dir, f"{stage}_final.pt")
    save_checkpoint(
        final_path,
        {"model": model.state_dict(), "step": steps, "stage": stage, "args": vars(args)},
    )
    return final_path


def evaluate_candidate(args: Namespace, hp: RenderHParams, trial_dir: str, device: torch.device) -> dict:
    ckpt_path = train_supervised(
        args,
        [hp],
        steps=args.search_train_steps,
        output_dir=trial_dir,
        stage="search_trial",
        lr=args.search_lr,
    )
    model = build_model(args, device, pretrained=False)
    ckpt = load_checkpoint(ckpt_path, device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    dataset = make_cine_dataset(args, "pair")
    n_eval = min(len(dataset), args.search_eval_pairs)
    totals = {"metric": 0.0, "photo": 0.0, "smooth": 0.0, "distill": 0.0}
    with torch.no_grad():
        for i in range(n_eval):
            sample = dataset[i]
            frames = sample["frames"].to(device)
            image1 = ensure_raft_min_size(frames[0:1])
            image2 = ensure_raft_min_size(frames[1:2])
            image1_pad, size = pad_to_multiple(image1)
            image2_pad, _ = pad_to_multiple(image2)
            flow_fw = unpad(predict_flows(model, image1_pad, image2_pad, args.num_iters)[-1], size)
            flow_bw = unpad(predict_flows(model, image2_pad, image1_pad, args.num_iters)[-1], size)
            crop_h, crop_w = crop_size_for_frames(
                image1.shape[-2], image1.shape[-1], max(args.crop_h, RAFT_MIN_SIZE), max(args.crop_w, RAFT_MIN_SIZE)
            )
            if image1.shape[-2] < crop_h or image1.shape[-1] < crop_w:
                image1 = ensure_min_size([image1], crop_h, crop_w)[0]
                image2 = ensure_min_size([image2], crop_h, crop_w)[0]
                flow_fw = resize_flow(flow_fw, image1.shape[-2:])
                flow_bw = resize_flow(flow_bw, image1.shape[-2:])
            top, left = random_crop_params(image1.shape[-2], image1.shape[-1], crop_h, crop_w)
            image1_c, image2_c = crop_images([image1, image2], top, left, crop_h, crop_w)
            student = predict_flows(model, image1_c, image2_c, args.num_iters)[-1]
            teacher_crop = crop_flow(flow_fw, top, left, crop_h, crop_w)
            parts = search_metric(
                image1,
                image2,
                flow_fw,
                flow_bw,
                student_fw=student,
                teacher_crop_fw=teacher_crop,
                smooth_weight=args.smooth_weight,
                distill_weight=args.distill_weight,
            )
            for key in totals:
                totals[key] += parts[key]
    for key in totals:
        totals[key] /= max(n_eval, 1)
    totals["checkpoint"] = ckpt_path
    return totals


def prepare_pair_batch(frames: torch.Tensor, args: Namespace, device: torch.device):
    image1 = frames[:, 0].to(device)
    image2 = frames[:, 1].to(device)
    images = maybe_flip(
        [image1, image2],
        horizontal=args.flip_horizontal,
        vertical=args.flip_vertical,
    )
    images = random_scale_stretch(images)
    images = [ensure_raft_min_size(img) for img in images]
    crop_h, crop_w = crop_size_for_frames(
        images[0].shape[-2], images[0].shape[-1], max(args.crop_h, RAFT_MIN_SIZE), max(args.crop_w, RAFT_MIN_SIZE)
    )
    images = ensure_min_size(images, crop_h, crop_w)
    image1_full, image2_full = images
    image1_pad, full_size = pad_to_multiple(image1_full)
    image2_pad, _ = pad_to_multiple(image2_full)
    top, left = random_crop_params(image1_full.shape[-2], image1_full.shape[-1], crop_h, crop_w)
    image1_crop, image2_crop = crop_images([image1_full, image2_full], top, left, crop_h, crop_w)
    student1, student2 = photometric_augment(
        [image1_crop, image2_crop],
        hue=args.hue,
        saturation=args.saturation,
    )
    student1, student2 = random_erase([student1, student2], prob=args.erase_prob)
    batch = image1.shape[0]
    crop_y = torch.full((batch,), top, device=device, dtype=torch.float32)
    crop_x = torch.full((batch,), left, device=device, dtype=torch.float32)
    return {
        "image1_full": image1_full,
        "image2_full": image2_full,
        "image1_pad": image1_pad,
        "image2_pad": image2_pad,
        "full_size": full_size,
        "image1_crop": image1_crop,
        "image2_crop": image2_crop,
        "student1": student1,
        "student2": student2,
        "crop_y": crop_y,
        "crop_x": crop_x,
        "top": top,
        "left": left,
        "crop_h": crop_h,
        "crop_w": crop_w,
    }


@torch.no_grad()
def teacher_flows(model, image1_pad, image2_pad, full_size, num_iters):
    was_training = model.training
    model.eval()
    flow_fw = unpad(predict_flows(model, image1_pad, image2_pad, num_iters)[-1], full_size)
    flow_bw = unpad(predict_flows(model, image2_pad, image1_pad, num_iters)[-1], full_size)
    if was_training:
        set_train_mode(model)
    return flow_fw, flow_bw


def train_ssl(args: Namespace) -> str:
    device = select_device(args.device)
    print(f"SSL device: {device}")
    dataset = make_cine_dataset(args, "pair")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_samples,
    )
    model = build_model(args, device)
    pretrain_ckpt = os.path.join(args.output_dir, "pretrain_final.pt")
    if os.path.exists(pretrain_ckpt):
        model.load_state_dict(load_checkpoint(pretrain_ckpt, device)["model"])
        print(f"Initialized SSL from {pretrain_ckpt}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.ssl_lr, betas=(0.9, 0.999), eps=1e-8)
    use_amp = bool(args.amp and device.type == "cuda")
    scaler = make_grad_scaler(use_amp)
    start_step = maybe_resume(args, model, optimizer, scaler, device, "ssl")
    total_steps = args.ssl_steps
    log_path = os.path.join(args.output_dir, "ssl_log.jsonl")
    data_iter = iter(loader)
    progress = tqdm(range(start_step, total_steps), desc="SSL")
    set_train_mode(model)
    for step in progress:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)
        lr = learning_rate_at(step, total_steps, args.ssl_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        distill_w = selfsup_weight_at(step, total_steps, args.distill_weight)
        prepared = prepare_pair_batch(batch["frames"], args, device)
        teacher_fw, teacher_bw = teacher_flows(
            model, prepared["image1_pad"], prepared["image2_pad"], prepared["full_size"], args.num_iters
        )
        teacher_fw_crop = crop_flow(
            teacher_fw, prepared["top"], prepared["left"], prepared["crop_h"], prepared["crop_w"]
        )
        teacher_bw_crop = crop_flow(
            teacher_bw, prepared["top"], prepared["left"], prepared["crop_h"], prepared["crop_w"]
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            flows_fw = predict_flows(model, prepared["student1"], prepared["student2"], args.num_iters)
            flows_bw = predict_flows(model, prepared["student2"], prepared["student1"], args.num_iters)
        flows_fw = [flow.float() for flow in flows_fw]
        flows_bw = [flow.float() for flow in flows_bw]
        parts = sequence_unsupervised_loss(
            flows_fw,
            flows_bw,
            prepared["image1_crop"].float(),
            prepared["image2_crop"].float(),
            prepared["image1_full"].float(),
            prepared["image2_full"].float(),
            prepared["crop_y"],
            prepared["crop_x"],
            teacher_fw_crop.float(),
            teacher_bw_crop.float(),
            distill_w,
            gamma=args.gamma,
            smooth_weight=args.smooth_weight,
            photo_weight=args.photo_weight,
            full_image_warp=not args.no_full_image_warp,
        )
        loss = parts["loss"]
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        freeze_batch_norm(model)
        progress.set_postfix(loss=float(loss.detach()), photo=float(parts["photo"]), distill=float(parts["selfsup"]), lr=lr)
        if (step + 1) % args.log_every == 0 or step == start_step:
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "step": step + 1,
                            "loss": float(loss.detach()),
                            "photo": float(parts["photo"]),
                            "smooth": float(parts["smooth"]),
                            "distill": float(parts["selfsup"]),
                            "distill_weight": distill_w,
                            "lr": lr,
                        }
                    )
                    + "\n"
                )
        if (step + 1) % args.ckpt_every == 0 or (step + 1) == total_steps:
            payload = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if use_amp else None,
                "step": step + 1,
                "stage": "ssl",
                "args": vars(args),
            }
            save_checkpoint(os.path.join(args.output_dir, "ssl_latest.pt"), payload)
    final_path = os.path.join(args.output_dir, "ssl_final.pt")
    save_checkpoint(final_path, {"model": model.state_dict(), "step": total_steps, "stage": "ssl", "args": vars(args)})
    return final_path


def run_labeling(args: Namespace, checkpoint: str | None = None) -> str:
    device = select_device(args.device)
    model = build_model(args, device, pretrained=False)
    names = []
    if checkpoint:
        names.append(checkpoint)
    names.extend(
        [
            os.path.join(args.output_dir, "ssl_final.pt"),
            os.path.join(args.output_dir, "ssl_latest.pt"),
            os.path.join(args.output_dir, "pretrain_final.pt"),
        ]
    )
    load_stage_checkpoint(args, model, device, names)
    dataset = make_cine_dataset(args, "triplet")
    label_dir = os.path.join(args.output_dir, "labels")
    return generate_multiframe_labels(
        model,
        dataset,
        label_dir,
        device,
        num_iters=args.num_iters,
        tiny_steps=args.tiny_steps,
        max_triplets=args.max_triplets,
    )


def train_multiframe(args: Namespace) -> str:
    device = select_device(args.device)
    print(f"Multi-frame device: {device}")
    cine_dataset = make_cine_dataset(args, "triplet")
    label_dir = os.path.join(args.output_dir, "labels")
    dataset = MultiFrameLabelDataset(cine_dataset, label_dir)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_labels,
    )
    model = build_model(args, device, pretrained=False)
    load_stage_checkpoint(
        args,
        model,
        device,
        [
            os.path.join(args.output_dir, "ssl_final.pt"),
            os.path.join(args.output_dir, "ssl_latest.pt"),
        ],
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.ssl_lr, betas=(0.9, 0.999), eps=1e-8)
    use_amp = bool(args.amp and device.type == "cuda")
    scaler = make_grad_scaler(use_amp)
    start_step = maybe_resume(args, model, optimizer, scaler, device, "multiframe")
    total_steps = args.multiframe_steps
    log_path = os.path.join(args.output_dir, "multiframe_log.jsonl")
    data_iter = iter(loader)
    progress = tqdm(range(start_step, total_steps), desc="Multi-frame")
    set_train_mode(model)
    for step in progress:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)
        lr = learning_rate_at(step, total_steps, args.ssl_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        image1 = batch["image1"].to(device)
        image2 = batch["image2"].to(device)
        target = batch["flow"].to(device)
        mask = batch["mask"].to(device)
        image1, image2, target, mask = maybe_flip_flow(
            image1, image2, target, mask, args.flip_horizontal, args.flip_vertical
        )
        image1 = ensure_raft_min_size(image1)
        image2 = ensure_raft_min_size(image2)
        if target.shape[-2:] != image1.shape[-2:]:
            target = resize_flow(target, image1.shape[-2:])
            mask = torch.nn.functional.interpolate(mask, size=image1.shape[-2:], mode="nearest")
        crop_h, crop_w = crop_size_for_frames(
            image1.shape[-2], image1.shape[-1], max(args.crop_h, RAFT_MIN_SIZE), max(args.crop_w, RAFT_MIN_SIZE)
        )
        if image1.shape[-2] < crop_h or image1.shape[-1] < crop_w:
            new_h = max(image1.shape[-2], crop_h)
            new_w = max(image1.shape[-1], crop_w)
            image1 = torch.nn.functional.interpolate(image1, size=(new_h, new_w), mode="bilinear", align_corners=False)
            image2 = torch.nn.functional.interpolate(image2, size=(new_h, new_w), mode="bilinear", align_corners=False)
            target = resize_flow(target, (new_h, new_w))
            mask = torch.nn.functional.interpolate(mask, size=(new_h, new_w), mode="nearest")
        top, left = random_crop_params(image1.shape[-2], image1.shape[-1], crop_h, crop_w)
        image1_c, image2_c = crop_images([image1, image2], top, left, crop_h, crop_w)
        target_c = crop_flow(target, top, left, crop_h, crop_w)
        mask_c = crop_flow(mask, top, left, crop_h, crop_w)
        student1, student2 = photometric_augment([image1_c, image2_c], hue=args.hue, saturation=args.saturation)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            flows = predict_flows(model, student1, student2, args.num_iters)
        flows = [flow.float() for flow in flows]
        loss = sequence_supervised_loss(
            flows, target_c.float(), mask_c.float(), gamma=args.gamma, charbonnier_loss=True
        )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        freeze_batch_norm(model)
        progress.set_postfix(loss=float(loss.detach()), lr=lr)
        if (step + 1) % args.log_every == 0 or step == start_step:
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": step + 1, "loss": float(loss.detach()), "lr": lr}) + "\n")
        if (step + 1) % args.ckpt_every == 0 or (step + 1) == total_steps:
            payload = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if use_amp else None,
                "step": step + 1,
                "stage": "multiframe",
                "args": vars(args),
            }
            save_checkpoint(os.path.join(args.output_dir, "multiframe_latest.pt"), payload)
    final_path = os.path.join(args.output_dir, "autoflow_raft_final.pt")
    save_checkpoint(
        final_path,
        {"model": model.state_dict(), "step": total_steps, "stage": "multiframe", "args": vars(args)},
    )
    return final_path


def train_pretrain(args: Namespace) -> str:
    top = load_top3(args.output_dir)
    return train_supervised(
        args,
        top,
        steps=args.pretrain_steps,
        output_dir=args.output_dir,
        stage="pretrain",
        lr=args.lr,
    )


def run_training(args: Namespace) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "train_args.json"), "w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2)

    stage = args.stage
    if stage in {"search", "all"}:
        run_search(args)
    if stage in {"pretrain", "all"}:
        train_pretrain(args)
    if stage in {"ssl", "all"}:
        train_ssl(args)
    if stage in {"labels", "all"}:
        run_labeling(args)
    if stage in {"multiframe", "all"}:
        train_multiframe(args)
    print(f"Stage '{stage}' complete.")
