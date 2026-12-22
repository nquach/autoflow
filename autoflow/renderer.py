"""Layered AutoFlow-style renderer for optical-flow pretraining pairs."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, fields

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from autoflow.warp import warp


SEARCH_KEYS = (
    "n_foreground",
    "fg_scale_max",
    "fg_rot_max",
    "fg_trans_max",
    "fg_grid_strength",
    "fg_grid_size",
    "bg_scale_max",
    "bg_rot_max",
    "bg_trans_max",
    "bg_grid_strength",
    "bg_grid_size",
    "mask_blur_prob",
    "mask_blur_strength",
    "motion_blur_prob",
    "motion_blur_strength",
    "fog_prob",
    "fog_density",
    "fog_brightness",
    "obj_diag_min",
    "obj_diag_max",
    "obj_center_min",
    "obj_center_max",
    "poly_irregularity",
    "poly_spikiness",
)

INT_KEYS = {"n_foreground", "fg_grid_size", "bg_grid_size"}


@dataclass
class RenderHParams:
    n_foreground: int = 3
    fg_scale_min: float = 0.85
    fg_scale_max: float = 1.20
    fg_rot_max: float = 25.0
    fg_trans_max: float = 18.0
    fg_grid_strength: float = 8.0
    fg_grid_size: int = 3
    bg_scale_min: float = 0.96
    bg_scale_max: float = 1.05
    bg_rot_max: float = 6.0
    bg_trans_max: float = 6.0
    bg_grid_strength: float = 2.5
    bg_grid_size: int = 2
    mask_blur_prob: float = 0.6
    mask_blur_strength: float = 2.0
    motion_blur_prob: float = 0.4
    motion_blur_strength: float = 0.35
    fog_prob: float = 0.25
    fog_density: float = 0.22
    fog_brightness: float = 0.75
    obj_diag_min: float = 0.18
    obj_diag_max: float = 0.55
    obj_center_min: float = 0.20
    obj_center_max: float = 0.80
    poly_irregularity: float = 0.40
    poly_spikiness: float = 0.30

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "RenderHParams":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: payload[k] for k in payload if k in valid})


SEARCH_BOUNDS = {
    "n_foreground": (1, 4),
    "fg_scale_max": (1.05, 1.45),
    "fg_rot_max": (5.0, 40.0),
    "fg_trans_max": (4.0, 36.0),
    "fg_grid_strength": (1.0, 18.0),
    "fg_grid_size": (2, 5),
    "bg_scale_max": (1.01, 1.12),
    "bg_rot_max": (1.0, 12.0),
    "bg_trans_max": (1.0, 12.0),
    "bg_grid_strength": (0.4, 6.0),
    "bg_grid_size": (2, 3),
    "mask_blur_prob": (0.1, 0.9),
    "mask_blur_strength": (0.5, 5.0),
    "motion_blur_prob": (0.0, 0.8),
    "motion_blur_strength": (0.05, 0.8),
    "fog_prob": (0.0, 0.6),
    "fog_density": (0.05, 0.45),
    "fog_brightness": (0.4, 0.95),
    "obj_diag_min": (0.10, 0.30),
    "obj_diag_max": (0.35, 0.75),
    "obj_center_min": (0.10, 0.35),
    "obj_center_max": (0.65, 0.90),
    "poly_irregularity": (0.10, 0.70),
    "poly_spikiness": (0.05, 0.60),
}


def clip_hparams(hp: RenderHParams) -> RenderHParams:
    data = hp.to_dict()
    for key, (lo, hi) in SEARCH_BOUNDS.items():
        value = float(data[key])
        value = min(hi, max(lo, value))
        data[key] = int(round(value)) if key in INT_KEYS else value
    if data["obj_diag_min"] >= data["obj_diag_max"]:
        data["obj_diag_max"] = min(SEARCH_BOUNDS["obj_diag_max"][1], data["obj_diag_min"] + 0.1)
    if data["obj_center_min"] >= data["obj_center_max"]:
        data["obj_center_max"] = min(SEARCH_BOUNDS["obj_center_max"][1], data["obj_center_min"] + 0.2)
    data["fg_scale_min"] = max(0.7, 2.0 - data["fg_scale_max"])
    data["bg_scale_min"] = max(0.9, 2.0 - data["bg_scale_max"])
    return RenderHParams.from_dict(data)


def hparams_to_vector(hp: RenderHParams) -> np.ndarray:
    data = hp.to_dict()
    values = []
    for key in SEARCH_KEYS:
        lo, hi = SEARCH_BOUNDS[key]
        values.append((float(data[key]) - lo) / max(hi - lo, 1e-6))
    return np.asarray(values, dtype=np.float64)


def vector_to_hparams(vector: np.ndarray, base: RenderHParams | None = None) -> RenderHParams:
    hp = RenderHParams() if base is None else RenderHParams.from_dict(base.to_dict())
    data = hp.to_dict()
    for i, key in enumerate(SEARCH_KEYS):
        lo, hi = SEARCH_BOUNDS[key]
        unit = float(np.clip(vector[i], 0.0, 1.0))
        data[key] = lo + unit * (hi - lo)
    return clip_hparams(RenderHParams.from_dict(data))


def _resize_texture(frame: np.ndarray, height: int, width: int) -> np.ndarray:
    if frame.shape[0] == height and frame.shape[1] == width:
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)


def procedural_texture(height: int, width: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    image = np.zeros((height, width, 3), dtype=np.float32)
    image[..., 0] = 40 + 30 * np.sin(xx / rng.uniform(9.0, 25.0) + rng.random())
    image[..., 1] = 40 + 30 * np.cos(yy / rng.uniform(9.0, 25.0) + rng.random())
    image[..., 2] = 50 + 20 * np.sin((xx + yy) / rng.uniform(11.0, 29.0))
    noise = rng.normal(0, 6.0, size=image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def _sample_texture(
    bank: list[np.ndarray],
    height: int,
    width: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if bank:
        frame = bank[int(rng.integers(0, len(bank)))]
        return _resize_texture(frame, height, width)
    return procedural_texture(height, width, rng)


def _polygon_mask(
    height: int,
    width: int,
    hp: RenderHParams,
    rng: np.random.Generator,
) -> np.ndarray:
    diag = math.hypot(height, width)
    obj_diag = rng.uniform(hp.obj_diag_min, hp.obj_diag_max) * diag
    radius = max(6.0, obj_diag / 2.0)
    cx = rng.uniform(hp.obj_center_min, hp.obj_center_max) * width
    cy = rng.uniform(hp.obj_center_min, hp.obj_center_max) * height
    n_sides = int(rng.integers(5, 12))
    angles = np.sort(rng.uniform(0, 2 * math.pi, size=n_sides))
    irreg = hp.poly_irregularity
    spike = hp.poly_spikiness
    radii = radius * (1.0 + rng.uniform(-irreg, irreg, size=n_sides))
    radii = radii * (1.0 + rng.normal(0.0, spike, size=n_sides))
    radii = np.clip(radii, radius * 0.25, radius * 1.8)
    pts = np.stack(
        [cx + radii * np.cos(angles), cy + radii * np.sin(angles)],
        axis=1,
    ).astype(np.int32)
    mask = np.zeros((height, width), dtype=np.float32)
    cv2.fillPoly(mask, [pts], 1.0)
    if rng.random() < 0.35:
        hole_r = radii * rng.uniform(0.2, 0.45)
        hole = np.stack(
            [cx + hole_r * np.cos(angles), cy + hole_r * np.sin(angles)],
            axis=1,
        ).astype(np.int32)
        cv2.fillPoly(mask, [hole], 0.0)
    # Subdivision-style smoothing.
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=1.2)
    if rng.random() < hp.mask_blur_prob:
        sigma = max(0.4, hp.mask_blur_strength)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma)
    return np.clip(mask, 0.0, 1.0)


def _bilinear_grid_flow(
    height: int,
    width: int,
    grid_size: int,
    strength: float,
    rng: np.random.Generator,
) -> np.ndarray:
    grid_size = max(2, int(grid_size))
    ctrl = rng.uniform(-strength, strength, size=(grid_size, grid_size, 2)).astype(np.float32)
    flow = cv2.resize(ctrl, (width, height), interpolation=cv2.INTER_LINEAR)
    return flow.transpose(2, 0, 1)


def _rigid_flow(
    height: int,
    width: int,
    scale: float,
    angle_deg: float,
    tx: float,
    ty: float,
) -> np.ndarray:
    ys, xs = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    x = xs - cx
    y = ys - cy
    theta = math.radians(angle_deg)
    cos_a, sin_a = math.cos(theta), math.sin(theta)
    src_x = (cos_a * x + sin_a * y) / max(scale, 1e-3) + cx - tx
    src_y = (-sin_a * x + cos_a * y) / max(scale, 1e-3) + cy - ty
    flow = np.stack((src_x - xs, src_y - ys), axis=0).astype(np.float32)
    return flow


def _perspective_flow(height: int, width: int, strength: float, rng: np.random.Generator) -> np.ndarray:
    src = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    jitter = rng.uniform(-strength, strength, size=src.shape).astype(np.float32)
    dst = src + jitter
    matrix = cv2.getPerspectiveTransform(dst, src)
    ys, xs = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    ones = np.ones_like(xs)
    pts = np.stack((xs, ys, ones), axis=-1).reshape(-1, 3).T
    mapped = matrix @ pts
    mapped = mapped[:2] / np.clip(mapped[2:], 1e-6, None)
    src_x = mapped[0].reshape(height, width)
    src_y = mapped[1].reshape(height, width)
    return np.stack((src_x - xs, src_y - ys), axis=0).astype(np.float32)


def sample_layer_flow(
    height: int,
    width: int,
    hp: RenderHParams,
    rng: np.random.Generator,
    foreground: bool,
) -> np.ndarray:
    if foreground:
        scale = rng.uniform(hp.fg_scale_min, hp.fg_scale_max)
        angle = rng.uniform(-hp.fg_rot_max, hp.fg_rot_max)
        tx = rng.uniform(-hp.fg_trans_max, hp.fg_trans_max)
        ty = rng.uniform(-hp.fg_trans_max, hp.fg_trans_max)
        grid_strength = hp.fg_grid_strength
        grid_size = hp.fg_grid_size
        persp = hp.fg_trans_max * 0.35
    else:
        scale = rng.uniform(hp.bg_scale_min, hp.bg_scale_max)
        angle = rng.uniform(-hp.bg_rot_max, hp.bg_rot_max)
        tx = rng.uniform(-hp.bg_trans_max, hp.bg_trans_max)
        ty = rng.uniform(-hp.bg_trans_max, hp.bg_trans_max)
        grid_strength = hp.bg_grid_strength
        grid_size = hp.bg_grid_size
        persp = hp.bg_trans_max * 0.5
    flow = _rigid_flow(height, width, scale, angle, tx, ty)
    flow = flow + _perspective_flow(height, width, persp, rng)
    flow = flow + _bilinear_grid_flow(height, width, grid_size, grid_strength, rng)
    return flow.astype(np.float32)


def _warp_numpy(image: np.ndarray, sample_flow: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(np.ascontiguousarray(image)).float()
    if tensor.ndim == 2:
        tensor = tensor[None, None]
    elif tensor.ndim == 3:
        tensor = tensor.permute(2, 0, 1)[None]
    flow = torch.from_numpy(np.ascontiguousarray(sample_flow)).float()[None]
    warped = warp(tensor, flow, padding_mode="border")[0]
    if image.ndim == 2:
        return warped[0].numpy()
    return warped.permute(1, 2, 0).numpy()


def _motion_blur(image: np.ndarray, flow_mag: float, strength: float) -> np.ndarray:
    k = int(max(1, round(flow_mag * strength)))
    if k <= 1:
        return image
    if k % 2 == 0:
        k += 1
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(image, -1, kernel)


def _fog_mask(height: int, width: int, density: float, brightness: float, rng: np.random.Generator) -> np.ndarray:
    acc = np.zeros((height, width), dtype=np.float32)
    for scale, weight in ((8, 0.5), (16, 0.3), (32, 0.2)):
        noise = rng.normal(0.0, 1.0 / max(scale, 1), size=(max(2, height // scale), max(2, width // scale)))
        acc += weight * cv2.resize(noise.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    acc = acc - acc.mean()
    std = float(acc.std()) + 1e-6
    acc = acc / std
    fog = np.clip(brightness + density * acc, 0.0, 1.0)
    return fog.astype(np.float32)


def render_pair(
    hp: RenderHParams,
    appearance_bank: list[np.ndarray],
    height: int,
    width: int,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render (image1, image2, flow_12) as uint8 HWC, uint8 HWC, float32 2HW."""
    rng = rng or np.random.default_rng()
    hp = clip_hparams(hp)
    bg = _sample_texture(appearance_bank, height, width, rng)
    bg_sample = sample_layer_flow(height, width, hp, rng, foreground=False)
    image1 = bg.astype(np.float32)
    image2 = _warp_numpy(bg, bg_sample).astype(np.float32)
    # Sample field S means I2(p) = I1(p + S(p)), so RAFT flow I1->I2 is approximately -S.
    flow = -bg_sample.copy()
    owner = np.zeros((height, width), dtype=np.float32)

    n_fg = int(np.clip(hp.n_foreground, 0, 6))
    for _ in range(n_fg):
        tex = _sample_texture(appearance_bank, height, width, rng).astype(np.float32)
        mask = _polygon_mask(height, width, hp, rng)
        sample = sample_layer_flow(height, width, hp, rng, foreground=True)
        tex2 = _warp_numpy(tex, sample)
        mask2 = _warp_numpy(mask, sample)
        alpha1 = mask[..., None]
        alpha2 = np.clip(mask2, 0.0, 1.0)[..., None]
        image1 = alpha1 * tex + (1.0 - alpha1) * image1
        image2 = alpha2 * tex2 + (1.0 - alpha2) * image2
        hard = (mask >= 0.5).astype(np.float32)
        flow = hard[None] * (-sample) + (1.0 - hard[None]) * flow
        owner = np.maximum(owner, hard)

    mag = float(np.mean(np.sqrt(flow[0] ** 2 + flow[1] ** 2)))
    if rng.random() < hp.motion_blur_prob:
        image1 = _motion_blur(image1, mag, hp.motion_blur_strength)
        image2 = _motion_blur(image2, mag, hp.motion_blur_strength)
    if rng.random() < hp.fog_prob:
        fog = _fog_mask(height, width, hp.fog_density, hp.fog_brightness, rng)
        fog_rgb = fog[..., None]
        image1 = (1.0 - hp.fog_density) * image1 + hp.fog_density * (fog_rgb * 255.0)
        image2 = (1.0 - hp.fog_density) * image2 + hp.fog_density * (fog_rgb * 255.0)

    image1 = np.clip(image1, 0, 255).astype(np.uint8)
    image2 = np.clip(image2, 0, 255).astype(np.uint8)
    if not np.isfinite(flow).all():
        flow = np.nan_to_num(flow, nan=0.0, posinf=0.0, neginf=0.0)
    return image1, image2, flow.astype(np.float32)


class RenderedPairDataset(Dataset):
    """On-the-fly labeled pairs mixed from one or more render configs."""

    def __init__(
        self,
        hparams_list: list[RenderHParams],
        appearance_bank: list[np.ndarray],
        length: int = 256,
        height: int = 256,
        width: int = 320,
        seed: int = 0,
    ):
        if not hparams_list:
            raise ValueError("Need at least one RenderHParams config")
        self.hparams_list = [clip_hparams(hp) for hp in hparams_list]
        self.appearance_bank = appearance_bank
        self.length = max(1, int(length))
        self.height = height
        self.width = width
        self.seed = seed

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict:
        rng = np.random.default_rng(self.seed + index * 9973 + random.randint(0, 10_000))
        hp = self.hparams_list[index % len(self.hparams_list)]
        image1, image2, flow = render_pair(hp, self.appearance_bank, self.height, self.width, rng)
        image1_t = torch.from_numpy(image1).permute(2, 0, 1).float()
        image2_t = torch.from_numpy(image2).permute(2, 0, 1).float()
        flow_t = torch.from_numpy(flow).float()
        mask = torch.ones(1, self.height, self.width)
        return {
            "image1": image1_t,
            "image2": image2_t,
            "flow": flow_t,
            "mask": mask,
        }


def collate_rendered(batch: list[dict]) -> dict:
    return {
        "image1": torch.stack([b["image1"] for b in batch], dim=0),
        "image2": torch.stack([b["image2"] for b in batch], dim=0),
        "flow": torch.stack([b["flow"] for b in batch], dim=0),
        "mask": torch.stack([b["mask"] for b in batch], dim=0),
    }
