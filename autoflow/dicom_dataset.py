"""Multi-frame DICOM cine loading and pair/triplet sampling."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pydicom
import torch
from torch.utils.data import Dataset

_DCM_SUFFIXES = (".dcm", ".dicom")


def is_3d_volume(ds: pydicom.Dataset) -> bool:
    """Heuristic filter for 3D volumes that are not 2D cines."""
    sop = str(ds.get("SOPClassUID", ""))
    if sop in {
        "1.2.840.10008.5.1.4.1.1.6.2",  # Enhanced US Volume
        "1.2.840.10008.5.1.4.1.1.2.1",  # Enhanced CT
        "1.2.840.10008.5.1.4.1.1.4.1",  # Enhanced MR
    }:
        n_frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
        if n_frames <= 1:
            return True
    image_type = [str(x).upper() for x in ds.get("ImageType", [])]
    if any(k in image_type for k in ["VOLUME", "3D RENDERING", "3D"]):
        return True
    private_creators = [
        str(elem.value)
        for elem in ds
        if elem.tag.is_private and elem.tag.element <= 0x00FF
    ]
    volume_markers = (
        "Philips US Imaging DD",
        "GEMS_Ultrasound_MovieGroup",
        "GEMS_Kretz",
        "SIEMENS Ultrasound",
    )
    return any(marker in creator for creator in private_creators for marker in volume_markers)


def find_dicom_files(root: str) -> list[str]:
    matches: list[str] = []
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            lower = name.lower()
            if lower.endswith(_DCM_SUFFIXES) or lower.endswith(".dcm"):
                matches.append(os.path.join(dirpath, name))
            elif name[-3:].lower() == "dcm":
                matches.append(os.path.join(dirpath, name))
    return sorted(set(matches))


def _as_uint8_rgb(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.dtype != np.uint8:
        array = array.astype(np.float32)
        finite = array[np.isfinite(array)]
        if finite.size == 0:
            array = np.zeros(array.shape, dtype=np.uint8)
        else:
            lo, hi = float(finite.min()), float(finite.max())
            if hi <= 1.0 and lo >= 0.0:
                array = array * 255.0
            elif hi > lo:
                array = (array - lo) / (hi - lo) * 255.0
            array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=-1)
    elif array.ndim == 3 and array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    elif array.ndim == 3 and array.shape[-1] > 3:
        array = array[..., :3]
    return np.ascontiguousarray(array)


def _maybe_rgb(ds: pydicom.Dataset, pixels: np.ndarray) -> np.ndarray:
    try:
        handler = pydicom.pixel_data_handlers.numpy_handler
        if handler.should_change_PhotometricInterpretation_to_RGB(ds):
            pixels = pydicom.pixel_data_handlers.convert_color_space(
                pixels, ds.PhotometricInterpretation, "RGB"
            )
    except Exception:
        pass
    photometric = str(ds.get("PhotometricInterpretation", "")).upper()
    if photometric == "PALETTE COLOR":
        try:
            pixels = pydicom.pixel_data_handlers.apply_color_lut(pixels, ds)
        except Exception:
            pass
    return pixels


def cine_to_frames(ds: pydicom.Dataset, pixels: np.ndarray) -> np.ndarray:
    """Return a (T, H, W, 3) uint8 movie from a decoded DICOM pixel array."""
    pixels = _maybe_rgb(ds, pixels)
    if pixels.ndim == 2:
        frames = pixels[None]
    elif pixels.ndim == 3:
        if pixels.shape[-1] in (3, 4) and int(getattr(ds, "NumberOfFrames", 1) or 1) <= 1:
            frames = pixels[None, ..., :3]
        else:
            frames = pixels
    elif pixels.ndim == 4:
        frames = pixels[..., :3]
    else:
        raise ValueError(f"Unsupported pixel array shape {pixels.shape}")

    rgb_frames = [_as_uint8_rgb(frame if frame.ndim == 3 else frame) for frame in frames]
    movie = np.stack(rgb_frames, axis=0)
    if movie.shape[-1] == 1:
        movie = np.repeat(movie, 3, axis=-1)
    return movie


def load_cine(path: str, skip_3d: bool = True) -> np.ndarray | None:
    ds = pydicom.dcmread(path, force=True)
    if skip_3d and is_3d_volume(ds):
        return None
    pixels = ds.pixel_array
    movie = cine_to_frames(ds, pixels)
    if movie.shape[0] < 2:
        return None
    return movie


def resize_movie(movie: np.ndarray, max_side: int) -> np.ndarray:
    if max_side <= 0:
        return movie
    height, width = movie.shape[1:3]
    longest = max(height, width)
    if longest <= max_side:
        return movie
    scale = max_side / float(longest)
    new_h = max(8, int(round(height * scale)))
    new_w = max(8, int(round(width * scale)))
    tensor = torch.from_numpy(movie).permute(0, 3, 1, 2).float()
    resized = torch.nn.functional.interpolate(
        tensor, size=(new_h, new_w), mode="bilinear", align_corners=False
    )
    return resized.clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()


def frames_to_tensor(frames: np.ndarray) -> torch.Tensor:
    """(T, H, W, 3) uint8 -> (T, 3, H, W) float32 in [0, 255]."""
    tensor = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)
    return tensor.float()


@dataclass
class ClipIndex:
    path: str
    n_frames: int
    stem: str


class DicomCineDataset(Dataset):
    """Index consecutive frame pairs or triplets from a folder of cine DICOMs."""

    def __init__(
        self,
        dicom_dir: str,
        mode: str = "pair",
        max_side: int = 384,
        skip_3d: bool = True,
        max_clips: int | None = None,
        synthetic_clips: int = 0,
        synthetic_frames: int = 8,
        synthetic_size: tuple[int, int] = (192, 256),
    ):
        if mode not in {"pair", "triplet"}:
            raise ValueError("mode must be 'pair' or 'triplet'")
        self.mode = mode
        self.max_side = max_side
        self.min_frames = 2 if mode == "pair" else 3
        self.clips: list[ClipIndex] = []
        self._cache: dict[str, np.ndarray] = {}
        self._synthetic: dict[str, np.ndarray] = {}

        if synthetic_clips > 0:
            for i in range(synthetic_clips):
                key = f"synthetic_{i:04d}"
                self._synthetic[key] = make_synthetic_cine(
                    n_frames=synthetic_frames,
                    height=synthetic_size[0],
                    width=synthetic_size[1],
                    seed=i,
                )
                self.clips.append(
                    ClipIndex(path=key, n_frames=synthetic_frames, stem=key)
                )
        elif dicom_dir:
            paths = find_dicom_files(dicom_dir)
            if max_clips is not None:
                paths = paths[:max_clips]
            for path in paths:
                try:
                    movie = load_cine(path, skip_3d=skip_3d)
                except Exception as error:
                    print(f"Skipping unreadable DICOM {path}: {error}")
                    continue
                if movie is None or movie.shape[0] < self.min_frames:
                    continue
                movie = resize_movie(movie, max_side)
                self._cache[path] = movie
                stem = os.path.splitext(os.path.basename(path))[0]
                self.clips.append(ClipIndex(path=path, n_frames=movie.shape[0], stem=stem))

        self.samples: list[tuple[int, int]] = []
        for clip_idx, clip in enumerate(self.clips):
            last = clip.n_frames - (1 if mode == "pair" else 2)
            for t in range(last):
                self.samples.append((clip_idx, t))

        if not self.samples:
            raise RuntimeError(
                "No usable multi-frame DICOM cines were found. "
                "Need files with at least "
                f"{self.min_frames} frames under {dicom_dir!r}."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def _movie(self, clip: ClipIndex) -> np.ndarray:
        if clip.path in self._synthetic:
            return self._synthetic[clip.path]
        if clip.path in self._cache:
            return self._cache[clip.path]
        movie = load_cine(clip.path)
        if movie is None:
            raise RuntimeError(f"Failed to reload {clip.path}")
        movie = resize_movie(movie, self.max_side)
        self._cache[clip.path] = movie
        return movie

    def appearance_bank(self, max_frames: int = 256) -> list[np.ndarray]:
        """Collect cine frames used as AutoFlow layer textures."""
        frames: list[np.ndarray] = []
        for clip in self.clips:
            movie = self._movie(clip)
            for t in range(movie.shape[0]):
                frames.append(movie[t])
                if len(frames) >= max_frames:
                    return frames
        return frames

    def __getitem__(self, index: int) -> dict:
        clip_idx, t = self.samples[index]
        clip = self.clips[clip_idx]
        movie = self._movie(clip)
        if self.mode == "pair":
            frames = movie[t : t + 2]
        else:
            frames = movie[t : t + 3]
        tensor = frames_to_tensor(frames)
        return {
            "frames": tensor,
            "path": clip.path,
            "stem": clip.stem,
            "t": t,
            "n_frames": clip.n_frames,
        }


def make_synthetic_cine(
    n_frames: int = 8,
    height: int = 192,
    width: int = 256,
    seed: int = 0,
) -> np.ndarray:
    """Moving blobs used for smoke tests when no DICOM folder is available."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    frames = []
    cx, cy = width * 0.35, height * 0.45
    vx, vy = 2.5, 1.25
    for t in range(n_frames):
        image = np.zeros((height, width, 3), dtype=np.float32)
        image[..., 0] = 30 + 20 * np.sin(xx / 17.0)
        image[..., 1] = 30 + 20 * np.cos(yy / 19.0)
        image[..., 2] = 40
        blob = np.exp(-((xx - cx - vx * t) ** 2 + (yy - cy - vy * t) ** 2) / (2 * 18.0**2))
        image += blob[..., None] * np.array([180, 160, 90], dtype=np.float32)
        noise = rng.normal(0, 3.0, size=image.shape)
        frames.append(np.clip(image + noise, 0, 255).astype(np.uint8))
    return np.stack(frames, axis=0)


def write_synthetic_dicom(path: str, movie: np.ndarray) -> None:
    """Write a multi-frame RGB DICOM cine for tests."""
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    movie = np.ascontiguousarray(movie.astype(np.uint8))
    n_frames, height, width, _ = movie.shape

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.3.1"
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(path, {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "US"
    ds.PhotometricInterpretation = "RGB"
    ds.SamplesPerPixel = 3
    ds.PlanarConfiguration = 0
    ds.NumberOfFrames = n_frames
    ds.Rows = height
    ds.Columns = width
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = movie.tobytes()
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.save_as(path, write_like_original=False)


def collate_samples(batch: Iterable[dict]) -> dict:
    frames = torch.stack([item["frames"] for item in batch], dim=0)
    return {
        "frames": frames,
        "path": [item["path"] for item in batch],
        "stem": [item["stem"] for item in batch],
        "t": torch.tensor([item["t"] for item in batch], dtype=torch.long),
        "n_frames": torch.tensor([item["n_frames"] for item in batch], dtype=torch.long),
    }
