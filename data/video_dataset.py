"""
Video Frame Pair Dataset for ICO Pre-training
=============================================
Samples temporally distant frame pairs (x_t, x_{t+Δ}) from the same video.
Temporal gap Δ is randomised within [delta_min, delta_max] to expose the
model to a range of spurious-factor variation strengths.

Supports:
  - Kinetics-400 / Kinetics-700 (folder structure: root/split/class/video.mp4)
  - Something-Something V2 (folder structure: root/videos/*.mp4)
  - Generic flat folder of mp4/avi files (for custom datasets)
  - ImageNet (standard folder structure, for downstream evaluation)
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from torchvision import datasets
from PIL import Image

# Optional: use decord for fast video decoding (preferred)
try:
    import decord
    decord.bridge.set_bridge("torch")
    HAS_DECORD = True
except ImportError:
    HAS_DECORD = False

# Fallback: torchvision
try:
    import torchvision.io as tvio
    HAS_TVIO = True
except ImportError:
    HAS_TVIO = False


# ---------------------------------------------------------------------------
# Utility: load a video and sample two frames
# ---------------------------------------------------------------------------

def _load_video_frames(
    video_path: str,
    delta_min: int,
    delta_max: int,
) -> Tuple[Optional[Image.Image], Optional[Image.Image]]:
    """
    Load two temporally separated frames from a video file.

    Returns:
        (frame_t, frame_tp) as PIL Images, or (None, None) on failure.
    """
    if HAS_DECORD:
        return _load_with_decord(video_path, delta_min, delta_max)
    elif HAS_TVIO:
        return _load_with_torchvision(video_path, delta_min, delta_max)
    else:
        raise RuntimeError(
            "No video backend found. Install decord or torchvision with video support:\n"
            "  pip install decord\n  or\n  pip install torchvision"
        )


def _load_with_decord(
    path: str, delta_min: int, delta_max: int
) -> Tuple[Optional[Image.Image], Optional[Image.Image]]:
    try:
        vr = decord.VideoReader(path, ctx=decord.cpu(0))
        n_frames = len(vr)
        if n_frames < delta_min + 1:
            return None, None
        delta = random.randint(delta_min, min(delta_max, n_frames - 1))
        t = random.randint(0, n_frames - delta - 1)
        frames = vr.get_batch([t, t + delta])          # (2, H, W, C) uint8 tensor
        f1 = Image.fromarray(frames[0].numpy())
        f2 = Image.fromarray(frames[1].numpy())
        return f1, f2
    except Exception:
        return None, None


def _load_with_torchvision(
    path: str, delta_min: int, delta_max: int
) -> Tuple[Optional[Image.Image], Optional[Image.Image]]:
    try:
        video, _, info = tvio.read_video(path, output_format="THWC")
        n_frames = video.shape[0]
        if n_frames < delta_min + 1:
            return None, None
        delta = random.randint(delta_min, min(delta_max, n_frames - 1))
        t = random.randint(0, n_frames - delta - 1)
        f1 = Image.fromarray(video[t].numpy())
        f2 = Image.fromarray(video[t + delta].numpy())
        return f1, f2
    except Exception:
        return None, None


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class VideoFramePairDataset(Dataset):
    """
    Samples (frame_t, frame_t+Δ) pairs from a collection of videos.

    Args:
        video_root  : root directory containing video files
        transform   : torchvision transform applied INDEPENDENTLY to each frame
        delta_min   : minimum temporal gap between sampled frames
        delta_max   : maximum temporal gap between sampled frames
        extensions  : video file extensions to include
        max_videos  : if set, limit the dataset to this many videos (for debugging)

    Returns per item:
        {
            "frame_t":  Tensor (C, H, W),
            "frame_tp": Tensor (C, H, W),
            "video_id": int index of the source video,
        }
    """

    VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".webm"}

    def __init__(
        self,
        video_root: str,
        transform: Optional[Callable] = None,
        delta_min: int = 8,
        delta_max: int = 64,
        extensions: Optional[set] = None,
        max_videos: Optional[int] = None,
    ):
        self.transform = transform
        self.delta_min = delta_min
        self.delta_max = delta_max
        self.extensions = extensions or self.VIDEO_EXTENSIONS

        self.video_paths = self._collect_videos(video_root, max_videos)
        if len(self.video_paths) == 0:
            raise ValueError(f"No video files found in '{video_root}'")

        print(f"[VideoFramePairDataset] Found {len(self.video_paths)} videos in '{video_root}'")

    def _collect_videos(self, root: str, max_videos: Optional[int]) -> List[str]:
        paths = []
        for dirpath, _, filenames in os.walk(root):
            for fname in filenames:
                if Path(fname).suffix.lower() in self.extensions:
                    paths.append(os.path.join(dirpath, fname))
        paths.sort()
        if max_videos is not None:
            paths = paths[:max_videos]
        return paths

    def __len__(self) -> int:
        return len(self.video_paths)

    def __getitem__(self, idx: int) -> dict:
        video_path = self.video_paths[idx]
        f1, f2 = _load_video_frames(video_path, self.delta_min, self.delta_max)

        # Retry with another random video on failure
        if f1 is None:
            alt_idx = random.randint(0, len(self) - 1)
            video_path = self.video_paths[alt_idx]
            f1, f2 = _load_video_frames(video_path, self.delta_min, self.delta_max)

        if f1 is None:
            # Last resort: return zeros
            dummy = torch.zeros(3, 224, 224)
            return {"frame_t": dummy, "frame_tp": dummy, "video_id": idx}

        if self.transform is not None:
            if getattr(self.transform, "paired", False):
                ft, ftp = self.transform(f1, f2)
            else:
                ft = self.transform(f1)
                ftp = self.transform(f2)
        else:
            to_tensor = __import__("torchvision").transforms.ToTensor()
            ft  = to_tensor(f1)
            ftp = to_tensor(f2)

        return {"frame_t": ft, "frame_tp": ftp, "video_id": idx}


# ---------------------------------------------------------------------------
# ImageNet dataset (for downstream fine-tuning / evaluation)
# ---------------------------------------------------------------------------

class ImageNetDataset(datasets.ImageFolder):
    """
    Standard ImageNet folder dataset with optional multi-crop.
    Thin wrapper around torchvision.datasets.ImageFolder.
    """

    def __init__(self, root: str, split: str = "train", transform: Optional[Callable] = None):
        split_root = os.path.join(root, split)
        super().__init__(split_root, transform=transform)


# ---------------------------------------------------------------------------
# Spurious-correlation evaluation datasets
# ---------------------------------------------------------------------------

class WaterbirdsDataset(Dataset):
    """
    Waterbirds benchmark (Sagawa et al., 2020).

    Folder layout expected:
        root/
          waterbird_complete95_forest2water2/
            metadata.csv
            0/  (landbird)
              0/  (land background)
              1/  (water background)
            1/  (waterbird)
              0/
              1/

    Requires: pandas
    """

    def __init__(
        self,
        root: str,
        split: str = "test",  # "train", "val", "test"
        transform: Optional[Callable] = None,
    ):
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas is required for WaterbirdsDataset: pip install pandas")

        self.root = root
        self.transform = transform

        metadata_path = os.path.join(
            root, "waterbird_complete95_forest2water2", "metadata.csv"
        )
        df = pd.read_csv(metadata_path)
        split_map = {"train": 0, "val": 1, "test": 2}
        df = df[df["split"] == split_map[split]].reset_index(drop=True)

        self.img_paths = [
            os.path.join(root, "waterbird_complete95_forest2water2", p)
            for p in df["img_filename"].tolist()
        ]
        self.labels = df["y"].tolist()           # bird species (0/1)
        self.place  = df["place"].tolist()       # background (0/1)
        self.groups = [2 * y + p for y, p in zip(self.labels, self.place)]

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> Tuple:
        img = Image.open(self.img_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx], self.groups[idx]
