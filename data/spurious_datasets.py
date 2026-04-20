"""
Datasets for spurious-correlation benchmarks.

Each dataset returns:
    image, label, group

where `group` indexes a spurious subgroup such as label-background or
label-context.  This lets us train normally while reporting worst-group
accuracy, which is the key metric for causal robustness.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets import CelebA

from .video_dataset import WaterbirdsDataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPEG", ".JPG", ".PNG"}


def _list_image_files(root: str) -> List[str]:
    files = []
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if Path(fname).suffix in IMAGE_EXTENSIONS:
                files.append(os.path.join(dirpath, fname))
    files.sort()
    return files


class WaterbirdsBenchmarkDataset(WaterbirdsDataset):
    def __init__(self, root: str, split: str = "test", transform: Optional[Callable] = None):
        super().__init__(root=root, split=split, transform=transform)
        self.num_classes = 2
        self.n_groups = 4


class CelebABenchmarkDataset(Dataset):
    """
    CelebA with explicit target and spurious attributes.
    """

    def __init__(
        self,
        root: str,
        split: str = "test",
        transform: Optional[Callable] = None,
        target_attr: str = "Blond_Hair",
        spurious_attr: str = "Male",
    ):
        celeb_split = {"val": "valid"}.get(split, split)
        self.dataset = CelebA(
            root=root,
            split=celeb_split,
            target_type="attr",
            transform=transform,
            download=False,
        )
        self.transform = transform
        self.target_attr = target_attr
        self.spurious_attr = spurious_attr
        self.target_idx = self.dataset.attr_names.index(target_attr)
        self.spurious_idx = self.dataset.attr_names.index(spurious_attr)
        self.num_classes = 2
        self.n_groups = 4

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int):
        image, attrs = self.dataset[idx]
        label = int(attrs[self.target_idx].item())
        spurious = int(attrs[self.spurious_idx].item())
        group = 2 * label + spurious
        return image, label, group


class NICOPPBenchmarkDataset(Dataset):
    """
    Flexible NICO++ loader.

    Expected layout:
        root/
          train/
            class_a/
              context_1/
                xxx.jpg
          val/
          test/

    If `root/split` does not exist, `root` itself is treated as the split root.
    """

    def __init__(
        self,
        root: str,
        split: str = "test",
        transform: Optional[Callable] = None,
    ):
        self.root = self._resolve_split_root(root, split)
        self.transform = transform
        self.samples: List[Tuple[str, int, int]] = []

        class_names = sorted(
            entry.name for entry in os.scandir(self.root)
            if entry.is_dir() and not entry.name.startswith(".")
        )
        if not class_names:
            raise ValueError(f"No class folders found in '{self.root}'")

        self.class_to_idx = {name: idx for idx, name in enumerate(class_names)}
        self.context_to_idx: Dict[str, int] = {}
        self.group_to_idx: Dict[Tuple[int, int], int] = {}

        for class_name in class_names:
            class_root = os.path.join(self.root, class_name)
            context_names = sorted(
                entry.name for entry in os.scandir(class_root)
                if entry.is_dir() and not entry.name.startswith(".")
            )
            for context_name in context_names:
                if context_name not in self.context_to_idx:
                    self.context_to_idx[context_name] = len(self.context_to_idx)
                context_idx = self.context_to_idx[context_name]
                group_key = (self.class_to_idx[class_name], context_idx)
                if group_key not in self.group_to_idx:
                    self.group_to_idx[group_key] = len(self.group_to_idx)

                context_root = os.path.join(class_root, context_name)
                for image_path in _list_image_files(context_root):
                    self.samples.append(
                        (image_path, self.class_to_idx[class_name], self.group_to_idx[group_key])
                    )

        if not self.samples:
            raise ValueError(f"No images found in '{self.root}'")

        self.num_classes = len(self.class_to_idx)
        self.n_groups = len(self.group_to_idx)

    @staticmethod
    def _resolve_split_root(root: str, split: str) -> str:
        candidates = [
            os.path.join(root, split),
            os.path.join(root, {"val": "valid"}.get(split, split)),
            root,
        ]
        for candidate in candidates:
            if os.path.isdir(candidate):
                return candidate
        raise ValueError(f"Could not resolve split '{split}' under '{root}'")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        image_path, label, group = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label, group


def build_spurious_dataset(
    benchmark: str,
    root: str,
    split: str,
    transform: Optional[Callable] = None,
    target_attr: str = "Blond_Hair",
    spurious_attr: str = "Male",
):
    name = benchmark.lower()
    if name == "waterbirds":
        return WaterbirdsBenchmarkDataset(root=root, split=split, transform=transform)
    if name == "celeba":
        return CelebABenchmarkDataset(
            root=root,
            split=split,
            transform=transform,
            target_attr=target_attr,
            spurious_attr=spurious_attr,
        )
    if name in {"nico", "nico++", "nicopp"}:
        return NICOPPBenchmarkDataset(root=root, split=split, transform=transform)
    raise ValueError(f"Unknown spurious benchmark '{benchmark}'")
