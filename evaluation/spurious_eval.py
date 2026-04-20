"""
Spurious correlation benchmark evaluation.

Supports:
  - Waterbirds
  - CelebA
  - NICO++

All benchmarks are evaluated with average accuracy, worst-group accuracy,
and the accuracy gap between the two.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from data.spurious_datasets import build_spurious_dataset


class GroupAccuracyTracker:
    """Accumulates correct / total counts per group for worst-group analysis."""

    def __init__(self, n_groups: int):
        self.n_groups = n_groups
        self.correct = torch.zeros(n_groups)
        self.total = torch.zeros(n_groups)

    def update(self, preds: torch.Tensor, labels: torch.Tensor, groups: torch.Tensor):
        for group_idx in range(self.n_groups):
            mask = groups == group_idx
            if mask.sum() == 0:
                continue
            self.correct[group_idx] += (preds[mask] == labels[mask]).sum().item()
            self.total[group_idx] += mask.sum().item()

    def worst_group_accuracy(self) -> float:
        accs = [
            (self.correct[group_idx] / self.total[group_idx]).item()
            for group_idx in range(self.n_groups)
            if self.total[group_idx] > 0
        ]
        return min(accs) if accs else 0.0

    def average_accuracy(self) -> float:
        total_correct = self.correct.sum().item()
        total_total = self.total.sum().item()
        return total_correct / total_total if total_total > 0 else 0.0

    def per_group_accuracy(self) -> List[float]:
        return [
            (self.correct[group_idx] / self.total[group_idx]).item()
            if self.total[group_idx] > 0 else 0.0
            for group_idx in range(self.n_groups)
        ]


@torch.no_grad()
def evaluate_grouped_dataset(
    model: nn.Module,
    dataset,
    device: torch.device,
    batch_size: int = 128,
    num_workers: int = 4,
    metric_prefix: str = "",
) -> Dict[str, float]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model.eval()
    tracker = GroupAccuracyTracker(n_groups=dataset.n_groups)

    for images, labels, groups in loader:
        images = images.to(device)
        labels = labels.to(device)
        groups = groups.to(device)

        logits = model(images)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]

        if logits.shape[-1] != dataset.num_classes:
            raise ValueError(
                f"Model head outputs {logits.shape[-1]} classes, but "
                f"'{metric_prefix or 'dataset'}' expects {dataset.num_classes}. "
                "Use a benchmark-specific fine-tuned checkpoint or pass the correct --num_classes."
            )

        preds = logits.argmax(dim=1)
        tracker.update(preds, labels, groups)

    avg = 100.0 * tracker.average_accuracy()
    worst = 100.0 * tracker.worst_group_accuracy()
    gap = avg - worst
    results = {
        f"{metric_prefix}/avg_acc": avg,
        f"{metric_prefix}/worst_group_acc": worst,
        f"{metric_prefix}/gap": gap,
    }

    for group_idx, acc in enumerate(tracker.per_group_accuracy()):
        results[f"{metric_prefix}/group{group_idx}_acc"] = 100.0 * acc

    return results


def _build_eval_transform(img_size: int = 224):
    return transforms.Compose([
        transforms.Resize(int(img_size * 256 / 224)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def evaluate_waterbirds(
    model: nn.Module,
    data_root: str,
    device: torch.device,
    img_size: int = 224,
    batch_size: int = 128,
    num_workers: int = 4,
) -> Dict[str, float]:
    dataset = build_spurious_dataset(
        benchmark="waterbirds",
        root=data_root,
        split="test",
        transform=_build_eval_transform(img_size),
    )
    results = evaluate_grouped_dataset(
        model,
        dataset,
        device,
        batch_size=batch_size,
        num_workers=num_workers,
        metric_prefix="waterbirds",
    )
    _print_results("Waterbirds", results, ["waterbirds/avg_acc", "waterbirds/worst_group_acc", "waterbirds/gap"])
    return results


def evaluate_celeba(
    model: nn.Module,
    data_root: str,
    device: torch.device,
    target_attr: str = "Blond_Hair",
    spurious_attr: str = "Male",
    img_size: int = 224,
    batch_size: int = 128,
    num_workers: int = 4,
) -> Dict[str, float]:
    dataset = build_spurious_dataset(
        benchmark="celeba",
        root=data_root,
        split="test",
        transform=_build_eval_transform(img_size),
        target_attr=target_attr,
        spurious_attr=spurious_attr,
    )
    results = evaluate_grouped_dataset(
        model,
        dataset,
        device,
        batch_size=batch_size,
        num_workers=num_workers,
        metric_prefix="celeba",
    )
    _print_results("CelebA", results, ["celeba/avg_acc", "celeba/worst_group_acc", "celeba/gap"])
    return results


def evaluate_nico(
    model: nn.Module,
    data_root: str,
    device: torch.device,
    img_size: int = 224,
    batch_size: int = 128,
    num_workers: int = 4,
) -> Dict[str, float]:
    dataset = build_spurious_dataset(
        benchmark="nico",
        root=data_root,
        split="test",
        transform=_build_eval_transform(img_size),
    )
    results = evaluate_grouped_dataset(
        model,
        dataset,
        device,
        batch_size=batch_size,
        num_workers=num_workers,
        metric_prefix="nico",
    )
    _print_results("NICO++", results, ["nico/avg_acc", "nico/worst_group_acc", "nico/gap"])
    return results


def _resolve_benchmark_root(data_root: str, benchmark: str) -> Optional[str]:
    if not os.path.isdir(data_root):
        return None

    if benchmark == "waterbirds":
        if os.path.exists(os.path.join(data_root, "waterbird_complete95_forest2water2", "metadata.csv")):
            return data_root
    elif benchmark == "celeba":
        if any(os.path.exists(os.path.join(data_root, name)) for name in ["list_attr_celeba.txt", "Anno", "img_align_celeba"]):
            return data_root
    elif benchmark == "nico":
        if any(os.path.isdir(os.path.join(data_root, split)) for split in ["train", "val", "valid", "test"]):
            return data_root

    candidates = {
        "waterbirds": ["waterbirds"],
        "celeba": ["celeba", "CelebA"],
        "nico": ["nico", "nico++", "nicopp", "NICO++"],
    }[benchmark]
    for name in candidates:
        candidate = os.path.join(data_root, name)
        if os.path.isdir(candidate):
            return candidate
    return None


def evaluate_spurious_correlation(
    model: nn.Module,
    data_root: str,
    device: torch.device,
    benchmarks: Optional[List[str]] = None,
    img_size: int = 224,
    batch_size: int = 128,
    num_workers: int = 4,
    target_attr: str = "Blond_Hair",
    spurious_attr: str = "Male",
) -> Dict[str, float]:
    if benchmarks is None:
        benchmarks = ["waterbirds", "celeba", "nico"]

    all_results: Dict[str, float] = {}

    for benchmark in benchmarks:
        bm_root = _resolve_benchmark_root(data_root, benchmark)
        if bm_root is None:
            print(f"[Spurious Eval] Skipping '{benchmark}': directory not found.")
            continue

        if benchmark == "waterbirds":
            results = evaluate_waterbirds(model, bm_root, device, img_size, batch_size, num_workers)
        elif benchmark == "celeba":
            results = evaluate_celeba(
                model,
                bm_root,
                device,
                target_attr=target_attr,
                spurious_attr=spurious_attr,
                img_size=img_size,
                batch_size=batch_size,
                num_workers=num_workers,
            )
        elif benchmark == "nico":
            results = evaluate_nico(model, bm_root, device, img_size, batch_size, num_workers)
        else:
            print(f"[Spurious Eval] Unknown benchmark '{benchmark}' — skipping.")
            continue

        all_results.update(results)

    return all_results


def _print_results(name: str, results: dict, keys: list):
    summary = "  ".join(f"{key.split('/')[-1]}={results[key]:.2f}%" for key in keys if key in results)
    print(f"[{name}] {summary}")
