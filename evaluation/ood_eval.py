"""
OOD Robustness Evaluation
==========================
Evaluates DCA-ViT (and baselines) on the standard ImageNet OOD benchmarks:

  - ImageNet-A   : adversarial natural examples
  - ImageNet-R   : renditions (cartoons, sketches, etc.)
  - ImageNet-Sk  : ImageNet-Sketch (pen & ink drawings)
  - ImageNet-V2  : test set replication with distribution shift
  - ObjectNet    : controlled view/background changes

Each benchmark is a subset of ImageNet-1K classes.  We report top-1 accuracy
on each, plus the mean across all benchmarks.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ---------------------------------------------------------------------------
# Benchmark metadata: class index remapping for subset benchmarks
# ---------------------------------------------------------------------------

# ImageNet-A and ImageNet-R only contain a subset of 200 classes.
# The indices in these datasets map to a subset of ImageNet-1K class IDs.
# Official mapping files are available at the benchmark repositories.
# We load them from disk if available; otherwise we evaluate without remapping.

def _load_imagenet_a_class_indices() -> Optional[List[int]]:
    """Return the 200 ImageNet class indices present in ImageNet-A."""
    # These are the standard 200 classes used in ImageNet-A
    # Source: https://github.com/hendrycks/natural-adv-examples
    indices = [
        6, 11, 13, 15, 17, 22, 23, 27, 30, 37, 39, 42, 47, 50, 57, 70, 71,
        76, 79, 89, 90, 94, 96, 97, 99, 105, 107, 108, 110, 113, 124, 125,
        130, 132, 143, 144, 150, 151, 207, 234, 235, 254, 277, 283, 287, 291,
        295, 298, 301, 306, 307, 308, 309, 310, 311, 313, 314, 315, 317, 319,
        323, 324, 326, 327, 330, 334, 335, 336, 347, 361, 363, 372, 378, 386,
        397, 400, 401, 402, 404, 407, 411, 416, 417, 420, 425, 428, 430, 437,
        438, 445, 456, 457, 461, 462, 470, 472, 483, 486, 488, 492, 496, 514,
        516, 528, 530, 539, 542, 543, 549, 552, 557, 561, 562, 569, 572, 573,
        575, 579, 589, 606, 608, 617, 621, 629, 636, 643, 658, 667, 677, 682,
        684, 687, 701, 717, 728, 729, 734, 736, 745, 746, 749, 752, 758, 763,
        765, 768, 773, 774, 776, 779, 780, 786, 792, 797, 802, 803, 804, 813,
        815, 820, 823, 831, 833, 835, 839, 845, 847, 850, 859, 862, 870, 879,
        880, 888, 890, 897, 900, 907, 913, 924, 932, 933, 934, 936, 937, 943,
        945, 947, 951, 954, 956, 957, 959, 971, 972, 980, 981, 984, 986, 987,
    ]
    return indices  # length 200


def _load_imagenet_r_class_indices() -> Optional[List[int]]:
    """Return the 200 ImageNet class indices present in ImageNet-R."""
    return [
        1, 2, 4, 6, 8, 9, 11, 13, 22, 23, 26, 29, 31, 39, 47, 63, 71, 76, 79, 84,
        90, 94, 96, 97, 99, 100, 105, 107, 113, 122, 125, 130, 132, 144, 145, 147,
        148, 150, 151, 155, 160, 161, 162, 163, 171, 172, 178, 187, 195, 199, 203,
        207, 208, 219, 231, 232, 234, 235, 242, 245, 247, 250, 251, 254, 259, 260,
        263, 265, 267, 269, 276, 277, 281, 288, 289, 291, 292, 293, 296, 299, 301,
        308, 309, 310, 311, 314, 315, 319, 323, 327, 330, 334, 335, 337, 338, 340,
        341, 344, 347, 353, 355, 361, 362, 365, 366, 367, 368, 372, 388, 390, 393,
        397, 401, 407, 413, 414, 425, 428, 430, 435, 437, 441, 447, 448, 457, 462,
        463, 469, 470, 471, 472, 476, 483, 487, 515, 546, 555, 558, 570, 579, 583,
        587, 593, 594, 596, 609, 613, 617, 621, 629, 637, 657, 658, 701, 717, 724,
        763, 768, 774, 776, 779, 780, 787, 805, 812, 815, 820, 824, 833, 847, 852,
        866, 875, 883, 889, 895, 907, 928, 931, 932, 933, 934, 936, 937, 943, 945,
        947, 948, 949, 951, 953, 954, 957, 963, 965, 967, 980, 981, 983, 988,
    ]


# ---------------------------------------------------------------------------
# Dataset builders
# ---------------------------------------------------------------------------

def _build_eval_loader(
    root: str,
    img_size: int = 224,
    batch_size: int = 256,
    num_workers: int = 8,
) -> DataLoader:
    transform = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    dataset = datasets.ImageFolder(root, transform=transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )


# ---------------------------------------------------------------------------
# Accuracy computation
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_accuracy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_indices: Optional[List[int]] = None,
) -> Tuple[float, float]:
    """
    Compute top-1 and top-5 accuracy.

    Args:
        class_indices: if provided, restrict logits to these class indices
                       (for ImageNet-A / ImageNet-R subsets).
    """
    model.eval()
    correct_1 = correct_5 = total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        if isinstance(logits, tuple):
            logits = logits[0]  # DCA returns (logits, ...) when subspaces requested

        if class_indices is not None:
            idx_tensor = torch.tensor(class_indices, device=device)
            logits = logits[:, idx_tensor]

        top5 = logits.topk(5, dim=1).indices
        correct_1 += (top5[:, 0] == labels).sum().item()
        correct_5 += (top5 == labels.unsqueeze(1)).any(dim=1).sum().item()
        total += labels.size(0)

    top1 = 100.0 * correct_1 / total
    top5 = 100.0 * correct_5 / total
    return top1, top5


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------

def evaluate_ood_robustness(
    model: nn.Module,
    data_root: str,
    device: torch.device,
    img_size: int = 224,
    batch_size: int = 256,
    num_workers: int = 8,
    benchmarks: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate OOD robustness on multiple ImageNet benchmarks.

    Args:
        model       : DCA-ViT (or any nn.Module with a forward → logits)
        data_root   : root folder containing benchmark sub-directories, e.g.
                        data_root/
                          imagenet-a/
                          imagenet-r/
                          imagenet-sketch/
                          imagenet-v2/
        device      : evaluation device
        benchmarks  : list of benchmark names to evaluate
                      (default: all four standard ones)

    Returns:
        dict mapping benchmark name → {"top1": ..., "top5": ...}
    """
    if benchmarks is None:
        benchmarks = ["imagenet-a", "imagenet-r", "imagenet-sketch", "imagenet-v2"]

    # Class index remapping for subset benchmarks
    subset_indices: Dict[str, Optional[List[int]]] = {
        "imagenet-a":      _load_imagenet_a_class_indices(),
        "imagenet-r":      _load_imagenet_r_class_indices(),
        "imagenet-sketch": None,
        "imagenet-v2":     None,
    }

    results: Dict[str, Dict[str, float]] = {}

    for bm in benchmarks:
        bm_root = os.path.join(data_root, bm)
        if not os.path.isdir(bm_root):
            print(f"[OOD Eval] Skipping '{bm}': directory not found at '{bm_root}'")
            continue

        print(f"[OOD Eval] Evaluating on {bm} ...")
        loader = _build_eval_loader(bm_root, img_size, batch_size, num_workers)
        class_indices = subset_indices.get(bm)
        top1, top5 = _compute_accuracy(model, loader, device, class_indices)
        results[bm] = {"top1": top1, "top5": top5}
        print(f"  {bm}: top-1 = {top1:.2f}%  top-5 = {top5:.2f}%")

    if results:
        mean_top1 = sum(v["top1"] for v in results.values()) / len(results)
        mean_top5 = sum(v["top5"] for v in results.values()) / len(results)
        results["mean"] = {"top1": mean_top1, "top5": mean_top5}
        print(f"[OOD Eval] Mean top-1 = {mean_top1:.2f}%  top-5 = {mean_top5:.2f}%")

    return results


# ---------------------------------------------------------------------------
# In-distribution (ImageNet-1K) evaluation
# ---------------------------------------------------------------------------

def evaluate_imagenet(
    model: nn.Module,
    imagenet_val_root: str,
    device: torch.device,
    img_size: int = 224,
    batch_size: int = 256,
    num_workers: int = 8,
) -> Dict[str, float]:
    """Evaluate on the ImageNet-1K validation set."""
    loader = _build_eval_loader(imagenet_val_root, img_size, batch_size, num_workers)
    top1, top5 = _compute_accuracy(model, loader, device)
    print(f"[ImageNet-1K] top-1 = {top1:.2f}%  top-5 = {top5:.2f}%")
    return {"top1": top1, "top5": top5}
