"""
Visualisation script for DCA-ViT.

Produces:
  1. Attention heatmaps from a chosen transformer layer
  2. Causal gate heatmap + histogram
  3. PCA plots of causal vs. spurious features
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from typing import List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.dca_vit import DCAViT, build_dca_vit


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="vit_base_patch16_224")
    parser.add_argument("--image_paths", type=str, nargs="+", default=None)
    parser.add_argument("--imagenet_val", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="./figures")
    parser.add_argument("--num_images", type=int, default=8)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--layer_idx", type=int, default=-1)
    parser.add_argument("--pca_samples", type=int, default=256)
    parser.add_argument("--pca_batch_size", type=int, default=64)
    return parser.parse_args()


@torch.no_grad()
def get_attention_maps(model: DCAViT, images: torch.Tensor, layer_idx: int = -1) -> torch.Tensor:
    model.eval()
    device = next(model.parameters()).device
    images = images.to(device)

    x = model._prepare_tokens(images)
    blocks = list(model.blocks)
    target_block = blocks[layer_idx]

    for block in blocks:
        if block is target_block:
            normed = block.norm1(x)
            result = block.attn(normed, return_attn=True)
            attn_out, attn_weights = result[0], result[1]
            x = x + block.drop_path(attn_out)
            x = x + block.drop_path(block.mlp(block.norm2(x)))
            return attn_weights
        x = block(x)

    raise ValueError(f"Layer {layer_idx} not found")


def visualise_attention(
    model: DCAViT,
    image_paths: List[str],
    output_dir: str,
    img_size: int = 224,
    patch_size: int = 16,
    layer_idx: int = -1,
):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[visualize] matplotlib not found. Install: pip install matplotlib")
        return

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    n = min(len(image_paths), 4)
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for idx, path in enumerate(image_paths[:n]):
        image = Image.open(path).convert("RGB")
        tensor = transform(image).unsqueeze(0)
        attn = get_attention_maps(model, tensor, layer_idx=layer_idx)
        cls_attn = attn[0, :, 0, 1:].mean(0)

        n_patches = img_size // patch_size
        heatmap = cls_attn.reshape(n_patches, n_patches).cpu().numpy()
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        heatmap = np.array(Image.fromarray((heatmap * 255).astype(np.uint8)).resize((img_size, img_size)))

        orig = np.array(image.resize((img_size, img_size)))
        axes[idx, 0].imshow(orig)
        axes[idx, 0].set_title("Original", fontsize=10)
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(orig)
        axes[idx, 1].imshow(heatmap, alpha=0.5, cmap="jet")
        axes[idx, 1].set_title("DCA Attention", fontsize=10)
        axes[idx, 1].axis("off")

        axes[idx, 2].imshow(heatmap, cmap="jet")
        axes[idx, 2].set_title("Attention Map", fontsize=10)
        axes[idx, 2].axis("off")

    plt.tight_layout()
    out_path = os.path.join(output_dir, "attention_maps.pdf")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"[visualize] Saved attention map figure to '{out_path}'")
    plt.close()


def visualise_causal_gates(model: DCAViT, output_dir: str):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[visualize] matplotlib not found.")
        return

    gates = model.get_causal_gates().cpu().numpy()
    valid_gates = gates[~np.isnan(gates)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    im = axes[0].imshow(gates, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    axes[0].set_xlabel("Feature dimension")
    axes[0].set_ylabel("Transformer layer")
    axes[0].set_title("Causal gate values")
    plt.colorbar(im, ax=axes[0])

    axes[1].hist(valid_gates, bins=50, color="steelblue", edgecolor="white")
    axes[1].axvline(x=0.5, color="red", linestyle="--", label="threshold=0.5")
    axes[1].set_xlabel("Gate value")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"Gate distribution ({(valid_gates > 0.5).mean() * 100:.1f}% causal dims)")
    axes[1].legend()

    plt.tight_layout()
    out_path = os.path.join(output_dir, "causal_gates.pdf")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"[visualize] Saved gate histogram to '{out_path}'")
    plt.close()


def _sample_imagenet_subset(imagenet_val: str, transform, n_samples: int):
    dataset = datasets.ImageFolder(imagenet_val, transform=transform)
    n_samples = min(len(dataset), n_samples)
    indices = random.sample(range(len(dataset)), n_samples)
    return Subset(dataset, indices)


@torch.no_grad()
def collect_last_layer_subspaces(model: DCAViT, loader: DataLoader, device: torch.device):
    causal_features = []
    spurious_features = []
    labels = []

    for images, batch_labels in loader:
        images = images.to(device)
        _logits, all_f_c, all_f_s = model(images, return_subspaces=True)
        last_f_c = all_f_c[-1][:, 0].cpu()
        last_f_s = all_f_s[-1][:, 0].cpu()
        causal_features.append(last_f_c)
        spurious_features.append(last_f_s)
        labels.append(batch_labels.cpu())

    return (
        torch.cat(causal_features, dim=0),
        torch.cat(spurious_features, dim=0),
        torch.cat(labels, dim=0),
    )


def _pca_2d(features: torch.Tensor) -> np.ndarray:
    centered = features - features.mean(dim=0, keepdim=True)
    components = torch.pca_lowrank(centered, q=2)[2][:, :2]
    return (centered @ components).cpu().numpy()


def visualise_subspace_pca(
    model: DCAViT,
    imagenet_val: str,
    output_dir: str,
    img_size: int = 224,
    n_samples: int = 256,
    batch_size: int = 64,
):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[visualize] matplotlib not found.")
        return

    if imagenet_val is None or not os.path.isdir(imagenet_val):
        print("[visualize] Skipping PCA: provide --imagenet_val to sample labeled images.")
        return

    device = next(model.parameters()).device
    transform = transforms.Compose([
        transforms.Resize(int(img_size * 256 / 224)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    subset = _sample_imagenet_subset(imagenet_val, transform, n_samples)
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
    )

    causal_features, spurious_features, labels = collect_last_layer_subspaces(model, loader, device)
    causal_2d = _pca_2d(causal_features)
    spurious_2d = _pca_2d(spurious_features)
    labels_np = labels.numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(causal_2d[:, 0], causal_2d[:, 1], c=labels_np, s=12, cmap="tab20", alpha=0.8)
    axes[0].set_title("Causal subspace PCA")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")

    axes[1].scatter(spurious_2d[:, 0], spurious_2d[:, 1], c=labels_np, s=12, cmap="tab20", alpha=0.8)
    axes[1].set_title("Spurious subspace PCA")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")

    plt.tight_layout()
    out_path = os.path.join(output_dir, "subspace_pca.pdf")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"[visualize] Saved PCA figure to '{out_path}'")
    plt.close()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_dca_vit(args.model_name, num_classes=1000, collect_subspaces=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint.get("model", checkpoint), strict=False)
    model = model.to(device).eval()

    image_paths = args.image_paths or []
    if not image_paths and args.imagenet_val:
        all_images = list(datasets.ImageFolder(args.imagenet_val).samples)
        image_paths = [sample[0] for sample in random.sample(all_images, min(args.num_images, len(all_images)))]

    if image_paths:
        visualise_attention(
            model=model,
            image_paths=image_paths,
            output_dir=args.output_dir,
            img_size=args.img_size,
            patch_size=model.patch_embed.patch_size,
            layer_idx=args.layer_idx,
        )

    visualise_causal_gates(model, args.output_dir)
    visualise_subspace_pca(
        model=model,
        imagenet_val=args.imagenet_val,
        output_dir=args.output_dir,
        img_size=args.img_size,
        n_samples=args.pca_samples,
        batch_size=args.pca_batch_size,
    )


if __name__ == "__main__":
    main()
