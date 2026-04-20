"""
Data augmentation pipelines for DCA pre-training and evaluation.
"""

from __future__ import annotations
from typing import Tuple
import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


class PairedICoTransform:
    """
    Shared spatial transform for video frame pairs used by ICO pre-training.

    The same crop / flip / photometric jitter is applied to both frames so the
    supervision signal comes from natural temporal variation rather than
    artificially misaligned augmentations.
    """

    paired = True

    def __init__(
        self,
        img_size: int = 224,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        crop_scale: Tuple[float, float] = (0.8, 1.0),
        crop_ratio: Tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0),
        hflip_prob: float = 0.5,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.1,
        hue: float = 0.05,
    ):
        self.img_size = img_size
        self.mean = mean
        self.std = std
        self.crop_scale = crop_scale
        self.crop_ratio = crop_ratio
        self.hflip_prob = hflip_prob
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue

    def _sample_color_params(self):
        brightness = 1.0 + float(torch.empty(1).uniform_(-self.brightness, self.brightness))
        contrast = 1.0 + float(torch.empty(1).uniform_(-self.contrast, self.contrast))
        saturation = 1.0 + float(torch.empty(1).uniform_(-self.saturation, self.saturation))
        hue = float(torch.empty(1).uniform_(-self.hue, self.hue))
        return brightness, contrast, saturation, hue

    def _apply_color(self, image, params):
        brightness, contrast, saturation, hue = params
        image = TF.adjust_brightness(image, brightness)
        image = TF.adjust_contrast(image, contrast)
        image = TF.adjust_saturation(image, saturation)
        image = TF.adjust_hue(image, hue)
        return image

    def __call__(self, frame_t, frame_tp):
        i, j, h, w = transforms.RandomResizedCrop.get_params(
            frame_t, scale=self.crop_scale, ratio=self.crop_ratio
        )
        shared_flip = float(torch.rand(1)) < self.hflip_prob
        color_params = self._sample_color_params()

        outputs = []
        for image in (frame_t, frame_tp):
            image = TF.resized_crop(
                image, i, j, h, w,
                size=(self.img_size, self.img_size),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            )
            if shared_flip:
                image = TF.hflip(image)
            image = self._apply_color(image, color_params)
            image = TF.to_tensor(image)
            image = TF.normalize(image, mean=self.mean, std=self.std)
            outputs.append(image)
        return tuple(outputs)


# ---------------------------------------------------------------------------
# Training augmentations (applied INDEPENDENTLY to each frame of the pair)
# ---------------------------------------------------------------------------

def get_train_transforms(
    img_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float]  = (0.229, 0.224, 0.225),
) -> transforms.Compose:
    """
    Augmentation pipeline for each individual video frame.

    Mild augmentations only — we want the temporal variation between frames
    (viewpoint, lighting, occlusion) to be the primary source of spurious-
    factor variation, NOT artificial augmentations.  Aggressive augmentation
    here would corrupt the ICO signal.
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def get_ico_pair_transforms(
    img_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> PairedICoTransform:
    return PairedICoTransform(img_size=img_size, mean=mean, std=std)


def get_strong_train_transforms(
    img_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float]  = (0.229, 0.224, 0.225),
) -> transforms.Compose:
    """
    Stronger augmentations used in downstream fine-tuning (not ICO pre-training).
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1),
        transforms.RandomGrayscale(p=0.2),
        transforms.GaussianBlur(kernel_size=int(0.1 * img_size) | 1),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


# ---------------------------------------------------------------------------
# Evaluation augmentations (deterministic)
# ---------------------------------------------------------------------------

def get_eval_transforms(
    img_size: int = 224,
    crop_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float]  = (0.229, 0.224, 0.225),
) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(int(img_size * 256 / 224)),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
