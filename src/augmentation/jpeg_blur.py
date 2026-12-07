"""Label-independent, reproducible CNNSpot-inspired perturbations.

Pillow JPEG and SciPy Gaussian filtering are explicitly recorded; this is an
adaptation of CNNSpot, not a claim of reproducing its ProGAN experiment.
"""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import random

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter


def sample_seed(seed, epoch, sample_id, stream):
    key = f"{seed}|{epoch}|{sample_id}|{stream}".encode("utf-8")
    return int.from_bytes(sha256(key).digest()[:8], "big")


def corrupt(image, jpeg_quality=None, blur_sigma=None):
    """Blur then JPEG, both on RGB; sigma is measured in current image pixels."""
    image = image.convert("RGB")
    if blur_sigma is not None:
        if not np.isfinite(blur_sigma) or blur_sigma < 0:
            raise ValueError("blur_sigma must be finite and nonnegative")
        # No mixing across colour channels. Float filtering avoids uint8 truncation.
        array = gaussian_filter(np.asarray(image, dtype=np.float32),
                                sigma=(blur_sigma, blur_sigma, 0), mode="reflect")
        image = Image.fromarray(np.rint(array).clip(0, 255).astype(np.uint8))
    if jpeg_quality is not None:
        if not isinstance(jpeg_quality, (int, np.integer)) or not 1 <= jpeg_quality <= 100:
            raise ValueError("JPEG quality must be an integer in [1, 100]")
        with BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=int(jpeg_quality), subsampling=2)
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                image = decoded.convert("RGB").copy()
    return image


@dataclass(frozen=True)
class ControlledJPEGBlur:
    jpeg_probability: float = 0.5
    blur_probability: float = 0.5
    jpeg_quality_min: int = 30
    jpeg_quality_max: int = 100
    blur_sigma_min: float = 0.0
    blur_sigma_max: float = 3.0

    def __post_init__(self):
        if not (0 <= self.jpeg_probability <= 1 and 0 <= self.blur_probability <= 1):
            raise ValueError("augmentation probabilities must be in [0, 1]")
        if not (1 <= self.jpeg_quality_min <= self.jpeg_quality_max <= 100):
            raise ValueError("invalid JPEG quality interval")
        if not (0 <= self.blur_sigma_min <= self.blur_sigma_max < float("inf")):
            raise ValueError("invalid Gaussian sigma interval")

    def __call__(self, image, rng):
        # Independent Bernoulli draws, identical policy for REAL and FAKE.
        sigma = (rng.uniform(self.blur_sigma_min, self.blur_sigma_max)
                 if rng.random() < self.blur_probability else None)
        quality = (rng.randint(self.jpeg_quality_min, self.jpeg_quality_max)
                   if rng.random() < self.jpeg_probability else None)
        return corrupt(image, quality, sigma)


def preprocess(image, resize_short=256, crop_size=224, hflip=False,
               geometry_seed=0, augmentation=None, augmentation_seed=0,
               condition=None, corruption_stage="resized"):
    """Raw RGB -> optional native corruption -> resize -> corruption -> crop -> CHW.

    Geometry and perturbation have independent random streams, so F05's extra
    random draws never alter F04/F05's common flip, shuffle, or crop.
    """
    if not 0 < crop_size <= resize_short:
        raise ValueError("require 0 < crop_size <= resize_short")
    if corruption_stage not in ("native", "resized"):
        raise ValueError("corruption_stage must be native or resized")
    if augmentation is not None and condition is not None:
        raise ValueError("training augmentation and fixed test corruption are exclusive")
    image = ImageOps.exif_transpose(image).convert("RGB")

    def perturb(im):
        if augmentation is not None:
            return augmentation(im, random.Random(augmentation_seed))
        if condition is not None:
            return corrupt(im, condition.get("jpeg_quality"), condition.get("blur_sigma"))
        return im

    if corruption_stage == "native":
        image = perturb(image)
    width, height = image.size
    # Matches the data team's 32 -> 256 bicubic -> centre 224 pipeline.
    size = (resize_short, int(resize_short * height / width)) if width <= height else (
        int(resize_short * width / height), resize_short)
    image = image.resize(size, Image.Resampling.BICUBIC)
    if corruption_stage == "resized":
        image = perturb(image)
    left, top = round((image.width - crop_size) / 2), round((image.height - crop_size) / 2)
    image = image.crop((left, top, left + crop_size, top + crop_size))
    if hflip and random.Random(geometry_seed).random() < 0.5:
        image = ImageOps.mirror(image)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32)
    return np.ascontiguousarray(array.transpose(2, 0, 1))

