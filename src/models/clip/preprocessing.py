"""CLIP-compatible image transforms with explicit train/eval behavior."""
from PIL import Image
import numpy as np

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

def preprocess_image(image, size=224, training=False):
    """Return a normalized RGB CHW float32 NumPy array.

    Training defaults to the deterministic resize/crop pipeline. Random
    augmentation is intentionally left to the project dataset implementation.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL.Image.Image")
    image = image.convert("RGB")
    width, height = image.size
    scale = size / min(width, height)
    resized = image.resize((round(width * scale), round(height * scale)), Image.Resampling.BICUBIC)
    left = (resized.width - size) // 2
    top = (resized.height - size) // 2
    image = resized.crop((left, top, left + size, top + size))
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.asarray(CLIP_MEAN, dtype=np.float32)) / np.asarray(CLIP_STD, dtype=np.float32)
    return array.transpose(2, 0, 1)
