"""Image validation and dual-space preprocessing matching src/utils/data_utils.py."""

from dataclasses import dataclass
import io
from pathlib import Path
import sys
from typing import Tuple

from PIL import Image, ImageOps, UnidentifiedImageError
import numpy as np
import torch

from config.settings import (
    ALLOWED_IMAGE_EXTENSIONS,
    IMG_SIZE,
    MAX_IMAGE_DIM,
    MAX_UPLOAD_BYTES,
    MIN_IMAGE_DIM,
)
from services.src_bridge import get_eval_transforms, normalize_pixel_tensor


class ImageValidationError(ValueError):
    """Raised when an uploaded file fails MRI image validation."""


@dataclass
class PreprocessedMRI:
    """Validated MRI image along with pixel-space [0, 1] and normalized tensors."""

    filename: str
    original_size: Tuple[int, int]
    original_mode: str
    preview_pil: Image.Image
    resized_pil: Image.Image
    x_pixel: torch.Tensor  # shape (1, 3, 224, 224), float32 in [0, 1]
    x_norm: torch.Tensor  # shape (1, 3, 224, 224), ImageNet-normalized on CPU


def validate_and_preprocess_bytes(raw_bytes: bytes, filename: str) -> PreprocessedMRI:
    """Validates raw uploaded image bytes and produces [0, 1] and ImageNet-normalized tensors.

    Uses the exact transform pipeline from src.utils.data_utils.get_eval_transforms:
    Resize((224, 224)) -> ToTensor() in [0, 1], then ImageNet normalization separately.
    """
    if not filename:
        raise ImageValidationError("Missing filename for uploaded image.")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported file extension '{ext}'. Please upload a PNG, JPG, or JPEG MRI scan."
        )

    if not raw_bytes:
        raise ImageValidationError("Uploaded file is empty (0 bytes).")

    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        mb = len(raw_bytes) / (1024 * 1024)
        raise ImageValidationError(
            f"Uploaded file is too large ({mb:.1f} MB). Maximum allowed size is "
            f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )

    # Pass 1: verify file integrity without keeping decoded buffer open
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img_verify:
            img_verify.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(
            f"Uploaded file is corrupted or not a valid image: {exc}"
        ) from exc

    # Pass 2: decode pixels, normalize EXIF orientation, check dimensions & variance
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            original_size = img.size
            original_mode = img.mode
            width, height = original_size

            if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}) are too small. "
                    f"Minimum dimension is {MIN_IMAGE_DIM}px."
                )
            if width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}) exceed maximum allowed "
                    f"dimension ({MAX_IMAGE_DIM}px)."
                )

            rgb_img = img.convert("RGB")
            rgb_img.load()
    except ImageValidationError:
        raise
    except Exception as exc:
        raise ImageValidationError(f"Failed to decode image pixels: {exc}") from exc

    arr = np.asarray(rgb_img, dtype=np.float32)
    if float(np.std(arr)) < 1e-3:
        raise ImageValidationError(
            "Uploaded image appears completely uniform (zero pixel variance) and cannot be used as an MRI scan."
        )

    pixel_transform, normalize_transform = get_eval_transforms()
    x_pixel_3d = pixel_transform(rgb_img)  # (3, 224, 224) in [0, 1]
    x_norm_3d = normalize_transform(x_pixel_3d.clone())

    x_pixel = x_pixel_3d.unsqueeze(0)
    x_norm = x_norm_3d.unsqueeze(0)
    resized_pil = tensor_to_pil(x_pixel)

    return PreprocessedMRI(
        filename=Path(filename).name,
        original_size=original_size,
        original_mode=original_mode,
        preview_pil=rgb_img,
        resized_pil=resized_pil,
        x_pixel=x_pixel,
        x_norm=x_norm,
    )


def apply_imagenet_normalization(x_pixel: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Normalizes a [0, 1] tensor on target device using src.utils.attack_utils."""
    return normalize_pixel_tensor(x_pixel.to(device), device)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Converts a [0, 1] tensor of shape (1, 3, H, W) or (3, H, W) to a PIL RGB Image."""
    if tensor.ndim == 4:
        tensor = tensor.squeeze(0)
    clamped = torch.clamp(tensor.detach().cpu(), 0.0, 1.0)
    arr = (clamped.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")
