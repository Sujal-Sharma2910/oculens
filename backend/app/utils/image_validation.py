"""Strict in-memory image validation & safe PNG encoding utilities."""

from __future__ import annotations

import base64
import hashlib
import io
from dataclasses import dataclass
from typing import Optional, Set

import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED_CONTENT_TYPES: Set[str] = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/tiff",
    "image/bmp",
    "image/webp",
}

ALLOWED_PIL_FORMATS: Set[str] = {"JPEG", "PNG", "TIFF", "BMP", "WEBP"}


class ImageValidationError(ValueError):
    """Raised when an uploaded payload fails MIME, size, integrity, or dimension validation."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ValidatedImage:
    rgb: np.ndarray
    width: int
    height: int
    image_format: str
    size_bytes: int
    sha256: str


def validate_and_decode_image(
    raw_bytes: bytes,
    content_type: Optional[str] = None,
    max_bytes: int = 15 * 1024 * 1024,
    min_dim: int = 64,
    max_dim: int = 8192,
    max_pixels: int = 40_000_000,
) -> ValidatedImage:
    """Validate uploaded bytes strictly in memory; never touches filesystem paths."""
    if not raw_bytes:
        raise ImageValidationError("Uploaded file is empty.", status_code=400)

    if len(raw_bytes) > max_bytes:
        mb = round(max_bytes / (1024 * 1024), 1)
        raise ImageValidationError(
            f"Uploaded file exceeds maximum allowed size ({mb} MB).",
            status_code=413,
        )

    if content_type:
        ct = content_type.split(";", 1)[0].strip().lower()
        if ct and ct != "application/octet-stream" and ct not in ALLOWED_CONTENT_TYPES:
            raise ImageValidationError(
                f"Unsupported media type '{ct}'. Allowed: JPEG, PNG, TIFF, BMP, WEBP.",
                status_code=415,
            )

    old_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            fmt = (im.format or "").upper()
            if fmt not in ALLOWED_PIL_FORMATS:
                raise ImageValidationError(
                    f"Unsupported or unrecognized image format '{fmt or 'unknown'}'.",
                    status_code=415,
                )
            width, height = im.size
            if width < min_dim or height < min_dim:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}) are below minimum {min_dim}x{min_dim}.",
                    status_code=400,
                )
            if width > max_dim or height > max_dim:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}) exceed maximum {max_dim}x{max_dim}.",
                    status_code=400,
                )
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise ImageValidationError(f"Invalid or corrupted image payload: {exc}", status_code=400) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = old_max

    digest = hashlib.sha256(raw_bytes).hexdigest()
    return ValidatedImage(
        rgb=rgb,
        width=width,
        height=height,
        image_format=fmt,
        size_bytes=len(raw_bytes),
        sha256=digest,
    )


def encode_rgb_png_base64(rgb_uint8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb_uint8.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
