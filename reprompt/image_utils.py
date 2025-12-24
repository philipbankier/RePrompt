from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from typing import Tuple

from PIL import Image


VALID_EXTS = (".jpg", ".jpeg", ".png", ".webp")


@dataclass
class EncodedImage:
    b64: str
    width: int
    height: int


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resize_and_encode_base64(path: str, max_side: int = 1024, quality: int = 90) -> EncodedImage:
    """Open an image, convert to RGB, downscale longest side to `max_side`,
    and return base64-encoded JPEG along with final dimensions.
    """
    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buffered = io.BytesIO()
        img.save(buffered, format="JPEG", quality=quality)
        import base64

        b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        w2, h2 = img.size
        return EncodedImage(b64=b64, width=w2, height=h2)


def sha256_bytes(data: bytes) -> str:
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


def resize_and_encode_base64_from_bytes(data: bytes, max_side: int = 1024, quality: int = 90) -> EncodedImage:
    """Same as resize_and_encode_base64 but from raw bytes."""
    with Image.open(io.BytesIO(data)) as img:
        img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buffered = io.BytesIO()
        img.save(buffered, format="JPEG", quality=quality)
        import base64

        b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        w2, h2 = img.size
        return EncodedImage(b64=b64, width=w2, height=h2)


def smart_bucket(width: int, height: int) -> Tuple[int, int, str]:
    """Map aspect to a small set of sizes useful for downstream generators.

    Returns: (bucket_width, bucket_height, label)
    """
    ratio = width / max(1, height)
    if ratio > 1.3:
        return 1152, 896, "landscape"
    elif ratio < 0.8:
        return 832, 1216, "portrait"
    elif ratio < 0.9:
        return 896, 1152, "portrait"
    return 1024, 1024, "square"
