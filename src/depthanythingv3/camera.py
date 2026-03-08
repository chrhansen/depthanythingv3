from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any
from PIL import ExifTags, Image

AUTO_EXIF = "auto_exif"
HFOV = "hfov"
FOCAL_PX = "focal_px"


@dataclass(frozen=True)
class FocalEstimate:
    focal_px: float
    source: str


def focal_px_from_hfov(width_px: int, hfov_deg: float) -> float:
    if width_px <= 0:
        raise ValueError("Image width must be positive.")
    if not 1.0 < hfov_deg < 179.0:
        raise ValueError("Horizontal FOV must be between 1 and 179 degrees.")
    return width_px / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))


def focal_px_from_35mm_equivalent(width_px: int, focal_35mm_mm: float) -> float:
    if width_px <= 0:
        raise ValueError("Image width must be positive.")
    if focal_35mm_mm <= 0:
        raise ValueError("35mm-equivalent focal length must be positive.")
    return width_px * focal_35mm_mm / 36.0


def resolve_focal_px(
    image: Image.Image,
    mode: str,
    manual_focal_px: float | None = None,
    hfov_deg: float | None = None,
) -> FocalEstimate:
    width_px, _ = image.size

    if mode == FOCAL_PX:
        if manual_focal_px is None or manual_focal_px <= 0:
            raise ValueError("Set a positive focal length in pixels.")
        return FocalEstimate(float(manual_focal_px), "manual focal_px")

    if mode == HFOV:
        if hfov_deg is None:
            raise ValueError("Set a horizontal FOV in degrees.")
        return FocalEstimate(focal_px_from_hfov(width_px, hfov_deg), f"hfov {hfov_deg:.1f} deg")

    if mode == AUTO_EXIF:
        estimate = extract_focal_px_from_exif(image)
        if estimate is None:
            raise ValueError(
                "No usable EXIF focal length found. Switch to hfov or focal_px mode."
            )
        return estimate

    raise ValueError(f"Unsupported focal mode: {mode}")


def extract_focal_px_from_exif(image: Image.Image) -> FocalEstimate | None:
    exif = image.getexif()
    if not exif:
        return None

    tags = {ExifTags.TAGS.get(tag_id, tag_id): value for tag_id, value in exif.items()}
    focal_35mm = _coerce_exif_number(tags.get("FocalLengthIn35mmFilm"))
    if focal_35mm is not None and focal_35mm > 0:
        focal_px = focal_px_from_35mm_equivalent(image.size[0], focal_35mm)
        return FocalEstimate(focal_px, f"EXIF 35mm equiv {focal_35mm:.1f} mm")

    return None


def _coerce_exif_number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        denominator = float(value.denominator)
        if denominator == 0:
            return None
        return float(value.numerator) / denominator
    if isinstance(value, tuple) and len(value) == 2:
        numerator, denominator = value
        denominator = float(denominator)
        if denominator == 0:
            return None
        return float(numerator) / denominator
    return None
