from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if TYPE_CHECKING:
    from .engine import DepthStats

BACKGROUND = "#101820"
PANEL = "#17262f"
TEXT = "#f4f1e8"
MUTED = "#9cb3bf"
ACCENT = "#f6c759"


def build_preview_panel(
    original: Image.Image,
    depth_m: np.ndarray,
    output_path: str | Path,
    stats: DepthStats,
    device: str,
    runtime_s: float,
    focal_source: str,
    focal_processed_px: float,
    near_percentile: float,
    far_percentile: float,
) -> None:
    original_rgb = original.convert("RGB")
    depth_vis, near_m, far_m = colorize_depth(depth_m, near_percentile, far_percentile)
    depth_image = Image.fromarray(depth_vis)

    width, height = original_rgb.size
    footer_height = 120
    panel = Image.new("RGB", (width * 2, height + footer_height), BACKGROUND)
    panel.paste(original_rgb, (0, 0))
    panel.paste(depth_image, (width, 0))

    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default()

    draw.rectangle((0, height, panel.size[0], panel.size[1]), fill=PANEL)
    draw.text((20, 16), "INPUT", font=font, fill=MUTED)
    draw.text((width + 20, 16), "METRIC DEPTH", font=font, fill=MUTED)
    draw.text((20, height + 18), f"device {device}   runtime {runtime_s:.2f}s", font=font, fill=TEXT)
    draw.text(
        (20, height + 40),
        f"focal {focal_processed_px:.1f}px   source {focal_source}",
        font=font,
        fill=TEXT,
    )
    draw.text(
        (20, height + 62),
        (
            f"center {stats.center_m:.2f}m   median {stats.median_m:.2f}m   "
            f"p10 {stats.p10_m:.2f}m   p90 {stats.p90_m:.2f}m"
        ),
        font=font,
        fill=TEXT,
    )
    draw.text(
        (20, height + 84),
        f"vis range {near_m:.2f}m to {far_m:.2f}m",
        font=font,
        fill=ACCENT,
    )

    bar_left = width + 20
    bar_top = height + 78
    bar_width = width - 40
    bar_height = 18
    gradient = make_gradient_bar(bar_width, bar_height)
    panel.paste(gradient, (bar_left, bar_top))
    draw.rectangle(
        (bar_left, bar_top, bar_left + bar_width, bar_top + bar_height),
        outline=MUTED,
        width=1,
    )
    draw.text((bar_left, bar_top - 18), f"{near_m:.2f}m", font=font, fill=TEXT)
    draw.text((bar_left + bar_width - 42, bar_top - 18), f"{far_m:.2f}m", font=font, fill=TEXT)

    panel.save(output_path)


def colorize_depth(
    depth_m: np.ndarray,
    near_percentile: float,
    far_percentile: float,
) -> tuple[np.ndarray, float, float]:
    valid_mask = np.isfinite(depth_m) & (depth_m > 0)
    if not np.any(valid_mask):
        raise ValueError("No finite metric depth values available for visualization.")

    valid_depth = depth_m[valid_mask]
    near_m = float(np.nanpercentile(valid_depth, near_percentile))
    far_m = float(np.nanpercentile(valid_depth, far_percentile))
    if far_m <= near_m:
        far_m = near_m + 1e-3

    normalized = (depth_m - near_m) / (far_m - near_m)
    normalized = np.clip(normalized, 0.0, 1.0)
    normalized[~valid_mask] = 1.0
    grayscale = (255.0 * (1.0 - normalized)).astype(np.uint8)
    depth_bgr = cv2.applyColorMap(grayscale, cv2.COLORMAP_TURBO)
    depth_rgb = cv2.cvtColor(depth_bgr, cv2.COLOR_BGR2RGB)
    depth_rgb[~valid_mask] = (16, 24, 32)
    return depth_rgb, near_m, far_m


def make_gradient_bar(width: int, height: int) -> Image.Image:
    gradient = np.linspace(255, 0, width, dtype=np.uint8)[None, :]
    gradient = np.repeat(gradient, height, axis=0)
    bar_bgr = cv2.applyColorMap(gradient, cv2.COLORMAP_TURBO)
    bar_rgb = cv2.cvtColor(bar_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(bar_rgb)
