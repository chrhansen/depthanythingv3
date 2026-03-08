from __future__ import annotations

import json
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from depth_anything_3.api import DepthAnything3

from .camera import FocalEstimate, resolve_focal_px
from .visualization import build_preview_panel

MODEL_ID = "depth-anything/DA3METRIC-LARGE"


@dataclass(frozen=True)
class DepthStats:
    min_m: float
    p10_m: float
    median_m: float
    p90_m: float
    max_m: float
    center_m: float


@dataclass(frozen=True)
class MetricDepthResult:
    focal_original_px: float
    focal_processed_px: float
    focal_source: str
    process_res: int
    device: str
    runtime_s: float
    processed_width: int
    processed_height: int
    stats: DepthStats
    preview_path: str
    bundle_path: str


def run_metric_depth(
    image_path: str | Path,
    focal_mode: str,
    focal_px: float | None = None,
    hfov_deg: float | None = None,
    process_res: int = 504,
    vis_near_percentile: float = 2.0,
    vis_far_percentile: float = 98.0,
) -> MetricDepthResult:
    with Image.open(image_path) as source_image:
        focal_estimate = resolve_focal_px(
            image=source_image,
            mode=focal_mode,
            manual_focal_px=focal_px,
            hfov_deg=hfov_deg,
        )
        image = source_image.convert("RGB")
    device = pick_device()
    model = load_model(device.type)

    started_at = time.perf_counter()
    prediction = model.inference([image], process_res=process_res)
    runtime_s = time.perf_counter() - started_at

    processed_image = Image.fromarray(prediction.processed_images[0])
    depth_net = prediction.depth[0].astype(np.float32)
    sky_mask = prediction.sky[0] if prediction.sky is not None else None

    focal_processed_px = scale_focal_to_processed_image(
        original_size=image.size,
        processed_size=processed_image.size,
        focal_original_px=focal_estimate.focal_px,
    )
    depth_m = depth_net * (focal_processed_px / 300.0)
    if sky_mask is not None:
        depth_m = depth_m.copy()
        depth_m[sky_mask] = np.nan

    stats = summarize_depth(depth_m)

    artifact_dir = Path(tempfile.mkdtemp(prefix="da3metric-"))
    preview_path = artifact_dir / "preview.png"
    bundle_path = artifact_dir / "depth_artifacts.zip"
    metadata_path = artifact_dir / "metadata.json"
    depth_path = artifact_dir / "depth_meters.npy"
    processed_input_path = artifact_dir / "processed_input.png"

    build_preview_panel(
        original=processed_image,
        depth_m=depth_m,
        output_path=preview_path,
        stats=stats,
        device=device.type,
        runtime_s=runtime_s,
        focal_source=focal_estimate.source,
        focal_processed_px=focal_processed_px,
        near_percentile=vis_near_percentile,
        far_percentile=vis_far_percentile,
    )
    processed_image.save(processed_input_path)
    np.save(depth_path, depth_m)

    metadata = {
        "model_id": MODEL_ID,
        "device": device.type,
        "runtime_s": runtime_s,
        "process_res": process_res,
        "focal_original_px": focal_estimate.focal_px,
        "focal_processed_px": focal_processed_px,
        "focal_source": focal_estimate.source,
        "processed_size": {
            "width": processed_image.size[0],
            "height": processed_image.size[1],
        },
        "stats": asdict(stats),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))

    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(preview_path, arcname="preview.png")
        archive.write(processed_input_path, arcname="processed_input.png")
        archive.write(depth_path, arcname="depth_meters.npy")
        archive.write(metadata_path, arcname="metadata.json")

    return MetricDepthResult(
        focal_original_px=focal_estimate.focal_px,
        focal_processed_px=focal_processed_px,
        focal_source=focal_estimate.source,
        process_res=process_res,
        device=device.type,
        runtime_s=runtime_s,
        processed_width=processed_image.size[0],
        processed_height=processed_image.size[1],
        stats=stats,
        preview_path=str(preview_path),
        bundle_path=str(bundle_path),
    )


def scale_focal_to_processed_image(
    original_size: tuple[int, int],
    processed_size: tuple[int, int],
    focal_original_px: float,
) -> float:
    original_width, original_height = original_size
    processed_width, processed_height = processed_size
    scale_x = processed_width / original_width
    scale_y = processed_height / original_height
    mean_scale = 0.5 * (scale_x + scale_y)
    return focal_original_px * mean_scale


def summarize_depth(depth_m: np.ndarray) -> DepthStats:
    valid_mask = np.isfinite(depth_m) & (depth_m > 0)
    if not np.any(valid_mask):
        raise ValueError("Model output did not contain any positive finite depth values.")

    valid_depth = depth_m[valid_mask]
    center_y = depth_m.shape[0] // 2
    center_x = depth_m.shape[1] // 2
    center_value = depth_m[center_y, center_x]
    if not np.isfinite(center_value) or center_value <= 0:
        center_value = float(np.nanmedian(valid_depth))

    return DepthStats(
        min_m=float(np.nanmin(valid_depth)),
        p10_m=float(np.nanpercentile(valid_depth, 10)),
        median_m=float(np.nanmedian(valid_depth)),
        p90_m=float(np.nanpercentile(valid_depth, 90)),
        max_m=float(np.nanmax(valid_depth)),
        center_m=float(center_value),
    )


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@lru_cache(maxsize=1)
def load_model(device_type: str) -> DepthAnything3:
    model = DepthAnything3.from_pretrained(MODEL_ID)
    model = model.to(torch.device(device_type))
    model.eval()
    return model


@lru_cache(maxsize=1)
def warm_model(device_type: str | None = None) -> None:
    resolved_device = device_type or pick_device().type
    model = load_model(resolved_device)
    warmup_image = Image.new("RGB", (448, 448), color=(127, 127, 127))
    model.inference([warmup_image], process_res=336)
