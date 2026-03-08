from dataclasses import dataclass
from pathlib import Path

import gradio as gr
import pytest
from PIL import Image

from depthanythingv3 import web
from depthanythingv3.camera import AUTO_EXIF


@dataclass(frozen=True)
class FakeStats:
    min_m: float = 1.0
    p10_m: float = 2.0
    median_m: float = 3.0
    p90_m: float = 4.0
    max_m: float = 5.0
    center_m: float = 3.5


@dataclass(frozen=True)
class FakeResult:
    focal_original_px: float = 100.0
    focal_processed_px: float = 120.0
    focal_source: str = "hfov 78.0 deg"
    process_res: int = 504
    device: str = "mps"
    runtime_s: float = 0.4
    processed_width: int = 504
    processed_height: int = 280
    stats: FakeStats = FakeStats()
    preview_path: str = "/tmp/preview.png"
    bundle_path: str = "/tmp/depth_artifacts.zip"


def test_web_falls_back_to_hfov_when_exif_missing(monkeypatch, tmp_path: Path):
    image_path = tmp_path / "frame.png"
    Image.new("RGB", (64, 64), color=(0, 0, 0)).save(image_path)

    calls = []

    def fake_run_metric_depth(**kwargs):
        calls.append(kwargs["focal_mode"])
        if kwargs["focal_mode"] == AUTO_EXIF:
            raise ValueError("No usable EXIF focal length found. Switch to hfov or focal_px mode.")
        return FakeResult()

    monkeypatch.setattr(web, "run_metric_depth", fake_run_metric_depth)

    preview_path, report, bundle_path = web.run_web_inference(
        image_path=str(image_path),
        focal_mode=AUTO_EXIF,
        focal_px=None,
        hfov_deg=78.0,
        process_res=504,
        vis_near_percentile=2,
        vis_far_percentile=98,
    )

    assert calls == [AUTO_EXIF, "hfov"]
    assert preview_path == "/tmp/preview.png"
    assert bundle_path == "/tmp/depth_artifacts.zip"
    assert "Auto EXIF not available" in report
    assert "fallback from Auto EXIF" in report


def test_web_surfaces_non_recoverable_error(monkeypatch):
    def fake_run_metric_depth(**kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(web, "run_metric_depth", fake_run_metric_depth)

    with pytest.raises(gr.Error, match="boom"):
        web.run_web_inference(
            image_path="/tmp/input.png",
            focal_mode=AUTO_EXIF,
            focal_px=None,
            hfov_deg=78.0,
            process_res=504,
            vis_near_percentile=2,
            vis_far_percentile=98,
        )
