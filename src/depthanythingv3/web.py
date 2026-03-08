from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import gradio as gr

from .camera import AUTO_EXIF, FOCAL_PX, HFOV
from .engine import run_metric_depth, warm_model

CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600;700&family=IBM+Plex+Mono:wght@400;600&display=swap');

:root {
  --bg: #081319;
  --panel: rgba(16, 33, 41, 0.92);
  --line: rgba(246, 199, 89, 0.22);
  --text: #f4f1e8;
  --muted: #9eb8c5;
  --accent: #f6c759;
  --accent-2: #67c4d8;
}

body, .gradio-container {
  font-family: "IBM Plex Sans", sans-serif !important;
  background:
    radial-gradient(circle at top left, rgba(103, 196, 216, 0.18), transparent 28%),
    radial-gradient(circle at top right, rgba(246, 199, 89, 0.12), transparent 24%),
    linear-gradient(180deg, #071015 0%, #081319 52%, #0b1a21 100%);
  color: var(--text);
}

#hero {
  background: linear-gradient(135deg, rgba(246, 199, 89, 0.12), rgba(103, 196, 216, 0.1));
  border: 1px solid var(--line);
  border-radius: 24px;
  padding: 20px 24px;
  box-shadow: 0 20px 60px rgba(0, 0, 0, 0.28);
}

.panel {
  background: var(--panel);
  border: 1px solid rgba(158, 184, 197, 0.16);
  border-radius: 20px;
}

.mono {
  font-family: "IBM Plex Mono", monospace !important;
}
"""


def run_web_inference(
    image_path: str,
    focal_mode: str,
    focal_px: float | None,
    hfov_deg: float | None,
    process_res: int,
    vis_near_percentile: float,
    vis_far_percentile: float,
):
    if not image_path:
        raise gr.Error("Upload an image first.")

    fallback_note = ""
    try:
        result = run_metric_depth(
            image_path=image_path,
            focal_mode=focal_mode,
            focal_px=focal_px,
            hfov_deg=hfov_deg,
            process_res=process_res,
            vis_near_percentile=vis_near_percentile,
            vis_far_percentile=vis_far_percentile,
        )
    except ValueError as exc:
        no_exif = "No usable EXIF focal length found" in str(exc)
        can_fallback_hfov = focal_mode == AUTO_EXIF and hfov_deg is not None and hfov_deg > 0
        if no_exif and can_fallback_hfov:
            result = run_metric_depth(
                image_path=image_path,
                focal_mode=HFOV,
                focal_px=focal_px,
                hfov_deg=hfov_deg,
                process_res=process_res,
                vis_near_percentile=vis_near_percentile,
                vis_far_percentile=vis_far_percentile,
            )
            result = SimpleNamespace(**vars(result))
            result.focal_source = f"{result.focal_source} fallback from Auto EXIF"
            fallback_note = (
                "> Auto EXIF not available for this image. "
                "Used the Horizontal FOV value instead.\n\n"
            )
        else:
            raise gr.Error(str(exc)) from exc

    stats = asdict(result.stats)
    report = f"""{fallback_note}
### Run

- device: `{result.device}`
- runtime: `{result.runtime_s:.2f}s`
- process_res: `{result.process_res}`
- focal source: `{result.focal_source}`
- focal processed px: `{result.focal_processed_px:.1f}`

### Depth stats

- center: `{stats["center_m"]:.2f} m`
- median: `{stats["median_m"]:.2f} m`
- p10: `{stats["p10_m"]:.2f} m`
- p90: `{stats["p90_m"]:.2f} m`
- min/max: `{stats["min_m"]:.2f} m` / `{stats["max_m"]:.2f} m`
"""

    return result.preview_path, report, result.bundle_path


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Depth Anything 3 Metric Prototype") as demo:
        with gr.Column(elem_id="hero"):
            gr.Markdown(
                """
# Depth Anything 3 Metric Prototype

Quick local test for `DA3METRIC-LARGE`: upload one image, supply focal info, inspect a meter-scaled depth map.
"""
            )

        with gr.Row():
            with gr.Column(elem_classes=["panel"], scale=5):
                image = gr.Image(
                    type="filepath",
                    label="Input image",
                    sources=["upload"],
                    height=420,
                )
                focal_mode = gr.Radio(
                    choices=[
                        ("Auto EXIF", AUTO_EXIF),
                        ("Horizontal FOV", HFOV),
                        ("Manual focal px", FOCAL_PX),
                    ],
                    value=AUTO_EXIF,
                    label="Focal mode",
                )
                gr.Markdown(
                    "Original camera JPGs may work with `Auto EXIF`. "
                    "Screenshots, PNGs, and video frames usually need `Horizontal FOV` or `Manual focal px`."
                )
                focal_px = gr.Number(value=None, label="Focal length in pixels")
                hfov_deg = gr.Number(value=78.0, label="Horizontal FOV in degrees")
                process_res = gr.Slider(336, 756, value=504, step=28, label="Process resolution")
                vis_near = gr.Slider(0, 20, value=2, step=1, label="Visual near percentile")
                vis_far = gr.Slider(80, 100, value=98, step=1, label="Visual far percentile")
                run_button = gr.Button("Estimate metric depth", variant="primary")

            with gr.Column(elem_classes=["panel"], scale=6):
                preview = gr.Image(label="Preview", height=420)
                report = gr.Markdown(elem_classes=["mono"])
                bundle = gr.File(label="Artifacts zip")

        run_button.click(
            fn=run_web_inference,
            inputs=[
                image,
                focal_mode,
                focal_px,
                hfov_deg,
                process_res,
                vis_near,
                vis_far,
            ],
            outputs=[preview, report, bundle],
        )

    return demo


def main() -> None:
    warm_model()
    demo = build_demo()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        css=CSS,
        footer_links=[],
    )


if __name__ == "__main__":
    main()
