from __future__ import annotations

import json
import zipfile
from dataclasses import asdict
from pathlib import Path

import typer

from .camera import AUTO_EXIF, FOCAL_PX, HFOV
from .engine import run_metric_depth

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def main(
    image_path: Path,
    output_dir: Path = typer.Option(..., dir_okay=True, file_okay=False),
    focal_mode: str = typer.Option(AUTO_EXIF),
    focal_px: float | None = typer.Option(None),
    hfov_deg: float | None = typer.Option(None),
    process_res: int = typer.Option(504),
    vis_near_percentile: float = typer.Option(2.0),
    vis_far_percentile: float = typer.Option(98.0),
) -> None:
    if focal_mode not in {AUTO_EXIF, HFOV, FOCAL_PX}:
        raise typer.BadParameter("focal_mode must be auto_exif, hfov, or focal_px.")
    if not image_path.exists():
        raise typer.BadParameter(f"Image not found: {image_path}")

    result = run_metric_depth(
        image_path=image_path,
        focal_mode=focal_mode,
        focal_px=focal_px,
        hfov_deg=hfov_deg,
        process_res=process_res,
        vis_near_percentile=vis_near_percentile,
        vis_far_percentile=vis_far_percentile,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    preview_target = output_dir / "preview.png"
    bundle_target = output_dir / "depth_artifacts.zip"

    Path(result.preview_path).replace(preview_target)
    Path(result.bundle_path).replace(bundle_target)

    with zipfile.ZipFile(bundle_target) as archive:
        archive.extract("metadata.json", output_dir)
        archive.extract("processed_input.png", output_dir)
        archive.extract("depth_meters.npy", output_dir)

    typer.echo(
        json.dumps(
            {
                "preview": str(preview_target),
                "bundle": str(bundle_target),
                "metadata": str(output_dir / "metadata.json"),
                "processed_input": str(output_dir / "processed_input.png"),
                "depth_meters": str(output_dir / "depth_meters.npy"),
                "focal_processed_px": result.focal_processed_px,
                "runtime_s": result.runtime_s,
                "device": result.device,
                "stats": asdict(result.stats),
            },
            indent=2,
        )
    )


def run() -> None:
    app()


if __name__ == "__main__":
    run()
