# Depth Anything 3 metric-depth prototype

Local-first proof of concept for testing whether `depth-anything/DA3METRIC-LARGE` is good enough to estimate skier distance in single frames, as a step toward later skier-speed estimation.

## What this code does

This repo wraps the official Depth Anything 3 metric model in a simple local workflow:

1. load `depth-anything/DA3METRIC-LARGE`
2. get focal length from one of:
   - image EXIF
   - horizontal field of view
   - manual focal length in pixels
3. run monocular depth inference
4. convert the model output to meters with the upstream formula:

   `metric_depth_m = focal_px * net_output / 300`

5. generate:
   - color preview image
   - raw `depth_meters.npy`
   - metadata JSON
   - zip bundle for quick inspection

Current scope:

- single-image metric depth
- local Apple Silicon first
- web UI for fast visual checks
- CLI for repeatable exports
- no RunPod deployment yet
- no skier-speed estimator yet

## Local verdict

On this Apple Silicon MacBook M1, 32 GB:

- first cold inference was about `6.2s`
- steady-state inference after warmup was about `0.3-0.5s` at `process_res=504`

That is good enough to stay local for this POC. RunPod is not needed yet.

## Install

```bash
cd ~/dev/depthanythingv3
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

First run downloads `depth-anything/DA3METRIC-LARGE` from Hugging Face into the local cache.

## Run locally

### Web UI

```bash
cd ~/dev/depthanythingv3
source .venv/bin/activate
da3-metric-web
```

Open:

`http://127.0.0.1:7860`

Web workflow:

1. upload one image
2. choose focal mode
3. click `Estimate metric depth`
4. inspect preview and download bundle

Important UI behavior:

- `Auto EXIF` works best for original camera JPGs with intact metadata
- screenshots, PNGs, and video frames usually do not have usable EXIF
- if `Auto EXIF` is selected but no EXIF focal data exists, the UI falls back to the entered `Horizontal FOV`

### CLI

With EXIF-derived focal length:

```bash
cd ~/dev/depthanythingv3
source .venv/bin/activate
da3-metric-cli path/to/image.jpg --focal-mode auto_exif --output-dir outputs/example
```

With horizontal FOV:

```bash
cd ~/dev/depthanythingv3
source .venv/bin/activate
da3-metric-cli path/to/frame.png --focal-mode hfov --hfov-deg 70 --output-dir outputs/example
```

With manual focal length in pixels:

```bash
cd ~/dev/depthanythingv3
source .venv/bin/activate
da3-metric-cli path/to/frame.png --focal-mode focal_px --focal-px 1450 --output-dir outputs/example
```

CLI outputs:

- `preview.png`
- `processed_input.png`
- `depth_meters.npy`
- `metadata.json`
- `depth_artifacts.zip`

## Focal input modes

The whole prototype hinges on focal quality. Better focal in means better metric scale out.

### `auto_exif`

Best when:

- original JPG from the camera
- EXIF metadata still present
- EXIF includes `FocalLengthIn35mmFilm`

Weak when:

- screenshot
- PNG export
- video frame
- image edited by another tool that stripped metadata

### `hfov`

Best when:

- you know approximate horizontal FOV
- you are testing frames exported from video
- you know the lens mode, crop mode, or zoom level

Good starting point for experimentation:

- phone main camera: often `60-75` horizontal FOV
- zoomed phone footage: often lower
- action cameras: often much wider, sometimes `80-120+`

If the estimated distance is consistently too near or too far by a roughly constant factor, revisit the FOV first.

### `focal_px`

Best when:

- you already have real camera intrinsics
- you got focal length in pixels from another model or calibration tool
- you want the least guesswork

This is the strongest input path for precision in the current prototype.

## Using SAM 3D Body output

If another tool gives you focal length in pixels, use it here.

Example:

- SAM 3D Body output `focal_length`
- camera calibration pipeline output `fx`, `fy`
- known intrinsics from the capture device

Practical rule:

- if you have `fx` and `fy`, use their average as `focal_px`
- if the focal value came from the original image resolution, keep using the original uncropped image when possible
- avoid screenshots or post-cropped versions of the source image if you care about metric scale

## Limitations

This repo is intentionally a prototype. Current limits:

- monocular depth from a single image only
- no camera-motion compensation
- no video pipeline yet
- no skier tracking yet
- no body-part masking yet
- no confidence-calibrated metric error estimate
- absolute scale still depends heavily on focal quality
- scene domain shift can hurt quality: snow, telephoto footage, motion blur, compression artifacts, heavy crop, unusual lens distortion

Important modeling limit:

- monocular metric depth is not full geometric truth
- it is a learned estimate with a scale prior
- it can look visually plausible while still being wrong in meters

## How to make metric depth more precise

If you want the best possible scale from this code, improve inputs in this order:

1. use real focal length in pixels, not guessed FOV
2. use the original image or original exported frame, not a screenshot
3. preserve EXIF or camera metadata when possible
4. avoid post-cropping before inference
5. keep zoom/lens mode consistent across clips
6. test against a scene with at least one known distance
7. calibrate a correction factor per camera/lens setup

More concrete ideas:

- run real camera calibration and feed the resulting `fx`, `fy`
- use focal output from another model if it is already in pixel units
- keep the camera static if the later goal is skier speed from distance-over-time
- for skier distance, use a skier/body mask and average depth over the torso instead of trusting one pixel
- compare predictions against known gate spacing, piste markers, or measured scene references
- collect a few hand-measured examples and fit a per-device correction factor

## What would make this repo more useful next

Natural next steps:

- batch video frames
- optional skier/body mask integration
- per-frame subject distance extraction
- simple speed estimate from distance-over-time
- accept focal length directly from SAM 3D Body or another upstream model

## Repo structure

- `src/depthanythingv3/web.py`: Gradio UI
- `src/depthanythingv3/cli.py`: CLI entry point
- `src/depthanythingv3/engine.py`: inference pipeline and artifact export
- `src/depthanythingv3/camera.py`: focal parsing and conversions
- `src/depth_anything_3`: vendored upstream DA3 code, lightly patched for local use

## Provenance

`src/depth_anything_3` is vendored from the official ByteDance Seed repository and lightly patched for:

- lazy optional imports for export backends
- Apple/MPS-safe inference behavior
- local integration with this prototype

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
