# Weatherplate

Weatherplate is a generative art system for a color e-ink display connected to a Raspberry Pi Zero 2 W. Our project creates a daily "Lowcountry Atmospheric Plate": a restrained, vintage weather-atlas artwork based on local weather, astronomy, season, and later tide data.

This is an art frame, not a dashboard. The completed plate should feel like a printed scientific plate, field guide, weather atlas, or muted risograph print.

## Architecture

Weatherplate now assumes a two-machine workflow:

1. A GPU-capable generator machine creates painterly base artwork with ComfyUI.
2. The generated image and manifest are transferred to the Raspberry Pi, typically by SCP.
3. Weatherplate on the Pi validates the incoming artwork, promotes it into the current art slot, composites weather information around it, and later will send the final plate to the color e-ink display.

This repository currently implements only the Pi-side ingestion and composition. It does not implement ComfyUI automation, SCP transfer, live weather APIs, or a hardware display driver yet.

Generated artwork is treated as the main image only. Factual text such as dates, weather values, plate number, moon phase, and wind direction is rendered by Weatherplate outside the generated artwork in the metadata rail and title band.

## Render Modes

- `composite`: the intended high-quality path. It uses `art/current/base-art.png` or a supplied `--base-image`, crops it into the main art panel, preserves the base artwork by default, adds optional subtle paper texture, and overlays sparse weather lines.
- `procedural`: a lightweight Pillow-only fallback that creates a fully local scene when no valid base artwork is available.

If composite mode cannot find a valid current image, Weatherplate tries the most recent valid image in `art/archive/`. If no archive image is usable, it logs the fallback and renders procedural mode. It should never produce an empty image.

The Weatherplate palette controls decorative plate elements: borders, title band, metadata rail, typography, compass, moon graphic, optional weather lines, and paper background. Normal composite rendering does not quantize or replace colors inside the supplied artwork. Exact color e-ink palette quantization belongs in a later display-driver or export stage.

## Art Lifecycle

Directory conventions:

- `art/inbox/`: incoming files from the generator machine.
- `art/current/`: accepted current artwork and manifest.
- `art/archive/`: replaced current artwork and manifests.
- `output/archive/`: reserved for future completed-plate archival.

Incoming files use the `.next` names:

```text
art/inbox/base-art.next.png
art/inbox/manifest.next.json
```

Accepted files are promoted atomically to:

```text
art/current/base-art.png
art/current/manifest.json
```

Replaced current files are archived with timestamped names under `art/archive/`.

## Ingest Artwork

```bash
python -m weatherplate ingest \
  --image art/inbox/base-art.next.png \
  --manifest art/inbox/manifest.next.json
```

From a source checkout without installation:

```bash
PYTHONPATH=src python -m weatherplate ingest \
  --image art/inbox/base-art.next.png \
  --manifest art/inbox/manifest.next.json
```

Ingest verifies that the image exists, Pillow can fully decode it, the dimensions meet configured minimums, unsupported image modes can be converted to RGB, and the manifest matches the image SHA-256 and dimensions. Failed ingest exits nonzero and preserves the current artwork.

## Render A Composite Plate

```bash
python -m weatherplate render \
  --mode composite \
  --base-image art/current/base-art.png \
  --data examples/bluffton-sample.json \
  --output output/sample-composite.png \
  --width 1600 \
  --height 1200 \
  --seed 42
```

From a source checkout without installation:

```bash
PYTHONPATH=src python -m weatherplate render \
  --mode composite \
  --artwork-processing preserve \
  --base-image art/current/base-art.png \
  --data examples/bluffton-sample.json \
  --output output/sample-composite.png \
  --width 1600 \
  --height 1200 \
  --seed 42
```

To inspect artwork processing stages:

```bash
PYTHONPATH=src python -m weatherplate render \
  --mode composite \
  --base-image art/current/base-art.png \
  --data examples/bluffton-sample.json \
  --output output/sample-composite.png \
  --width 1600 \
  --height 1200 \
  --seed 42 \
  --save-artwork-stages output/debug
```

This writes:

- `output/debug/01-source.png`
- `output/debug/02-cropped.png`
- `output/debug/03-graded.png`
- `output/debug/04-composited.png`

## Artwork Processing

Composite mode supports three explicit artwork-processing modes:

- `preserve`: the default. Resize and crop only, retaining full RGB artwork, luminance, local contrast, highlight texture, shadow detail, and color gradients.
- `grade`: gentle configurable color grading that preserves luminance and local contrast. It does not hard-map artwork colors to the Weatherplate palette.
- `palette_preview`: a testing-only preview of palette reduction. This is not the default and should not be used as the normal composite output path.

Procedural fallback mode can be rendered directly:

```bash
PYTHONPATH=src python -m weatherplate render \
  --mode procedural \
  --data examples/bluffton-sample.json \
  --output output/procedural-plate.png \
  --width 1600 \
  --height 1200 \
  --seed 42
```

## Configuration

Composite controls are available through CLI flags and `config/default.toml`:

- `render_mode`
- `base_image_path`
- `artwork_processing`
- `color_grade_strength`
- `weather_overlay_strength`
- `paper_texture_strength`
- `crop_anchor_x`
- `crop_anchor_y`
- `minimum_base_width`
- `minimum_base_height`
- `save_artwork_stages`

The default composite artwork settings are:

```toml
artwork_processing = "preserve"
color_grade_strength = 0.0
```

## Local Development

Requirements:

- Python 3.11 or newer
- Pillow
- NumPy

Create and activate a virtual environment, then install the package for development:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
```

For a source checkout without installation, prefix commands with `PYTHONPATH=src`.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

The tests cover configuration loading, manifest validation, valid ingestion, corrupt image rejection, SHA-256 mismatch rejection, malformed manifest rejection, atomic preservation of current artwork after failed ingest, archival of replaced current artwork, deterministic composite rendering, RGB output, requested dimensions, cover cropping without distortion, and procedural fallback when no artwork exists.

## Future Modules

Planned modules for our project:

- ComfyUI workflow automation on the generator machine
- SCP transfer orchestration
- Live weather ingestion
- Astronomy calculations
- Tide data
- E-ink display drivers
- Daily scheduling
- E-ink palette quantization
