# Weatherplate Generator

This directory contains the GPU-machine side of Weatherplate. It builds a weather-aware prompt from local forecast JSON, patches a ComfyUI API workflow, requests a base artwork image, validates the image, writes the Pi-side manifest, and can publish the accepted `.next` files to the Raspberry Pi.

The Pi remains responsible for atomic ingest, Weatherplate plate composition, and the future e-ink display driver. The generator never writes directly to `art/current/` on the Pi.

## Install

Install ComfyUI separately on the GPU machine. Weatherplate does not vendor, install, or manage ComfyUI.

For the generator package:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e generator
```

For source checkout usage without installation:

```bash
PYTHONPATH=generator/src python -m weatherplate_generator --help
```

## ComfyUI Workflow

Export a working ComfyUI workflow in API format and save it as a JSON file. The included `workflows/lowcountry_weatherplate_api.json` is only a placeholder for tests and dry-runs; it is not ready for a real model.

To configure semantic node IDs, inspect the exported API JSON and identify:

- positive prompt node
- negative prompt node
- sampler node
- latent image node
- checkpoint node
- save image node

Then update `[workflow_nodes]` in `config.toml`:

```toml
[workflow_nodes]
positive_prompt = "6"
negative_prompt = "7"
sampler = "3"
latent_image = "5"
checkpoint = "4"
save_image = "9"
```

## Configure

Copy the example config:

```bash
cp generator/config.example.toml generator/config.toml
```

Update:

- `comfyui_base_url`
- `workflow_path`
- `default_checkpoint`
- Pi SSH fields: `pi_host`, `pi_user`, `pi_repo_path`, `ssh_identity_file`
- remote inbox paths if our Pi layout differs
- generated-art sanitization settings if a workflow produces signatures, captions, borders, or print margins

Configure SSH keys so the generator machine can run:

```bash
ssh -i <ssh_identity_file> <pi_user>@<pi_host>
```

without an interactive password prompt.

## Dry Run

Dry-run loads config and forecast JSON, selects scene mode and seed, builds prompts, patches the workflow in memory, and prints intended ComfyUI/SCP/SSH actions. It performs no HTTP requests and no subprocess calls.

```bash
PYTHONPATH=generator/src python -m weatherplate_generator generate-and-publish \
  --config generator/config.toml \
  --dry-run
```

## Generate Only

Generate locally without publishing:

```bash
PYTHONPATH=generator/src python -m weatherplate_generator generate \
  --config generator/config.toml
```

The command prints selected scene mode, seed, prompt summary, generated image path, dimensions, SHA-256, and archive path.

## Base-Art Sanitization

Generated images may contain fake signatures, captions, plate titles, borders, or archival-print margins even when the prompt excludes text. The generator sanitizes base art after ComfyUI generation and before validation, SHA calculation, manifest creation, archive, or publishing.

Relevant config fields:

```toml
sanitize_generated_art = true
trim_top_percent = 2.0
trim_right_percent = 2.0
trim_bottom_percent = 6.0
trim_left_percent = 2.0
detect_light_border = true
light_border_threshold = 0.90
maximum_auto_trim_percent = 10.0
```

Manual trim percentages are based on the original generated image dimensions. Optional light-border detection scans inward from each edge for near-uniform light paper margins and never trims more than `maximum_auto_trim_percent` on any edge. The sanitized result is normalized to RGB PNG, and the manifest dimensions and SHA-256 describe the sanitized image, not the original ComfyUI output.

## Publish

Generate, validate, publish `.next` files, invoke remote ingest, then invoke remote composite render:

```bash
PYTHONPATH=generator/src python -m weatherplate_generator generate-and-publish \
  --config generator/config.toml
```

Publishing uses SCP for:

```text
art/inbox/base-art.next.png
art/inbox/manifest.next.json
```

Then SSH runs Pi-side ingest. Only after ingest succeeds does SSH run the Pi-side composite render. This preserves current artwork on the Pi when generation, transfer, validation, or ingest fails.

## Local Archive

Every successful local generation is archived under a timestamped directory such as:

```text
generator/archive/2026-06-14T061500Z/
```

Each archive contains:

- raw `original-generated.png`
- cropped `sanitized-base-art.png`
- normalized publish image `base-art.png`
- `manifest.json`
- positive prompt
- negative prompt
- patched workflow JSON
- generation metadata

## Troubleshooting

Timeout: increase `generation_timeout_seconds`, confirm ComfyUI is running, and check that the workflow can complete inside ComfyUI.

Missing nodes: export the workflow in API format and update `[workflow_nodes]`. The placeholder node IDs only match the placeholder workflow.

SSH failure: verify `ssh_identity_file`, `pi_user`, `pi_host`, and `pi_repo_path`. Test SSH manually before publishing.

Rejected images: inspect image dimensions, aspect ratio, and content. The validator rejects corrupt, truncated, too-small, extreme-aspect, and nearly blank images.

## Future Work

Systemd scheduling, ComfyUI workflow management, SCP orchestration policy, live weather APIs, and the e-ink display driver will be added later.
