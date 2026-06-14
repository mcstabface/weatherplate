from __future__ import annotations

import argparse
import json
import secrets
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from weatherplate_generator.comfyui import ComfyUIClient, load_workflow, patch_workflow
from weatherplate_generator.config import GeneratorConfig, load_config
from weatherplate_generator.forecast import Forecast, load_forecast, select_scene_mode
from weatherplate_generator.manifest import ArtworkManifest, build_manifest, write_manifest
from weatherplate_generator.prompt_builder import PromptBundle, build_prompts
from weatherplate_generator.publisher import dry_run_commands, publish_to_pi
from weatherplate_generator.sanitization import SanitizedImage, sanitize_generated_art
from weatherplate_generator.validation import ValidatedImage, validate_and_normalize_image


@dataclass(frozen=True)
class GenerationPlan:
    config: GeneratorConfig
    forecast: Forecast
    scene_mode: str
    seed: int
    prompts: PromptBundle
    workflow: dict


@dataclass(frozen=True)
class GenerationResult:
    scene_mode: str
    seed: int
    prompts: PromptBundle
    original_image_path: Path
    sanitized_image: SanitizedImage
    image: ValidatedImage
    manifest: ArtworkManifest
    manifest_path: Path
    archive_path: Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="weatherplate_generator")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="Generate and validate base art locally.")
    generate.add_argument("--config", required=True, help="Generator TOML config path.")

    generate_publish = subparsers.add_parser(
        "generate-and-publish",
        help="Generate, validate, publish to Pi, ingest, and render.",
    )
    generate_publish.add_argument("--config", required=True, help="Generator TOML config path.")
    generate_publish.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate local inputs and print intended requests/commands only.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            result = generate(args.config)
            _print_generation_result(result)
            return 0
        if args.command == "generate-and-publish":
            if args.dry_run:
                dry_run(args.config)
                return 0
            result = generate(args.config)
            publish_to_pi(load_config(args.config), result.image.path, result.manifest_path)
            _print_generation_result(result)
            print("publish: complete")
            return 0
    except Exception as exc:
        print(f"weatherplate_generator failed: {exc}", file=sys.stderr)
        return 1
    parser.error(f"Unknown command: {args.command}")
    return 2


def load_plan(config_path: str | Path) -> GenerationPlan:
    config = load_config(config_path)
    forecast = load_forecast(config.forecast_json_path)
    seed = select_seed(config, forecast)
    scene_mode = select_scene_mode(forecast, seed)
    prompts = build_prompts(forecast, scene_mode, seed)
    workflow = patch_workflow(
        load_workflow(config.workflow_path),
        config.workflow_nodes,
        positive_prompt=prompts.positive,
        negative_prompt=prompts.negative,
        seed=seed,
        width=config.image_width,
        height=config.image_height,
        checkpoint_name=config.default_checkpoint,
    )
    return GenerationPlan(
        config=config,
        forecast=forecast,
        scene_mode=scene_mode,
        seed=seed,
        prompts=prompts,
        workflow=workflow,
    )


def dry_run(config_path: str | Path) -> None:
    plan = load_plan(config_path)
    staged_image = Path(plan.config.staging_directory) / "base-art.normalized.png"
    staged_manifest = Path(plan.config.staging_directory) / "manifest.json"

    print("dry-run: no HTTP requests or subprocess calls will be performed")
    print(f"scene_mode: {plan.scene_mode}")
    print(f"seed: {plan.seed}")
    print(f"prompt_summary: {plan.prompts.summary}")
    print("comfyui_request:")
    print(f"  base_url: {plan.config.comfyui_base_url}")
    print(f"  workflow_path: {plan.config.workflow_path}")
    print(f"  image_size: {plan.config.image_width}x{plan.config.image_height}")
    print(f"  checkpoint: {plan.config.default_checkpoint}")
    print("publish_commands:")
    for command in dry_run_commands(plan.config, staged_image, staged_manifest):
        print("  " + " ".join(command))


def generate(config_path: str | Path) -> GenerationResult:
    plan = load_plan(config_path)
    config = plan.config
    output_dir = Path(config.output_directory)
    staging_dir = Path(config.staging_directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)

    client = ComfyUIClient(
        config.comfyui_base_url,
        timeout_seconds=config.generation_timeout_seconds,
        poll_interval_seconds=config.poll_interval_seconds,
    )
    raw_image = client.run_workflow(plan.workflow, config.workflow_nodes.save_image, output_dir)
    sanitized = sanitize_generated_art(raw_image, staging_dir, config)
    image = validate_and_normalize_image(
        sanitized.path,
        staging_dir,
        minimum_width=config.image_width,
        minimum_height=config.image_height,
    )
    manifest = build_manifest(
        workflow_name=config.workflow_name,
        workflow_version=config.workflow_version,
        prompt_summary=plan.prompts.summary,
        seed=plan.seed,
        source_width=image.width,
        source_height=image.height,
        sha256=image.sha256,
        weather_scene=plan.scene_mode,
    )
    manifest_path = write_manifest(staging_dir / "manifest.json", manifest)
    archive_path = archive_generation(
        config,
        Path(raw_image),
        sanitized,
        image,
        manifest_path,
        plan.prompts,
        plan.workflow,
        plan.scene_mode,
        plan.seed,
    )
    return GenerationResult(
        scene_mode=plan.scene_mode,
        seed=plan.seed,
        prompts=plan.prompts,
        original_image_path=Path(raw_image),
        sanitized_image=sanitized,
        image=image,
        manifest=manifest,
        manifest_path=manifest_path,
        archive_path=archive_path,
    )


def select_seed(config: GeneratorConfig, forecast: Forecast) -> int:
    if config.default_seed_mode == "fixed":
        return int(config.fixed_seed)
    if config.default_seed_mode == "daily":
        day = forecast.observation_time[:10]
        import hashlib

        digest = hashlib.sha256(f"{day}:{forecast.location_name}".encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big", signed=False)
    if config.default_seed_mode == "random":
        return secrets.randbits(32)
    raise ValueError("default_seed_mode must be fixed, daily, or random.")


def archive_generation(
    config: GeneratorConfig,
    original_image_path: Path,
    sanitized: SanitizedImage,
    image: ValidatedImage,
    manifest_path: Path,
    prompts: PromptBundle,
    workflow: dict,
    scene_mode: str,
    seed: int,
) -> Path:
    archive_root = Path(config.archive_directory)
    archive_root.mkdir(parents=True, exist_ok=True)
    archive_path = _unique_archive_path(archive_root)
    archive_path.mkdir(parents=True)

    shutil.copyfile(original_image_path, archive_path / "original-generated.png")
    shutil.copyfile(sanitized.path, archive_path / "sanitized-base-art.png")
    shutil.copyfile(image.path, archive_path / "base-art.png")
    shutil.copyfile(manifest_path, archive_path / "manifest.json")
    (archive_path / "positive_prompt.txt").write_text(prompts.positive + "\n", encoding="utf-8")
    (archive_path / "negative_prompt.txt").write_text(prompts.negative + "\n", encoding="utf-8")
    (archive_path / "patched_workflow.json").write_text(
        json.dumps(workflow, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    metadata = {
        "scene_mode": scene_mode,
        "seed": seed,
        "image_path": str(image.path),
        "sha256": image.sha256,
        "width": image.width,
        "height": image.height,
        "original_image_path": str(original_image_path),
        "sanitized_image_path": str(sanitized.path),
        "trim_top": sanitized.trim.top,
        "trim_right": sanitized.trim.right,
        "trim_bottom": sanitized.trim.bottom,
        "trim_left": sanitized.trim.left,
    }
    (archive_path / "generation_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return archive_path


def _unique_archive_path(root: Path) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    candidate = root / timestamp
    index = 1
    while candidate.exists():
        candidate = root / f"{timestamp}.{index}"
        index += 1
    return candidate


def _print_generation_result(result: GenerationResult) -> None:
    print(f"selected scene mode: {result.scene_mode}")
    print(f"seed: {result.seed}")
    print(f"prompt summary: {result.prompts.summary}")
    print(f"generated image path: {result.image.path}")
    print(f"dimensions: {result.image.width}x{result.image.height}")
    print(f"sha256: {result.image.sha256}")
    print(f"archive path: {result.archive_path}")
