from __future__ import annotations

import argparse
import sys
from pathlib import Path

from weatherplate.config import load_plate_config, load_weather_data
from weatherplate.ingest import ingest_artwork
from weatherplate.models import PlateConfig
from weatherplate.renderers.atmospheric_plate import AtmosphericPlateRenderer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="weatherplate",
        description="Render hardware-independent Lowcountry atmospheric plates.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    render = subparsers.add_parser("render", help="Render a PNG atmospheric plate.")
    render.add_argument("--data", required=True, help="Path to weather data JSON.")
    render.add_argument("--output", help="Output PNG path.")
    render.add_argument("--width", type=int, help="Output width in pixels.")
    render.add_argument("--height", type=int, help="Output height in pixels.")
    render.add_argument("--seed", type=int, help="Deterministic render seed.")
    render.add_argument(
        "--mode",
        choices=("composite", "procedural"),
        help="Render mode. Composite uses a base artwork image; procedural is the fallback.",
    )
    render.add_argument("--base-image", help="Base artwork image for composite mode.")
    render.add_argument(
        "--artwork-processing",
        choices=("preserve", "grade", "palette_preview"),
        help="How the compositor processes the base artwork.",
    )
    render.add_argument(
        "--color-grade-strength",
        type=float,
        help="Composite color grading strength from 0.0 to 1.0.",
    )
    render.add_argument(
        "--weather-overlay-strength",
        "--overlay-strength",
        dest="weather_overlay_strength",
        type=float,
        help="Composite weather overlay strength from 0.0 to 1.0.",
    )
    render.add_argument(
        "--paper-texture-strength",
        type=float,
        help="Paper texture strength from 0.0 to 1.0.",
    )
    render.add_argument(
        "--crop-anchor-x",
        "--main-art-crop-anchor-x",
        dest="crop_anchor_x",
        type=float,
        help="Composite crop anchor on the x axis from 0.0 to 1.0.",
    )
    render.add_argument(
        "--crop-anchor-y",
        "--main-art-crop-anchor-y",
        dest="crop_anchor_y",
        type=float,
        help="Composite crop anchor on the y axis from 0.0 to 1.0.",
    )
    render.add_argument(
        "--minimum-base-width",
        type=int,
        help="Minimum accepted base artwork width in pixels.",
    )
    render.add_argument(
        "--minimum-base-height",
        type=int,
        help="Minimum accepted base artwork height in pixels.",
    )
    render.add_argument(
        "--save-artwork-stages",
        help="Optional directory for 01-source, 02-cropped, 03-graded, and 04-composited PNGs.",
    )
    render.add_argument("--plate-number", help="Plate number shown in the title band.")
    render.add_argument("--palette-name", help="Palette name.")
    render.add_argument(
        "--hide-metadata",
        action="store_true",
        help="Hide the right-side metadata rail values.",
    )

    ingest = subparsers.add_parser("ingest", help="Validate and promote inbox artwork.")
    ingest.add_argument("--image", required=True, help="Incoming base artwork path.")
    ingest.add_argument("--manifest", required=True, help="Incoming manifest JSON path.")
    ingest.add_argument(
        "--minimum-width",
        type=int,
        help="Minimum accepted image width. Defaults to config/default.toml.",
    )
    ingest.add_argument(
        "--minimum-height",
        type=int,
        help="Minimum accepted image height. Defaults to config/default.toml.",
    )

    return parser


def _default_config_path() -> Path:
    return Path.cwd() / "config" / "default.toml"


def _config_from_args(args: argparse.Namespace) -> PlateConfig:
    default_path = _default_config_path()
    if default_path.exists():
        config = load_plate_config(default_path)
    else:
        config = PlateConfig()

    return PlateConfig(
        width=args.width if args.width is not None else config.width,
        height=args.height if args.height is not None else config.height,
        output_path=args.output if args.output is not None else config.output_path,
        plate_number=(
            args.plate_number if args.plate_number is not None else config.plate_number
        ),
        seed=args.seed if args.seed is not None else config.seed,
        palette_name=(
            args.palette_name if args.palette_name is not None else config.palette_name
        ),
        show_metadata=False if args.hide_metadata else config.show_metadata,
        render_mode=args.mode if args.mode is not None else config.render_mode,
        base_image_path=(
            args.base_image if args.base_image is not None else config.base_image_path
        ),
        artwork_processing=(
            args.artwork_processing
            if args.artwork_processing is not None
            else config.artwork_processing
        ),
        color_grade_strength=(
            args.color_grade_strength
            if args.color_grade_strength is not None
            else config.color_grade_strength
        ),
        weather_overlay_strength=(
            args.weather_overlay_strength
            if args.weather_overlay_strength is not None
            else config.weather_overlay_strength
        ),
        paper_texture_strength=(
            args.paper_texture_strength
            if args.paper_texture_strength is not None
            else config.paper_texture_strength
        ),
        crop_anchor_x=(
            args.crop_anchor_x
            if args.crop_anchor_x is not None
            else config.crop_anchor_x
        ),
        crop_anchor_y=(
            args.crop_anchor_y
            if args.crop_anchor_y is not None
            else config.crop_anchor_y
        ),
        minimum_base_width=(
            args.minimum_base_width
            if args.minimum_base_width is not None
            else config.minimum_base_width
        ),
        minimum_base_height=(
            args.minimum_base_height
            if args.minimum_base_height is not None
            else config.minimum_base_height
        ),
        save_artwork_stages=(
            args.save_artwork_stages
            if args.save_artwork_stages is not None
            else config.save_artwork_stages
        ),
    )


def render_command(args: argparse.Namespace) -> Path:
    weather = load_weather_data(args.data)
    config = _config_from_args(args)
    renderer = AtmosphericPlateRenderer(config.palette_name)
    return renderer.render_to_file(weather, config)


def _ingest_config_from_args(args: argparse.Namespace) -> PlateConfig:
    default_path = _default_config_path()
    config = load_plate_config(default_path) if default_path.exists() else PlateConfig()
    return PlateConfig(
        width=config.width,
        height=config.height,
        output_path=config.output_path,
        plate_number=config.plate_number,
        seed=config.seed,
        palette_name=config.palette_name,
        show_metadata=config.show_metadata,
        render_mode=config.render_mode,
        base_image_path=config.base_image_path,
        artwork_processing=config.artwork_processing,
        color_grade_strength=config.color_grade_strength,
        weather_overlay_strength=config.weather_overlay_strength,
        paper_texture_strength=config.paper_texture_strength,
        crop_anchor_x=config.crop_anchor_x,
        crop_anchor_y=config.crop_anchor_y,
        minimum_base_width=(
            args.minimum_width
            if args.minimum_width is not None
            else config.minimum_base_width
        ),
        minimum_base_height=(
            args.minimum_height
            if args.minimum_height is not None
            else config.minimum_base_height
        ),
        save_artwork_stages=config.save_artwork_stages,
    )


def ingest_command(args: argparse.Namespace) -> Path:
    config = _ingest_config_from_args(args)
    return ingest_artwork(args.image, args.manifest, config)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "render":
        try:
            output_path = render_command(args)
        except Exception as exc:
            print(f"weatherplate render failed: {exc}", file=sys.stderr)
            return 1
        print(output_path)
        return 0

    if args.command == "ingest":
        try:
            output_path = ingest_command(args)
        except Exception as exc:
            print(f"weatherplate ingest failed: {exc}", file=sys.stderr)
            return 1
        print(output_path)
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2
