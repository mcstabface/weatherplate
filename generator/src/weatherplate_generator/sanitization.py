from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from weatherplate_generator.config import GeneratorConfig


class SanitizationError(ValueError):
    """Raised when generated art cannot be safely cropped and normalized."""


@dataclass(frozen=True)
class TrimPixels:
    top: int
    right: int
    bottom: int
    left: int


@dataclass(frozen=True)
class SanitizedImage:
    path: Path
    original_path: Path
    original_width: int
    original_height: int
    width: int
    height: int
    trim: TrimPixels


def sanitize_generated_art(
    image_path: str | Path,
    staging_directory: str | Path,
    config: GeneratorConfig,
) -> SanitizedImage:
    source = Path(image_path)
    if not source.exists():
        raise FileNotFoundError(f"Generated image not found: {source}")

    try:
        with Image.open(source) as image:
            image.verify()
        with Image.open(source) as image:
            image.load()
            rgb = image.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        raise SanitizationError(f"Generated image cannot be decoded: {source}") from exc

    original_width, original_height = rgb.size
    if not config.sanitize_generated_art:
        trim = TrimPixels(0, 0, 0, 0)
        cropped = rgb
    else:
        trim = calculate_trim(rgb, config)
        _validate_crop_dimensions(
            original_width,
            original_height,
            trim,
            config.image_width,
            config.image_height,
        )
        cropped = rgb.crop(
            (
                trim.left,
                trim.top,
                original_width - trim.right,
                original_height - trim.bottom,
            )
        )

    staging = Path(staging_directory)
    staging.mkdir(parents=True, exist_ok=True)
    output = staging / "base-art.sanitized.png"
    cropped.convert("RGB").save(output, format="PNG", optimize=False, compress_level=9)
    return SanitizedImage(
        path=output,
        original_path=source,
        original_width=original_width,
        original_height=original_height,
        width=cropped.width,
        height=cropped.height,
        trim=trim,
    )


def calculate_trim(image: Image.Image, config: GeneratorConfig) -> TrimPixels:
    width, height = image.size
    manual = _manual_trim_pixels(width, height, config)
    if config.detect_light_border:
        auto = _detect_light_border(
            image,
            threshold=config.light_border_threshold,
            maximum_percent=config.maximum_auto_trim_percent,
        )
    else:
        auto = TrimPixels(0, 0, 0, 0)

    max_x = _percent_to_pixels(width, config.maximum_auto_trim_percent)
    max_y = _percent_to_pixels(height, config.maximum_auto_trim_percent)
    return TrimPixels(
        top=min(max_y, manual.top + auto.top),
        right=min(max_x, manual.right + auto.right),
        bottom=min(max_y, manual.bottom + auto.bottom),
        left=min(max_x, manual.left + auto.left),
    )


def _manual_trim_pixels(width: int, height: int, config: GeneratorConfig) -> TrimPixels:
    for name, value in (
        ("trim_top_percent", config.trim_top_percent),
        ("trim_right_percent", config.trim_right_percent),
        ("trim_bottom_percent", config.trim_bottom_percent),
        ("trim_left_percent", config.trim_left_percent),
        ("maximum_auto_trim_percent", config.maximum_auto_trim_percent),
    ):
        if value < 0 or value >= 50:
            raise SanitizationError(f"{name} must be between 0 and less than 50.")
    if not 0 < config.light_border_threshold <= 1:
        raise SanitizationError("light_border_threshold must be greater than 0 and at most 1.")
    return TrimPixels(
        top=_percent_to_pixels(height, config.trim_top_percent),
        right=_percent_to_pixels(width, config.trim_right_percent),
        bottom=_percent_to_pixels(height, config.trim_bottom_percent),
        left=_percent_to_pixels(width, config.trim_left_percent),
    )


def _detect_light_border(
    image: Image.Image,
    *,
    threshold: float,
    maximum_percent: float,
) -> TrimPixels:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    luminance = (
        array[:, :, 0] * 0.2126
        + array[:, :, 1] * 0.7152
        + array[:, :, 2] * 0.0722
    )
    height, width = luminance.shape
    max_x = _percent_to_pixels(width, maximum_percent)
    max_y = _percent_to_pixels(height, maximum_percent)
    return TrimPixels(
        top=_scan_rows(luminance, threshold, max_y, from_start=True),
        right=_scan_columns(luminance, threshold, max_x, from_start=False),
        bottom=_scan_rows(luminance, threshold, max_y, from_start=False),
        left=_scan_columns(luminance, threshold, max_x, from_start=True),
    )


def _scan_rows(
    luminance: np.ndarray,
    threshold: float,
    maximum: int,
    *,
    from_start: bool,
) -> int:
    trim = 0
    edge_indices = range(maximum) if from_start else range(luminance.shape[0] - 1, luminance.shape[0] - maximum - 1, -1)
    for index in edge_indices:
        if index < 0 or index >= luminance.shape[0]:
            break
        strip = luminance[index : index + 1, :]
        if not _is_light_margin(strip, threshold):
            break
        trim += 1
    return trim


def _scan_columns(
    luminance: np.ndarray,
    threshold: float,
    maximum: int,
    *,
    from_start: bool,
) -> int:
    trim = 0
    edge_indices = range(maximum) if from_start else range(luminance.shape[1] - 1, luminance.shape[1] - maximum - 1, -1)
    for index in edge_indices:
        if index < 0 or index >= luminance.shape[1]:
            break
        strip = luminance[:, index : index + 1]
        if not _is_light_margin(strip, threshold):
            break
        trim += 1
    return trim


def _is_light_margin(strip: np.ndarray, threshold: float) -> bool:
    mean = float(strip.mean())
    variance = float(strip.var())
    detail = _edge_detail(strip)
    return mean >= threshold and variance <= 0.0018 and detail <= 0.018


def _edge_detail(strip: np.ndarray) -> float:
    if strip.shape[0] > 1:
        return float(np.abs(np.diff(strip, axis=0)).mean())
    if strip.shape[1] > 1:
        return float(np.abs(np.diff(strip, axis=1)).mean())
    return 0.0


def _validate_crop_dimensions(
    width: int,
    height: int,
    trim: TrimPixels,
    minimum_width: int,
    minimum_height: int,
) -> None:
    cropped_width = width - trim.left - trim.right
    cropped_height = height - trim.top - trim.bottom
    if cropped_width <= 0 or cropped_height <= 0:
        raise SanitizationError("Trim settings remove the entire image.")
    if cropped_width < minimum_width or cropped_height < minimum_height:
        raise SanitizationError(
            "Sanitized image is below minimum dimensions: "
            f"{cropped_width}x{cropped_height}; expected at least "
            f"{minimum_width}x{minimum_height}"
        )


def _percent_to_pixels(size: int, percent: float) -> int:
    return int(round(size * percent / 100.0))
