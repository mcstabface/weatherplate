from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageStat, UnidentifiedImageError


class ImageValidationError(ValueError):
    """Raised when a generated image is not safe to publish."""


@dataclass(frozen=True)
class ValidatedImage:
    path: Path
    width: int
    height: int
    sha256: str


def validate_and_normalize_image(
    image_path: str | Path,
    staging_directory: str | Path,
    *,
    minimum_width: int,
    minimum_height: int,
) -> ValidatedImage:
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
        raise ImageValidationError(f"Generated image is corrupt or truncated: {source}") from exc

    width, height = rgb.size
    if width < minimum_width or height < minimum_height:
        raise ImageValidationError(
            f"Generated image is too small: {width}x{height}; "
            f"expected at least {minimum_width}x{minimum_height}"
        )
    ratio = width / height
    if ratio < 0.33 or ratio > 3.0:
        raise ImageValidationError(f"Generated image aspect ratio is extreme: {ratio:.3f}")
    _reject_blank(rgb)

    staging = Path(staging_directory)
    staging.mkdir(parents=True, exist_ok=True)
    normalized = staging / "base-art.normalized.png"
    rgb.save(normalized, format="PNG", optimize=False, compress_level=9)
    return ValidatedImage(
        path=normalized,
        width=width,
        height=height,
        sha256=calculate_sha256(normalized),
    )


def calculate_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_blank(image: Image.Image) -> None:
    grayscale = image.convert("L")
    variance = ImageStat.Stat(grayscale).var[0]
    small = image.resize((min(128, image.width), min(128, image.height)))
    colors = small.getcolors(maxcolors=small.width * small.height)
    unique_count = len(colors or [])
    if variance < 18.0 or unique_count < 16:
        raise ImageValidationError(
            f"Generated image is nearly blank: luminance variance={variance:.2f}, "
            f"unique colors={unique_count}"
        )
