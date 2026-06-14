from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from weatherplate.models import ArtworkManifest, PlateConfig


CURRENT_IMAGE_NAME = "base-art.png"
CURRENT_MANIFEST_NAME = "manifest.json"


class IngestError(ValueError):
    """Raised when an incoming artwork package cannot be accepted."""


def ingest_artwork(
    image_path: str | Path,
    manifest_path: str | Path,
    config: PlateConfig,
) -> Path:
    incoming_image = Path(image_path)
    incoming_manifest = Path(manifest_path)
    current_image = Path(config.base_image_path or "art/current/base-art.png")
    current_dir = current_image.parent
    art_root = current_dir.parent
    current_manifest = current_dir / CURRENT_MANIFEST_NAME
    archive_dir = art_root / "archive"

    image_info = validate_incoming_image(
        incoming_image,
        minimum_width=config.minimum_base_width,
        minimum_height=config.minimum_base_height,
    )
    manifest = load_and_validate_manifest(incoming_manifest, image_info)

    current_dir.mkdir(parents=True, exist_ok=True)
    archive_dir.mkdir(parents=True, exist_ok=True)

    token = f"{os.getpid()}-{image_info['sha256'][:12]}"
    staged_image = current_dir / f".{CURRENT_IMAGE_NAME}.{token}.tmp"
    staged_manifest = current_dir / f".{CURRENT_MANIFEST_NAME}.{token}.tmp"
    archived_image: Path | None = None
    archived_manifest: Path | None = None
    source_image_moved = False

    try:
        if image_info["mode"] == "RGB":
            os.replace(incoming_image, staged_image)
            source_image_moved = True
        else:
            with Image.open(incoming_image) as image:
                image.convert("RGB").save(
                    staged_image,
                    format="PNG",
                    optimize=False,
                    compress_level=9,
                )

        os.replace(incoming_manifest, staged_manifest)

        timestamp = _archive_timestamp(manifest.generated_at)
        if current_image.exists():
            archived_image = _archive_path(
                archive_dir,
                "base-art",
                timestamp,
                image_info["sha256"][:12],
                ".png",
            )
            os.replace(current_image, archived_image)
        if current_manifest.exists():
            archived_manifest = _archive_path(
                archive_dir,
                "manifest",
                timestamp,
                image_info["sha256"][:12],
                ".json",
            )
            os.replace(current_manifest, archived_manifest)

        os.replace(staged_image, current_image)
        os.replace(staged_manifest, current_manifest)

        if not source_image_moved and incoming_image.exists():
            incoming_image.unlink()

        return current_image
    except Exception:
        _restore_archived(archived_image, current_image)
        _restore_archived(archived_manifest, current_manifest)
        for staged in (staged_image, staged_manifest):
            if staged.exists():
                staged.unlink()
        raise


def validate_incoming_image(
    image_path: Path,
    minimum_width: int,
    minimum_height: int,
) -> dict[str, Any]:
    if not image_path.exists():
        raise FileNotFoundError(f"Incoming image not found: {image_path}")
    if not image_path.is_file():
        raise IngestError(f"Incoming image is not a file: {image_path}")

    sha256 = calculate_sha256(image_path)
    try:
        with Image.open(image_path) as image:
            image.verify()
        with Image.open(image_path) as image:
            image.load()
            width, height = image.size
            mode = image.mode
    except (OSError, UnidentifiedImageError) as exc:
        raise IngestError(f"Incoming image cannot be fully decoded: {image_path}") from exc

    if width < minimum_width or height < minimum_height:
        raise IngestError(
            "Incoming image is too small: "
            f"{width}x{height}; expected at least {minimum_width}x{minimum_height}"
        )

    return {
        "path": image_path,
        "sha256": sha256,
        "width": width,
        "height": height,
        "mode": mode,
    }


def load_and_validate_manifest(
    manifest_path: Path,
    image_info: dict[str, Any],
) -> ArtworkManifest:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Incoming manifest not found: {manifest_path}")
    if not manifest_path.is_file():
        raise IngestError(f"Incoming manifest is not a file: {manifest_path}")

    try:
        with manifest_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise IngestError(f"Manifest is not valid JSON: {manifest_path}") from exc

    if not isinstance(payload, dict):
        raise IngestError("Manifest JSON must contain an object.")

    try:
        manifest = ArtworkManifest.from_dict(payload)
    except (TypeError, ValueError) as exc:
        raise IngestError(f"Manifest is malformed: {exc}") from exc

    validate_manifest(manifest, image_info)
    return manifest


def validate_manifest(
    manifest: ArtworkManifest,
    image_info: dict[str, Any],
) -> None:
    if manifest.schema_version != 1:
        raise IngestError("Manifest schema_version must be 1.")
    _parse_required_datetime(manifest.generated_at)
    _validate_nonempty("generator_host", manifest.generator_host)
    _validate_nonempty("workflow_name", manifest.workflow_name)
    _validate_nonempty("workflow_version", manifest.workflow_version)
    _validate_nonempty("prompt_summary", manifest.prompt_summary)
    _validate_nonempty("weather_scene", manifest.weather_scene)
    if manifest.generation_status.lower() != "success":
        raise IngestError("Manifest generation_status must be 'success'.")
    if manifest.source_width != image_info["width"]:
        raise IngestError("Manifest source_width does not match the image.")
    if manifest.source_height != image_info["height"]:
        raise IngestError("Manifest source_height does not match the image.")
    if manifest.sha256 != image_info["sha256"]:
        raise IngestError("Manifest sha256 does not match the incoming image.")
    if len(manifest.sha256) != 64:
        raise IngestError("Manifest sha256 must be a 64-character hex digest.")
    try:
        int(manifest.sha256, 16)
    except ValueError as exc:
        raise IngestError("Manifest sha256 must be hexadecimal.") from exc


def calculate_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_to_json(manifest: ArtworkManifest) -> str:
    return json.dumps(asdict(manifest), indent=2, sort_keys=True) + "\n"


def _archive_timestamp(generated_at: str) -> str:
    parsed = _parse_required_datetime(generated_at)
    return parsed.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _parse_required_datetime(value: str) -> datetime:
    try:
        normalized = value.replace("Z", "+00:00")
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise IngestError("Manifest generated_at must be ISO-8601.") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _validate_nonempty(name: str, value: str) -> None:
    if not value.strip():
        raise IngestError(f"Manifest {name} must be non-empty.")


def _archive_path(
    archive_dir: Path,
    stem: str,
    timestamp: str,
    digest_prefix: str,
    suffix: str,
) -> Path:
    candidate = archive_dir / f"{stem}.{timestamp}.{digest_prefix}{suffix}"
    index = 1
    while candidate.exists():
        candidate = archive_dir / f"{stem}.{timestamp}.{digest_prefix}.{index}{suffix}"
        index += 1
    return candidate


def _restore_archived(archived: Path | None, destination: Path) -> None:
    if archived is not None and archived.exists() and not destination.exists():
        shutil.move(str(archived), str(destination))
