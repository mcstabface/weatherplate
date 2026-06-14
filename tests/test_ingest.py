from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from weatherplate.ingest import IngestError, calculate_sha256, ingest_artwork
from weatherplate.models import PlateConfig


def _make_image(
    path: Path,
    size: tuple[int, int] = (320, 240),
    mode: str = "RGB",
    color: tuple[int, ...] = (90, 120, 110),
) -> Path:
    image = Image.new(mode, size, color)
    image.save(path, format="PNG", optimize=False, compress_level=9)
    return path


def _manifest_payload(image_path: Path, **overrides: object) -> dict[str, object]:
    with Image.open(image_path) as image:
        width, height = image.size
    payload: dict[str, object] = {
        "schema_version": 1,
        "generated_at": "2026-06-14T08:00:00Z",
        "generator_host": "gpu-renderer",
        "workflow_name": "weatherplate-placeholder",
        "workflow_version": "0.1.0",
        "prompt_summary": "Muted Lowcountry marsh watercolor placeholder.",
        "seed": 42,
        "source_width": width,
        "source_height": height,
        "sha256": calculate_sha256(image_path),
        "weather_scene": "humid",
        "generation_status": "success",
    }
    payload.update(overrides)
    return payload


def _write_manifest(path: Path, payload: dict[str, object]) -> Path:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _config(tmp_path: Path) -> PlateConfig:
    return PlateConfig(
        base_image_path=str(tmp_path / "art" / "current" / "base-art.png"),
        minimum_base_width=100,
        minimum_base_height=80,
    )


class IngestTests(unittest.TestCase):
    def test_valid_ingestion_promotes_rgb_current_artwork(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            inbox = tmp_path / "art" / "inbox"
            inbox.mkdir(parents=True)
            image_path = _make_image(
                inbox / "base-art.next.png",
                mode="RGBA",
                color=(90, 120, 110, 210),
            )
            manifest_path = _write_manifest(
                inbox / "manifest.next.json",
                _manifest_payload(image_path),
            )

            current = ingest_artwork(image_path, manifest_path, _config(tmp_path))

            self.assertEqual(current, tmp_path / "art" / "current" / "base-art.png")
            self.assertTrue(current.exists())
            self.assertTrue((tmp_path / "art" / "current" / "manifest.json").exists())
            self.assertFalse(image_path.exists())
            self.assertFalse(manifest_path.exists())
            with Image.open(current) as image:
                self.assertEqual(image.mode, "RGB")

    def test_corrupt_image_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            inbox = tmp_path / "art" / "inbox"
            inbox.mkdir(parents=True)
            image_path = inbox / "base-art.next.png"
            image_path.write_bytes(b"not an image")
            manifest_path = _write_manifest(
                inbox / "manifest.next.json",
                {
                    **_manifest_payload(_make_image(inbox / "valid.png")),
                    "sha256": calculate_sha256(image_path),
                },
            )

            with self.assertRaises(IngestError):
                ingest_artwork(image_path, manifest_path, _config(tmp_path))

            self.assertFalse((tmp_path / "art" / "current" / "base-art.png").exists())

    def test_sha256_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            inbox = tmp_path / "art" / "inbox"
            inbox.mkdir(parents=True)
            image_path = _make_image(inbox / "base-art.next.png")
            manifest_path = _write_manifest(
                inbox / "manifest.next.json",
                _manifest_payload(image_path, sha256="0" * 64),
            )

            with self.assertRaises(IngestError):
                ingest_artwork(image_path, manifest_path, _config(tmp_path))

    def test_malformed_manifest_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            inbox = tmp_path / "art" / "inbox"
            inbox.mkdir(parents=True)
            image_path = _make_image(inbox / "base-art.next.png")
            manifest_path = inbox / "manifest.next.json"
            manifest_path.write_text('{"schema_version": 1}', encoding="utf-8")

            with self.assertRaises(IngestError):
                ingest_artwork(image_path, manifest_path, _config(tmp_path))

    def test_failed_ingest_preserves_current_artwork(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            current_dir = tmp_path / "art" / "current"
            inbox = tmp_path / "art" / "inbox"
            current_dir.mkdir(parents=True)
            inbox.mkdir(parents=True)
            current = _make_image(current_dir / "base-art.png", color=(40, 70, 60))
            (current_dir / "manifest.json").write_text("old manifest", encoding="utf-8")
            before_hash = calculate_sha256(current)

            image_path = _make_image(inbox / "base-art.next.png", color=(150, 110, 80))
            manifest_path = _write_manifest(
                inbox / "manifest.next.json",
                _manifest_payload(image_path, sha256="1" * 64),
            )

            with self.assertRaises(IngestError):
                ingest_artwork(image_path, manifest_path, _config(tmp_path))

            self.assertEqual(calculate_sha256(current), before_hash)
            self.assertEqual(
                (current_dir / "manifest.json").read_text(encoding="utf-8"),
                "old manifest",
            )

    def test_replaced_current_artwork_is_archived(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            current_dir = tmp_path / "art" / "current"
            inbox = tmp_path / "art" / "inbox"
            current_dir.mkdir(parents=True)
            inbox.mkdir(parents=True)
            _make_image(current_dir / "base-art.png", color=(40, 70, 60))
            (current_dir / "manifest.json").write_text("old manifest", encoding="utf-8")

            image_path = _make_image(inbox / "base-art.next.png", color=(150, 110, 80))
            manifest_path = _write_manifest(
                inbox / "manifest.next.json",
                _manifest_payload(image_path),
            )

            ingest_artwork(image_path, manifest_path, _config(tmp_path))

            archive_dir = tmp_path / "art" / "archive"
            archived_images = sorted(archive_dir.glob("base-art.*.png"))
            archived_manifests = sorted(archive_dir.glob("manifest.*.json"))
            self.assertEqual(len(archived_images), 1)
            self.assertEqual(len(archived_manifests), 1)


if __name__ == "__main__":
    unittest.main()
