from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from weatherplate_generator.cli import archive_generation, dry_run, load_plan, select_seed
from weatherplate_generator.comfyui import (
    ComfyUIClient,
    ComfyUIError,
    load_workflow,
    patch_workflow,
)
from weatherplate_generator.config import GeneratorConfig, load_config
from weatherplate_generator.forecast import load_forecast, select_scene_mode
from weatherplate_generator.manifest import build_manifest, load_manifest, write_manifest
from weatherplate_generator.prompt_builder import build_prompts
from weatherplate_generator.publisher import (
    PublishError,
    build_scp_command,
    build_ssh_ingest_command,
    build_ssh_render_command,
    publish_to_pi,
)
from weatherplate_generator.sanitization import (
    SanitizationError,
    sanitize_generated_art,
)
from weatherplate_generator.validation import (
    ImageValidationError,
    calculate_sha256,
    validate_and_normalize_image,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "generator" / "config.example.toml"
WORKFLOW_PATH = PROJECT_ROOT / "generator" / "workflows" / "lowcountry_weatherplate_api.json"


class FakeResponse:
    def __init__(self, payload=None, content: bytes = b"image", status_code: int = 200):
        self.payload = payload
        self.content = content
        self.status_code = status_code

    def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class GeneratorTests(unittest.TestCase):
    def test_config_loading(self) -> None:
        config = load_config(CONFIG_PATH)

        self.assertIsInstance(config, GeneratorConfig)
        self.assertEqual(config.image_width, 1400)
        self.assertTrue(config.sanitize_generated_art)
        self.assertEqual(config.trim_bottom_percent, 6.0)
        self.assertEqual(config.workflow_nodes.positive_prompt, "6")
        self.assertTrue(config.workflow_path.endswith("lowcountry_weatherplate_api.json"))

    def test_semantic_workflow_node_patching(self) -> None:
        config = load_config(CONFIG_PATH)
        workflow = load_workflow(config.workflow_path)

        patched = patch_workflow(
            workflow,
            config.workflow_nodes,
            positive_prompt="positive text",
            negative_prompt="negative text",
            seed=123,
            width=111,
            height=222,
            checkpoint_name="model.safetensors",
        )

        self.assertEqual(patched["6"]["inputs"]["text"], "positive text")
        self.assertEqual(patched["7"]["inputs"]["text"], "negative text")
        self.assertEqual(patched["3"]["inputs"]["seed"], 123)
        self.assertEqual(patched["5"]["inputs"]["width"], 111)
        self.assertEqual(patched["5"]["inputs"]["height"], 222)
        self.assertEqual(patched["4"]["inputs"]["ckpt_name"], "model.safetensors")

    def test_missing_workflow_node_rejection(self) -> None:
        config = load_config(CONFIG_PATH)
        workflow = load_workflow(config.workflow_path)
        workflow.pop("6")

        with self.assertRaises(ComfyUIError):
            patch_workflow(
                workflow,
                config.workflow_nodes,
                positive_prompt="positive",
                negative_prompt="negative",
                seed=1,
                width=100,
                height=100,
                checkpoint_name=None,
            )

    def test_deterministic_prompt_construction(self) -> None:
        forecast = load_forecast(PROJECT_ROOT / "examples" / "bluffton-sample.json")

        first = build_prompts(forecast, "humid", 42)
        second = build_prompts(forecast, "humid", 42)

        self.assertEqual(first, second)
        self.assertIn("no text", first.positive)
        self.assertIn("typography", first.negative)
        self.assertIn("signature", first.negative)

    def test_scene_mode_selection(self) -> None:
        forecast = load_forecast(PROJECT_ROOT / "examples" / "bluffton-sample.json")

        self.assertEqual(select_scene_mode(forecast, 42), "humid")

    def test_fixed_seed(self) -> None:
        config = replace(load_config(CONFIG_PATH), default_seed_mode="fixed", fixed_seed=999)
        forecast = load_forecast(config.forecast_json_path)

        self.assertEqual(select_seed(config, forecast), 999)

    def test_daily_seed_determinism(self) -> None:
        config = replace(load_config(CONFIG_PATH), default_seed_mode="daily")
        forecast = load_forecast(config.forecast_json_path)

        self.assertEqual(select_seed(config, forecast), select_seed(config, forecast))

    def test_random_seed_range(self) -> None:
        config = replace(load_config(CONFIG_PATH), default_seed_mode="random")
        forecast = load_forecast(config.forecast_json_path)

        seed = select_seed(config, forecast)

        self.assertGreaterEqual(seed, 0)
        self.assertLess(seed, 2**32)

    def test_malformed_comfyui_response(self) -> None:
        session = SimpleNamespace(post=lambda *a, **k: FakeResponse({}), get=None)
        client = ComfyUIClient("http://example", timeout_seconds=1, poll_interval_seconds=0, session=session)

        with self.assertRaises(ComfyUIError):
            client.submit_workflow({})

    def test_comfyui_timeout(self) -> None:
        session = SimpleNamespace(get=lambda *a, **k: FakeResponse({}), post=None)
        client = ComfyUIClient("http://example", timeout_seconds=0, poll_interval_seconds=0, session=session)

        with self.assertRaises(TimeoutError):
            client.poll_history("prompt-id")

    def test_failed_workflow_handling(self) -> None:
        session = SimpleNamespace(
            get=lambda *a, **k: FakeResponse(
                {"prompt-id": {"status": {"status_str": "error"}, "outputs": {}}}
            ),
            post=None,
        )
        client = ComfyUIClient("http://example", timeout_seconds=1, poll_interval_seconds=0, session=session)

        with self.assertRaises(ComfyUIError):
            client.poll_history("prompt-id")

    def test_corrupt_image_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "bad.png"
            image_path.write_bytes(b"not an image")

            with self.assertRaises(ImageValidationError):
                validate_and_normalize_image(image_path, Path(tmp) / "staging", minimum_width=10, minimum_height=10)

    def test_blank_image_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "blank.png"
            Image.new("RGB", (80, 80), (100, 100, 100)).save(image_path)

            with self.assertRaises(ImageValidationError):
                validate_and_normalize_image(image_path, Path(tmp) / "staging", minimum_width=10, minimum_height=10)

    def test_image_normalization_to_rgb_png(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "source.png"
            image = Image.new("RGBA", (120, 90))
            pixels = image.load()
            for y in range(90):
                for x in range(120):
                    pixels[x, y] = (x * 2 % 255, y * 3 % 255, (x + y) % 255, 180)
            image.save(image_path)

            validated = validate_and_normalize_image(
                image_path,
                Path(tmp) / "staging",
                minimum_width=10,
                minimum_height=10,
            )

            with Image.open(validated.path) as normalized:
                self.assertEqual(normalized.mode, "RGB")
                self.assertEqual(normalized.format, "PNG")

    def test_percentage_crop_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            image_path = _varied_image(tmp_path / "source.png", (100, 100))
            config = replace(
                load_config(CONFIG_PATH),
                image_width=80,
                image_height=80,
                trim_top_percent=10.0,
                trim_right_percent=10.0,
                trim_bottom_percent=10.0,
                trim_left_percent=10.0,
                detect_light_border=False,
                maximum_auto_trim_percent=20.0,
            )

            sanitized = sanitize_generated_art(image_path, tmp_path / "staging", config)

            self.assertEqual((sanitized.width, sanitized.height), (80, 80))
            self.assertEqual((sanitized.trim.top, sanitized.trim.right, sanitized.trim.bottom, sanitized.trim.left), (10, 10, 10, 10))

    def test_bottom_caption_margin_removal_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            image_path = _image_with_margin(tmp_path / "caption.png", bottom=24)
            config = replace(
                load_config(CONFIG_PATH),
                image_width=100,
                image_height=100,
                trim_top_percent=0.0,
                trim_right_percent=0.0,
                trim_bottom_percent=0.0,
                trim_left_percent=0.0,
                detect_light_border=True,
                maximum_auto_trim_percent=10.0,
            )

            sanitized = sanitize_generated_art(image_path, tmp_path / "staging", config)

            self.assertEqual(sanitized.trim.bottom, 16)
            self.assertEqual(sanitized.height, 144)

    def test_light_border_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            image_path = _image_with_margin(tmp_path / "border.png", top=12, right=12, bottom=12, left=12)
            config = replace(
                load_config(CONFIG_PATH),
                image_width=100,
                image_height=100,
                trim_top_percent=0.0,
                trim_right_percent=0.0,
                trim_bottom_percent=0.0,
                trim_left_percent=0.0,
                detect_light_border=True,
                maximum_auto_trim_percent=10.0,
            )

            sanitized = sanitize_generated_art(image_path, tmp_path / "staging", config)

            self.assertEqual(sanitized.trim.top, 12)
            self.assertEqual(sanitized.trim.right, 12)
            self.assertEqual(sanitized.trim.bottom, 12)
            self.assertEqual(sanitized.trim.left, 12)

    def test_maximum_trim_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            image_path = _image_with_margin(tmp_path / "wide-border.png", top=40, right=40, bottom=40, left=40)
            config = replace(
                load_config(CONFIG_PATH),
                image_width=100,
                image_height=100,
                trim_top_percent=3.0,
                trim_right_percent=3.0,
                trim_bottom_percent=3.0,
                trim_left_percent=3.0,
                detect_light_border=True,
                maximum_auto_trim_percent=10.0,
            )

            sanitized = sanitize_generated_art(image_path, tmp_path / "staging", config)

            self.assertEqual(sanitized.trim.top, 16)
            self.assertEqual(sanitized.trim.right, 16)
            self.assertEqual(sanitized.trim.bottom, 16)
            self.assertEqual(sanitized.trim.left, 16)

    def test_invalid_percentage_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            image_path = _varied_image(tmp_path / "source.png", (120, 120))
            config = replace(load_config(CONFIG_PATH), trim_left_percent=-1.0)

            with self.assertRaises(SanitizationError):
                sanitize_generated_art(image_path, tmp_path / "staging", config)

    def test_minimum_dimensions_after_crop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            image_path = _varied_image(tmp_path / "source.png", (120, 120))
            config = replace(
                load_config(CONFIG_PATH),
                image_width=100,
                image_height=100,
                trim_top_percent=20.0,
                trim_right_percent=20.0,
                trim_bottom_percent=20.0,
                trim_left_percent=20.0,
                maximum_auto_trim_percent=40.0,
                detect_light_border=False,
            )

            with self.assertRaises(SanitizationError):
                sanitize_generated_art(image_path, tmp_path / "staging", config)

    def test_deterministic_sanitized_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            image_path = _image_with_margin(tmp_path / "border.png", top=10, right=8, bottom=14, left=6)
            config = replace(load_config(CONFIG_PATH), image_width=100, image_height=100)

            first = sanitize_generated_art(image_path, tmp_path / "first", config)
            second = sanitize_generated_art(image_path, tmp_path / "second", config)

            self.assertEqual(calculate_sha256(first.path), calculate_sha256(second.path))

    def test_manifest_sha_and_dimensions_match_sanitized_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            image_path = _image_with_margin(tmp_path / "border.png", top=10, right=10, bottom=20, left=10)
            config = replace(
                load_config(CONFIG_PATH),
                image_width=100,
                image_height=100,
                archive_directory=str(tmp_path / "archive"),
                trim_top_percent=0.0,
                trim_right_percent=0.0,
                trim_bottom_percent=0.0,
                trim_left_percent=0.0,
                detect_light_border=True,
                maximum_auto_trim_percent=20.0,
            )
            sanitized = sanitize_generated_art(image_path, tmp_path / "staging", config)
            validated = validate_and_normalize_image(
                sanitized.path,
                tmp_path / "staging",
                minimum_width=config.image_width,
                minimum_height=config.image_height,
            )
            manifest = build_manifest(
                workflow_name="wf",
                workflow_version="1",
                prompt_summary="summary",
                seed=1,
                source_width=validated.width,
                source_height=validated.height,
                sha256=validated.sha256,
                weather_scene="humid",
            )
            manifest_path = write_manifest(tmp_path / "staging" / "manifest.json", manifest)
            archive_path = archive_generation(
                config,
                image_path,
                sanitized,
                validated,
                manifest_path,
                build_prompts(load_forecast(config.forecast_json_path), "humid", 1),
                {},
                "humid",
                1,
            )

            self.assertEqual(manifest.source_width, sanitized.width)
            self.assertEqual(manifest.source_height, sanitized.height)
            self.assertEqual(manifest.sha256, calculate_sha256(validated.path))
            self.assertTrue((archive_path / "original-generated.png").exists())
            self.assertTrue((archive_path / "sanitized-base-art.png").exists())

    def test_manifest_sha_consistency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.png"
            image = Image.new("RGB", (80, 80))
            pixels = image.load()
            for y in range(80):
                for x in range(80):
                    pixels[x, y] = (x * 3 % 255, y * 4 % 255, (x + y) % 255)
            image.save(path)
            sha = calculate_sha256(path)
            manifest = build_manifest(
                workflow_name="wf",
                workflow_version="1",
                prompt_summary="summary",
                seed=1,
                source_width=80,
                source_height=80,
                sha256=sha,
                weather_scene="humid",
            )
            manifest_path = write_manifest(Path(tmp) / "manifest.json", manifest)

            self.assertEqual(load_manifest(manifest_path).sha256, sha)

    def test_scp_command_construction(self) -> None:
        config = load_config(CONFIG_PATH)

        command = build_scp_command(config, "local.png", "art/inbox/base-art.next.png")

        self.assertEqual(command[0], "scp")
        self.assertIn("local.png", command)
        self.assertTrue(command[-1].endswith(":art/inbox/base-art.next.png"))

    def test_ssh_ingest_command_construction(self) -> None:
        config = load_config(CONFIG_PATH)

        command = build_ssh_ingest_command(config)

        self.assertEqual(command[0], "ssh")
        self.assertIn("-m weatherplate ingest", command[-1])
        self.assertIn("--image art/inbox/base-art.next.png", command[-1])

    def test_ssh_render_command_construction(self) -> None:
        config = load_config(CONFIG_PATH)

        command = build_ssh_render_command(config)

        self.assertEqual(command[0], "ssh")
        self.assertIn("-m weatherplate render", command[-1])
        self.assertIn("--mode composite", command[-1])

    def test_publish_aborts_when_scp_fails(self) -> None:
        config = load_config(CONFIG_PATH)
        calls = []

        def runner(command, capture_output, text):
            calls.append(command)
            return SimpleNamespace(returncode=1, stdout="", stderr="scp failed")

        with self.assertRaises(PublishError):
            publish_to_pi(config, "image.png", "manifest.json", runner=runner)

        self.assertEqual(len(calls), 1)

    def test_publish_aborts_when_ingest_fails(self) -> None:
        config = load_config(CONFIG_PATH)
        calls = []
        codes = iter([0, 0, 1])

        def runner(command, capture_output, text):
            calls.append(command)
            return SimpleNamespace(returncode=next(codes), stdout="", stderr="")

        with self.assertRaises(PublishError):
            publish_to_pi(config, "image.png", "manifest.json", runner=runner)

        self.assertEqual(len(calls), 3)
        self.assertIn("ingest", calls[-1][-1])

    def test_render_is_not_called_after_failed_ingest(self) -> None:
        config = load_config(CONFIG_PATH)
        calls = []
        codes = iter([0, 0, 1])

        def runner(command, capture_output, text):
            calls.append(command)
            return SimpleNamespace(returncode=next(codes), stdout="", stderr="")

        with self.assertRaises(PublishError):
            publish_to_pi(config, "image.png", "manifest.json", runner=runner)

        self.assertFalse(any("-m weatherplate render" in call[-1] for call in calls))

    def test_dry_run_performs_no_http_requests(self) -> None:
        with patch("requests.sessions.Session.request", side_effect=AssertionError("HTTP called")):
            with contextlib.redirect_stdout(io.StringIO()):
                dry_run(CONFIG_PATH)

    def test_dry_run_performs_no_subprocess_calls(self) -> None:
        with patch("subprocess.run", side_effect=AssertionError("subprocess called")):
            with contextlib.redirect_stdout(io.StringIO()):
                dry_run(CONFIG_PATH)


def _varied_image(path: Path, size: tuple[int, int]) -> Path:
    image = Image.new("RGB", size)
    pixels = image.load()
    for y in range(size[1]):
        for x in range(size[0]):
            pixels[x, y] = (
                (30 + x * 3 + y) % 255,
                (60 + y * 5 + x) % 255,
                (90 + x * 2 + y * 2) % 255,
            )
    image.save(path, format="PNG", optimize=False, compress_level=9)
    return path


def _image_with_margin(
    path: Path,
    *,
    top: int = 0,
    right: int = 0,
    bottom: int = 0,
    left: int = 0,
    size: tuple[int, int] = (160, 160),
) -> Path:
    image = Image.new("RGB", size, (242, 238, 220))
    pixels = image.load()
    for y in range(top, size[1] - bottom):
        for x in range(left, size[0] - right):
            pixels[x, y] = (
                (45 + x * 2 + y) % 180,
                (70 + y * 3 + x) % 170,
                (85 + x + y * 2) % 165,
            )
    image.save(path, format="PNG", optimize=False, compress_level=9)
    return path


if __name__ == "__main__":
    unittest.main()
