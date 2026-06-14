from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from weatherplate.config import load_weather_data
from weatherplate.models import PlateConfig
from weatherplate.renderers.atmospheric_plate import (
    AtmosphericPlateRenderer,
    SCENE_MODES,
    _cover_crop_box,
    _layout,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_base_art(path: Path, size: tuple[int, int] = (420, 240)) -> Path:
    image = Image.new("RGB", size)
    pixels = image.load()
    for y in range(size[1]):
        for x in range(size[0]):
            pixels[x, y] = (
                70 + (x * 90 // max(1, size[0] - 1)),
                95 + (y * 70 // max(1, size[1] - 1)),
                105 + ((x + y) * 45 // max(1, size[0] + size[1] - 2)),
            )
    image.save(path, format="PNG", optimize=False, compress_level=9)
    return path


def _make_textured_art(path: Path, size: tuple[int, int] = (420, 300)) -> Path:
    image = Image.new("RGB", size)
    pixels = image.load()
    width, height = size
    for y in range(height):
        for x in range(width):
            if y < height * 0.48:
                # Bright cloud/highlight area with gradients and high-frequency texture.
                wave = ((x * 7 + y * 5) % 31) - 15
                r = 214 + x * 22 // width + wave // 3
                g = 207 + y * 18 // height + wave // 4
                b = 188 + (x + y) * 16 // (width + height) + wave // 5
            elif y > height * 0.70:
                # Dark foreground with subtle texture and color variation.
                wave = ((x * 11 + y * 13) % 37) - 18
                r = 42 + x * 18 // width + wave // 5
                g = 70 + y * 24 // height + wave // 4
                b = 55 + (x + y) * 16 // (width + height) + wave // 6
            else:
                wave = ((x * 5 + y * 9) % 29) - 14
                r = 92 + x * 32 // width + wave // 4
                g = 128 + y * 28 // height + wave // 4
                b = 122 + (x + y) * 22 // (width + height) + wave // 5
            pixels[x, y] = (
                max(0, min(255, r)),
                max(0, min(255, g)),
                max(0, min(255, b)),
            )
    image.save(path, format="PNG", optimize=False, compress_level=9)
    return path


def _luminance_array(image: Image.Image) -> np.ndarray:
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    return pixels[:, :, 0] * 0.2126 + pixels[:, :, 1] * 0.7152 + pixels[:, :, 2] * 0.0722


def _unique_color_count(image: Image.Image) -> int:
    pixels = np.asarray(image.convert("RGB")).reshape((-1, 3))
    return int(np.unique(pixels, axis=0).shape[0])


class RendererTests(unittest.TestCase):
    def test_scene_mode_selection_is_deterministic(self) -> None:
        weather = load_weather_data(PROJECT_ROOT / "examples" / "bluffton-sample.json")
        config = PlateConfig(seed=42)
        renderer = AtmosphericPlateRenderer(config.palette_name)

        first = renderer._select_scene_mode(weather, config)
        second = renderer._select_scene_mode(weather, config)

        self.assertEqual(first, second)
        self.assertIn(first, SCENE_MODES)
        self.assertIn(first, {"humid", "storm_building"})

    def test_cloud_polygon_generation_is_deterministic(self) -> None:
        renderer = AtmosphericPlateRenderer("lowcountry")
        first = renderer._generate_cloud_polygon(
            np.random.default_rng(1234),
            center=(240, 120),
            radius_x=90,
            radius_y=42,
            point_count=40,
            roughness=0.22,
            phase_bias=0.3,
        )
        second = renderer._generate_cloud_polygon(
            np.random.default_rng(1234),
            center=(240, 120),
            radius_x=90,
            radius_y=42,
            point_count=40,
            roughness=0.22,
            phase_bias=0.3,
        )

        self.assertEqual(first, second)

    def test_cloud_polygon_has_nontrivial_unique_contour(self) -> None:
        renderer = AtmosphericPlateRenderer("lowcountry")
        points = renderer._generate_cloud_polygon(
            np.random.default_rng(9876),
            center=(240, 120),
            radius_x=90,
            radius_y=42,
            point_count=44,
            roughness=0.24,
            phase_bias=1.1,
        )

        self.assertGreater(len(set(points)), 32)

    def test_rendered_png_exists_has_dimensions_and_is_rgb(self) -> None:
        weather = load_weather_data(PROJECT_ROOT / "examples" / "bluffton-sample.json")

        with tempfile.TemporaryDirectory() as tmp:
            output_path = Path(tmp) / "plate.png"
            config = PlateConfig(
                width=640,
                height=480,
                output_path=str(output_path),
                render_mode="procedural",
                seed=42,
            )
            renderer = AtmosphericPlateRenderer(config.palette_name)
            renderer.render_to_file(weather, config)

            self.assertTrue(output_path.exists())
            with Image.open(output_path) as image:
                self.assertEqual(image.size, (640, 480))
                self.assertEqual(image.mode, "RGB")

    def test_procedural_mode_still_functions(self) -> None:
        weather = load_weather_data(PROJECT_ROOT / "examples" / "bluffton-sample.json")

        with tempfile.TemporaryDirectory() as tmp:
            output_path = Path(tmp) / "procedural.png"
            config = PlateConfig(
                width=640,
                height=480,
                output_path=str(output_path),
                render_mode="procedural",
                seed=42,
            )
            renderer = AtmosphericPlateRenderer(config.palette_name)
            renderer.render_to_file(weather, config)

            self.assertTrue(output_path.exists())
            with Image.open(output_path) as image:
                self.assertEqual(image.size, (640, 480))
                self.assertEqual(image.mode, "RGB")

    def test_composite_output_dimensions_and_rgb(self) -> None:
        weather = load_weather_data(PROJECT_ROOT / "examples" / "bluffton-sample.json")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base_art = _make_base_art(tmp_path / "base.png")
            output_path = tmp_path / "composite.png"
            config = PlateConfig(
                width=640,
                height=480,
                output_path=str(output_path),
                render_mode="composite",
                base_image_path=str(base_art),
                minimum_base_width=1,
                minimum_base_height=1,
                seed=42,
            )
            renderer = AtmosphericPlateRenderer(config.palette_name)
            renderer.render_to_file(weather, config)

            self.assertTrue(output_path.exists())
            with Image.open(output_path) as image:
                self.assertEqual(image.size, (640, 480))
                self.assertEqual(image.mode, "RGB")

    def test_composite_rendering_is_byte_deterministic(self) -> None:
        weather = load_weather_data(PROJECT_ROOT / "examples" / "bluffton-sample.json")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base_art = _make_base_art(tmp_path / "base.png", size=(360, 500))
            first = tmp_path / "first.png"
            second = tmp_path / "second.png"
            base = {
                "width": 640,
                "height": 480,
                "render_mode": "composite",
                "base_image_path": str(base_art),
                "minimum_base_width": 1,
                "minimum_base_height": 1,
                "seed": 7,
            }
            renderer = AtmosphericPlateRenderer("lowcountry")
            renderer.render_to_file(weather, PlateConfig(output_path=str(first), **base))
            renderer.render_to_file(weather, PlateConfig(output_path=str(second), **base))

            self.assertEqual(_sha256(first), _sha256(second))

    def test_preserve_mode_retains_bright_region_luminance_variance(self) -> None:
        renderer = AtmosphericPlateRenderer("lowcountry")
        with tempfile.TemporaryDirectory() as tmp:
            base = _make_textured_art(Path(tmp) / "textured.png")
            source = Image.open(base)
            cropped = renderer._cover_crop_base_art(source, (320, 220), 0.5, 0.5)
            preserved = renderer._process_base_art(cropped, renderer.palette, "preserve", 0.0)
            source_luma = _luminance_array(cropped.crop((0, 0, 320, 90)))
            preserved_luma = _luminance_array(preserved.crop((0, 0, 320, 90)))

            self.assertGreater(preserved_luma.std(), source_luma.std() * 0.98)

    def test_preserve_mode_does_not_reduce_unique_colors_excessively(self) -> None:
        renderer = AtmosphericPlateRenderer("lowcountry")
        with tempfile.TemporaryDirectory() as tmp:
            base = _make_textured_art(Path(tmp) / "textured.png")
            source = Image.open(base)
            cropped = renderer._cover_crop_base_art(source, (320, 220), 0.5, 0.5)
            preserved = renderer._process_base_art(cropped, renderer.palette, "preserve", 0.0)

            self.assertGreaterEqual(
                _unique_color_count(preserved),
                int(_unique_color_count(cropped) * 0.98),
            )

    def test_preserve_mode_art_region_stays_close_to_cropped_source(self) -> None:
        weather = load_weather_data(PROJECT_ROOT / "examples" / "bluffton-sample.json")
        renderer = AtmosphericPlateRenderer("lowcountry")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base = _make_textured_art(tmp_path / "textured.png")
            output = tmp_path / "plate.png"
            config = PlateConfig(
                width=640,
                height=480,
                output_path=str(output),
                render_mode="composite",
                base_image_path=str(base),
                artwork_processing="preserve",
                color_grade_strength=0.0,
                weather_overlay_strength=0.0,
                paper_texture_strength=0.0,
                minimum_base_width=1,
                minimum_base_height=1,
            )
            renderer.render_to_file(weather, config)

            panel = _layout(config.width, config.height)["panel"]
            assert isinstance(panel, tuple)
            x0, y0, x1, y1 = panel
            with Image.open(output) as rendered, Image.open(base) as source:
                art_region = rendered.crop((x0 + 3, y0 + 3, x1 - 3, y1 - 3))
                cropped = renderer._cover_crop_base_art(source, (x1 - x0, y1 - y0), 0.5, 0.55)
                cropped_inner = cropped.crop((3, 3, cropped.width - 3, cropped.height - 3))
                delta = np.abs(
                    np.asarray(art_region, dtype=np.int16)
                    - np.asarray(cropped_inner, dtype=np.int16)
                )

            self.assertLess(delta.mean(), 0.6)

    def test_grade_mode_retains_highlight_luminance_standard_deviation(self) -> None:
        renderer = AtmosphericPlateRenderer("lowcountry")
        with tempfile.TemporaryDirectory() as tmp:
            base = _make_textured_art(Path(tmp) / "textured.png")
            source = Image.open(base)
            cropped = renderer._cover_crop_base_art(source, (320, 220), 0.5, 0.5)
            graded = renderer._process_base_art(cropped, renderer.palette, "grade", 0.25)
            source_luma = _luminance_array(cropped.crop((0, 0, 320, 90)))
            graded_luma = _luminance_array(graded.crop((0, 0, 320, 90)))

            self.assertGreaterEqual(graded_luma.std(), source_luma.std() * 0.90)

    def test_palette_preview_may_reduce_colors_but_is_not_default(self) -> None:
        renderer = AtmosphericPlateRenderer("lowcountry")
        with tempfile.TemporaryDirectory() as tmp:
            base = _make_textured_art(Path(tmp) / "textured.png")
            source = Image.open(base)
            cropped = renderer._cover_crop_base_art(source, (320, 220), 0.5, 0.5)
            preview = renderer._process_base_art(cropped, renderer.palette, "palette_preview", 1.0)

            self.assertEqual(PlateConfig().artwork_processing, "preserve")
            self.assertLess(_unique_color_count(preview), _unique_color_count(cropped))

    def test_decorative_frame_colors_remain_palette_controlled(self) -> None:
        weather = load_weather_data(PROJECT_ROOT / "examples" / "bluffton-sample.json")
        renderer = AtmosphericPlateRenderer("lowcountry")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base = _make_textured_art(tmp_path / "textured.png")
            output = tmp_path / "plate.png"
            config = PlateConfig(
                width=640,
                height=480,
                output_path=str(output),
                render_mode="composite",
                base_image_path=str(base),
                artwork_processing="preserve",
                color_grade_strength=0.0,
                minimum_base_width=1,
                minimum_base_height=1,
            )
            renderer.render_to_file(weather, config)

            outer = _layout(config.width, config.height)["outer"]
            assert isinstance(outer, tuple)
            with Image.open(output) as image:
                sampled = image.getpixel((outer[0], outer[1]))

            self.assertEqual(sampled, renderer.palette.charcoal)

    def test_save_artwork_stages_writes_diagnostics(self) -> None:
        weather = load_weather_data(PROJECT_ROOT / "examples" / "bluffton-sample.json")
        renderer = AtmosphericPlateRenderer("lowcountry")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base = _make_textured_art(tmp_path / "textured.png")
            debug_dir = tmp_path / "debug"
            config = PlateConfig(
                width=640,
                height=480,
                output_path=str(tmp_path / "plate.png"),
                render_mode="composite",
                base_image_path=str(base),
                artwork_processing="preserve",
                color_grade_strength=0.0,
                save_artwork_stages=str(debug_dir),
                minimum_base_width=1,
                minimum_base_height=1,
            )
            renderer.render_to_file(weather, config)

            self.assertTrue((debug_dir / "01-source.png").exists())
            self.assertTrue((debug_dir / "02-cropped.png").exists())
            self.assertTrue((debug_dir / "03-graded.png").exists())
            self.assertTrue((debug_dir / "04-composited.png").exists())

    def test_composite_falls_back_to_procedural_when_no_artwork_exists(self) -> None:
        weather = load_weather_data(PROJECT_ROOT / "examples" / "bluffton-sample.json")
        renderer = AtmosphericPlateRenderer("lowcountry")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            composite_output = tmp_path / "composite-fallback.png"
            procedural_output = tmp_path / "procedural.png"
            composite_config = PlateConfig(
                width=640,
                height=480,
                output_path=str(composite_output),
                render_mode="composite",
                base_image_path=str(tmp_path / "art" / "current" / "base-art.png"),
            )
            procedural_config = PlateConfig(
                width=640,
                height=480,
                output_path=str(procedural_output),
                render_mode="procedural",
            )

            renderer.render_to_file(weather, composite_config)
            renderer.render_to_file(weather, procedural_config)

            self.assertTrue(composite_output.exists())
            self.assertEqual(_sha256(composite_output), _sha256(procedural_output))

    def test_cover_crop_box_preserves_target_aspect_ratio(self) -> None:
        crop = _cover_crop_box(
            source_size=(400, 100),
            target_size=(100, 100),
            anchor_x=0.5,
            anchor_y=0.5,
        )

        self.assertEqual(crop, (150, 0, 250, 100))
        self.assertEqual((crop[2] - crop[0]) / (crop[3] - crop[1]), 1.0)

    def test_rendering_is_byte_deterministic(self) -> None:
        weather = load_weather_data(PROJECT_ROOT / "examples" / "bluffton-sample.json")

        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.png"
            second = Path(tmp) / "second.png"
            base = {
                "width": 640,
                "height": 480,
                "render_mode": "procedural",
                "seed": 7,
            }
            renderer = AtmosphericPlateRenderer("lowcountry")
            renderer.render_to_file(weather, PlateConfig(output_path=str(first), **base))
            renderer.render_to_file(weather, PlateConfig(output_path=str(second), **base))

            self.assertEqual(_sha256(first), _sha256(second))


if __name__ == "__main__":
    unittest.main()
