from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from weatherplate.models import PlateConfig, WeatherData
from weatherplate.palette import Palette, get_palette


SCENE_MODES = ("clear", "humid", "overcast", "storm_building", "post_storm", "evening")


class AtmosphericPlateRenderer:
    """Deterministic prototype renderer for the Lowcountry atmospheric plate."""

    def __init__(self, palette_name: str = "lowcountry") -> None:
        self.palette = get_palette(palette_name)

    def render_to_file(self, weather: WeatherData, config: PlateConfig) -> Path:
        image = self.render(weather, config)
        output_path = Path(config.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path, format="PNG", optimize=False, compress_level=9)
        return output_path

    def render(self, weather: WeatherData, config: PlateConfig) -> Image.Image:
        if config.width < 320 or config.height < 240:
            raise ValueError("Plate dimensions must be at least 320x240 pixels.")

        if config.render_mode == "procedural":
            return self._render_procedural(weather, config)
        if config.render_mode == "composite":
            return self._render_composite(weather, config)
        raise ValueError("Plate render_mode must be 'composite' or 'procedural'.")

    def _render_procedural(self, weather: WeatherData, config: PlateConfig) -> Image.Image:
        palette = get_palette(config.palette_name)
        seed = _stable_seed(config.seed, weather)
        rng = np.random.default_rng(seed)
        scene_mode = self._select_scene_mode(weather, config)

        image = Image.new("RGB", (config.width, config.height), palette.warm_ivory)
        draw = ImageDraw.Draw(image)
        layout = _layout(config.width, config.height)

        self._draw_paper_texture(
            draw,
            rng,
            image.size,
            palette,
            strength=max(0.0, min(1.0, config.paper_texture_strength)),
        )
        self._draw_borders(draw, layout, palette)
        self._draw_art_panel(image, draw, rng, layout, weather, palette, scene_mode)
        self._draw_metadata_rail(draw, layout, weather, config, palette, scene_mode)
        self._draw_title_band(draw, layout, weather, config, palette)

        return image.convert("RGB")

    def _render_composite(self, weather: WeatherData, config: PlateConfig) -> Image.Image:
        palette = get_palette(config.palette_name)
        seed = _stable_seed(config.seed, weather)
        rng = np.random.default_rng(seed)
        scene_mode = self._select_scene_mode(weather, config)
        base_art_path = self._resolve_composite_base_art(config)
        if base_art_path is None:
            print(
                "weatherplate: composite base art unavailable; using procedural fallback",
                file=sys.stderr,
            )
            return self._render_procedural(weather, config)

        image = Image.new("RGB", (config.width, config.height), palette.warm_ivory)
        draw = ImageDraw.Draw(image)
        layout = _layout(config.width, config.height)

        self._draw_paper_texture(
            draw,
            rng,
            image.size,
            palette,
            strength=max(0.0, min(1.0, config.paper_texture_strength)),
        )
        self._draw_borders(draw, layout, palette)
        self._draw_composite_art_panel(
            image,
            draw,
            rng,
            layout,
            weather,
            config,
            palette,
            scene_mode,
            base_art_path,
        )
        self._draw_metadata_rail(draw, layout, weather, config, palette, scene_mode)
        self._draw_title_band(draw, layout, weather, config, palette)
        if config.save_artwork_stages:
            _save_debug_stage(config.save_artwork_stages, "04-composited.png", image)

        return image.convert("RGB")

    def _resolve_composite_base_art(self, config: PlateConfig) -> Path | None:
        requested = Path(config.base_image_path or "art/current/base-art.png")
        if self._base_art_is_valid(requested, config):
            return requested

        archive_dir = requested.parent.parent / "archive"
        for candidate in _latest_archive_images(archive_dir):
            if self._base_art_is_valid(candidate, config):
                print(
                    f"weatherplate: using archived composite base art: {candidate}",
                    file=sys.stderr,
                )
                return candidate

        return None

    def _base_art_is_valid(self, path: Path, config: PlateConfig) -> bool:
        if not path.exists() or not path.is_file():
            return False
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image.load()
                width, height = image.size
        except OSError:
            return False
        return width >= config.minimum_base_width and height >= config.minimum_base_height

    def _select_scene_mode(self, weather: WeatherData, config: PlateConfig) -> str:
        seed = _stable_seed(config.seed, weather)
        roll = ((seed >> 9) % 1000) / 1000
        cloud = max(0, min(100, weather.cloud_cover_percent))
        humidity = max(0, min(100, weather.humidity_percent))
        rain = max(0, min(100, weather.precipitation_probability_percent))
        pressure = weather.pressure_hpa
        observation = _parse_datetime(weather.observation_time)

        if observation is not None and (observation.hour >= 18 or observation.hour < 5):
            return "evening" if roll < 0.82 else "humid"
        if not _is_daytime(weather):
            return "evening"
        if rain >= 55 or (cloud >= 74 and pressure < 1012.0):
            return "storm_building" if roll < 0.78 else "overcast"
        if humidity >= 70 and cloud >= 45:
            return "humid" if roll < 0.78 else "storm_building"
        if cloud >= 68:
            return "overcast" if roll < 0.72 else "storm_building"
        if pressure > 1018.0 and rain <= 22:
            return "post_storm" if roll < 0.58 else "clear"
        if cloud <= 28 and rain <= 18:
            return "clear" if roll < 0.86 else "post_storm"
        return SCENE_MODES[int(roll * len(SCENE_MODES)) % len(SCENE_MODES)]

    def _draw_paper_texture(
        self,
        draw: ImageDraw.ImageDraw,
        rng: np.random.Generator,
        size: tuple[int, int],
        palette: Palette,
        strength: float = 1.0,
    ) -> None:
        if strength <= 0:
            return
        strength = max(0.0, min(1.0, strength))
        width, height = size
        area = width * height
        fiber_count = int(max(170, area // 5200) * strength)
        speck_count = int(max(210, area // 4800) * strength)
        fragment_count = int(max(70, area // 14000) * strength)

        for _ in range(fiber_count):
            x = int(rng.integers(0, width))
            y = int(rng.integers(0, height))
            length = int(rng.integers(9, 44))
            slope = int(rng.integers(-3, 4))
            color = _mix(palette.ochre, palette.warm_ivory, 0.70 + rng.random() * 0.12)
            if rng.random() < 0.18:
                color = _mix(palette.muted_blue_gray, palette.warm_ivory, 0.78)
            draw.line((x, y, min(width, x + length), y + slope), fill=color, width=1)

        for _ in range(speck_count):
            x = int(rng.integers(0, width))
            y = int(rng.integers(0, height))
            color = palette.ochre if rng.random() < 0.55 else palette.muted_blue_gray
            color = _mix(color, palette.warm_ivory, 0.54 + rng.random() * 0.28)
            draw.point((x, y), fill=color)

        for _ in range(fragment_count):
            x = int(rng.integers(0, width))
            y = int(rng.integers(0, height))
            length = int(rng.integers(18, 90))
            lift = int(rng.integers(-9, 10))
            color = _mix(palette.rust_red if rng.random() < 0.25 else palette.ochre, palette.warm_ivory, 0.76)
            if rng.random() < 0.5:
                _draw_broken_line(draw, [(x, y), (min(width, x + length), y + lift)], color, 1, 12, 0)
            else:
                arc = [
                    (x + step, y + int(math.sin(step / max(8, length) * math.pi) * lift))
                    for step in range(0, length, max(8, length // 5))
                ]
                _draw_broken_line(draw, arc, color, 1, 10, 0)

    def _draw_borders(
        self,
        draw: ImageDraw.ImageDraw,
        layout: dict[str, tuple[int, int, int, int] | int | float],
        palette: Palette,
    ) -> None:
        outer = _rect(layout["outer"])
        inner = _rect(layout["inner"])
        line = int(layout["line"])
        draw.rectangle(outer, outline=palette.charcoal, width=max(2, line))
        draw.rectangle(inner, outline=palette.ochre, width=max(2, line))

    def _draw_art_panel(
        self,
        image: Image.Image,
        draw: ImageDraw.ImageDraw,
        rng: np.random.Generator,
        layout: dict[str, tuple[int, int, int, int] | int | float],
        weather: WeatherData,
        palette: Palette,
        scene_mode: str,
    ) -> None:
        panel = _rect(layout["panel"])
        line = int(layout["line"])
        draw.rectangle(panel, outline=palette.charcoal, width=max(2, line))

        self._draw_sky_texture(draw, rng, panel, palette, scene_mode)
        self._draw_weather_lines(draw, rng, panel, weather, palette, scene_mode, layer="back")
        self._draw_weather_disk(draw, rng, panel, weather, palette, scene_mode)
        self._draw_cloud_field(image, draw, rng, panel, weather, palette, scene_mode)
        self._draw_weather_lines(draw, rng, panel, weather, palette, scene_mode, layer="front")
        self._draw_marsh(draw, rng, panel, weather, palette, scene_mode)

        draw.rectangle(panel, outline=palette.charcoal, width=max(2, line))

    def _draw_composite_art_panel(
        self,
        image: Image.Image,
        draw: ImageDraw.ImageDraw,
        rng: np.random.Generator,
        layout: dict[str, tuple[int, int, int, int] | int | float],
        weather: WeatherData,
        config: PlateConfig,
        palette: Palette,
        scene_mode: str,
        base_art_path: Path,
    ) -> None:
        panel = _rect(layout["panel"])
        line = int(layout["line"])
        x0, y0, x1, y1 = panel
        panel_size = (x1 - x0, y1 - y0)
        base_art = self._load_base_art(base_art_path)
        if config.save_artwork_stages:
            _save_debug_stage(config.save_artwork_stages, "01-source.png", base_art)
        cropped = self._cover_crop_base_art(
            base_art,
            panel_size,
            config.crop_anchor_x,
            config.crop_anchor_y,
        )
        if config.save_artwork_stages:
            _save_debug_stage(config.save_artwork_stages, "02-cropped.png", cropped)
        processed = self._process_base_art(
            cropped,
            palette,
            config.artwork_processing,
            max(0.0, min(1.0, config.color_grade_strength)),
        )
        if config.save_artwork_stages:
            _save_debug_stage(config.save_artwork_stages, "03-graded.png", processed)

        image.paste(processed, (x0, y0))
        self._draw_panel_paper_texture(
            draw,
            rng,
            panel,
            palette,
            max(0.0, min(1.0, config.paper_texture_strength)),
        )
        self._draw_weather_lines(
            draw,
            rng,
            panel,
            weather,
            palette,
            scene_mode,
            layer="back",
            strength=max(0.0, min(1.0, config.weather_overlay_strength)) * 0.55,
        )
        draw.rectangle(panel, outline=palette.charcoal, width=max(2, line))

    def _load_base_art(self, path: str | Path) -> Image.Image:
        if not path:
            raise ValueError("--base-image is required for composite mode.")
        base_path = Path(path)
        if not base_path.exists():
            raise FileNotFoundError(f"Base image not found: {base_path}")
        with Image.open(base_path) as base_image:
            return base_image.convert("RGB")

    def _cover_crop_base_art(
        self,
        image: Image.Image,
        target_size: tuple[int, int],
        anchor_x: float,
        anchor_y: float,
    ) -> Image.Image:
        crop_box = _cover_crop_box(
            image.size,
            target_size,
            max(0.0, min(1.0, anchor_x)),
            max(0.0, min(1.0, anchor_y)),
        )
        cropped = image.crop(crop_box)
        return cropped.resize(target_size, Image.Resampling.LANCZOS).convert("RGB")

    def _process_base_art(
        self,
        image: Image.Image,
        palette: Palette,
        mode: str,
        strength: float,
    ) -> Image.Image:
        if mode == "preserve":
            return image.convert("RGB")
        if mode == "grade":
            return self._grade_base_art(image, strength)
        if mode == "palette_preview":
            return self._palette_preview_base_art(image, palette, strength)
        raise ValueError("artwork_processing must be preserve, grade, or palette_preview.")

    def _grade_base_art(self, image: Image.Image, strength: float) -> Image.Image:
        if strength <= 0:
            return image.convert("RGB")

        pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
        strength = min(0.25, max(0.0, strength))
        matrix = np.array(
            [
                [1.018, 0.004, -0.010],
                [0.000, 1.008, 0.000],
                [-0.012, 0.010, 1.012],
            ],
            dtype=np.float32,
        )
        shifted = pixels @ matrix.T
        shifted[:, :, 0] += 2.0
        shifted[:, :, 1] += 0.8
        shifted[:, :, 2] -= 1.2

        original_luminance = _rgb_luminance_array(pixels)
        shifted_luminance = _rgb_luminance_array(shifted)
        scale = original_luminance / np.maximum(shifted_luminance, 1.0)
        luminance_preserved = shifted * scale[:, :, None]
        # Blend toward the luminance-preserved grade; original detail remains dominant.
        graded = pixels * (1.0 - strength) + luminance_preserved * strength
        return Image.fromarray(np.clip(graded, 0, 255).astype(np.uint8), mode="RGB")

    def _palette_preview_base_art(
        self,
        image: Image.Image,
        palette: Palette,
        strength: float,
    ) -> Image.Image:
        colors = np.array(
            [
                palette.warm_ivory,
                palette.charcoal,
                palette.muted_blue_gray,
                palette.marsh_green,
                palette.ochre,
                palette.rust_red,
                palette.muted_teal,
            ],
            dtype=np.float32,
        )
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
        flat = pixels.reshape((-1, 3))
        distances = ((flat[:, None, :] - colors[None, :, :]) ** 2).sum(axis=2)
        nearest = colors[np.argmin(distances, axis=1)].reshape(pixels.shape)
        strength = max(0.0, min(1.0, strength if strength > 0 else 1.0))
        preview = pixels * (1.0 - strength) + nearest * strength
        return Image.fromarray(np.clip(preview, 0, 255).astype(np.uint8), mode="RGB")

    def _draw_panel_paper_texture(
        self,
        draw: ImageDraw.ImageDraw,
        rng: np.random.Generator,
        panel: tuple[int, int, int, int],
        palette: Palette,
        strength: float,
    ) -> None:
        if strength <= 0:
            return
        x0, y0, x1, y1 = panel
        width = x1 - x0
        height = y1 - y0
        count = int(max(45, width * height // 18000) * strength)
        for _ in range(count):
            x = int(rng.integers(x0 + 4, x1 - 4))
            y = int(rng.integers(y0 + 4, y1 - 4))
            length = int(rng.integers(max(8, width // 90), max(12, width // 22)))
            color = _mix(palette.warm_ivory, palette.ochre, 0.18)
            if rng.random() < 0.26:
                color = _mix(palette.warm_ivory, palette.muted_blue_gray, 0.16)
            _draw_broken_line(
                draw,
                [(x, y), (min(x1 - 4, x + length), y + int(rng.integers(-4, 5)))],
                color,
                1,
                int(rng.integers(10, 18)),
                int(rng.integers(0, 8)),
            )

    def _draw_sky_texture(
        self,
        draw: ImageDraw.ImageDraw,
        rng: np.random.Generator,
        panel: tuple[int, int, int, int],
        palette: Palette,
        scene_mode: str,
    ) -> None:
        traits = _scene_traits(scene_mode)
        x0, y0, x1, y1 = panel
        width = x1 - x0
        height = y1 - y0
        mark_count = int((width * height) / 14500 * traits["sky_texture"])
        contour_count = int(4 + traits["sky_texture"] * 4)

        for _ in range(max(22, mark_count)):
            x = int(rng.integers(x0 + 8, x1 - 8))
            y = int(rng.integers(y0 + 8, y0 + int(height * 0.74)))
            length = int(rng.integers(max(12, width // 55), max(18, width // 14)))
            slope = int(rng.integers(-7, 8))
            color = _mix(palette.ochre, palette.warm_ivory, 0.74 + rng.random() * 0.12)
            _draw_broken_line(draw, [(x, y), (min(x1 - 6, x + length), y + slope)], color, 1, 14, int(rng.integers(0, 8)))

        for index in range(contour_count):
            base_y = y0 + int(height * rng.uniform(0.18, 0.68))
            span = rng.uniform(0.24, 0.55)
            start = x0 + int(width * rng.uniform(0.05, 0.72))
            end = min(x1 - 8, start + int(width * span))
            amplitude = int(rng.integers(max(4, height // 95), max(7, height // 42)))
            phase = rng.uniform(0, math.tau)
            points = []
            for x in np.linspace(start, end, 46):
                local = (x - start) / max(1, end - start)
                y = base_y + int(math.sin(local * math.tau * rng.uniform(0.55, 0.9) + phase) * amplitude)
                points.append((int(x), y))
            color = _mix(palette.muted_blue_gray, palette.warm_ivory, 0.72)
            _draw_broken_line(draw, points, color, 1, 16, index * 3)

    def _draw_weather_disk(
        self,
        draw: ImageDraw.ImageDraw,
        rng: np.random.Generator,
        panel: tuple[int, int, int, int],
        weather: WeatherData,
        palette: Palette,
        scene_mode: str,
    ) -> None:
        traits = _scene_traits(scene_mode)
        x0, y0, x1, y1 = panel
        width = x1 - x0
        height = y1 - y0
        day = _is_daytime(weather) and scene_mode != "evening"
        radius = max(18, int(min(width, height) * 0.064 * traits["disk_scale"]))
        cx = x0 + int(width * (0.79 if day else 0.73))
        cy = y0 + int(height * (0.18 if day else 0.22))

        if day:
            disk_fill = _mix(palette.ochre, palette.warm_ivory, 0.18 if scene_mode == "clear" else 0.30)
            outline = palette.rust_red if traits["rust_accent"] > 0.45 else palette.ochre
        else:
            disk_fill = _mix(palette.muted_blue_gray, palette.warm_ivory, 0.42)
            outline = palette.muted_blue_gray

        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=disk_fill)
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline=outline, width=max(2, radius // 18))

        hatch_gap = max(7, radius // 5)
        for y in range(cy - radius + hatch_gap, cy + radius, hatch_gap):
            dx = int(math.sqrt(max(0, radius * radius - (y - cy) * (y - cy))))
            _draw_broken_line(draw, [(cx - dx, y), (cx + dx, y)], outline, 1, 12, y)

        if not day:
            shadow = int(radius * (0.45 + weather.moon_illumination_percent / 180))
            shadow_x = cx - radius // 4
            draw.ellipse((shadow_x, cy - radius, shadow_x + shadow, cy + radius), fill=palette.warm_ivory)
            draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline=outline, width=max(2, radius // 18))

        if scene_mode in {"humid", "storm_building", "overcast"}:
            veil_color = _mix(palette.muted_blue_gray, palette.warm_ivory, 0.38)
            for _ in range(max(16, radius // 2)):
                px = int(rng.integers(cx - radius, cx + radius + 1))
                py = int(rng.integers(cy - radius, cy + radius + 1))
                if (px - cx) ** 2 + (py - cy) ** 2 <= radius * radius:
                    draw.point((px, py), fill=veil_color)

    def _draw_cloud_field(
        self,
        image: Image.Image,
        draw: ImageDraw.ImageDraw,
        rng: np.random.Generator,
        panel: tuple[int, int, int, int],
        weather: WeatherData,
        palette: Palette,
        scene_mode: str,
    ) -> None:
        traits = _scene_traits(scene_mode)
        x0, y0, x1, y1 = panel
        width = x1 - x0
        height = y1 - y0
        cloud_cover = max(0, min(100, weather.cloud_cover_percent))
        density = traits["cloud_density"] * (0.65 + cloud_cover / 150)
        cloud_count = max(1, min(8, int(round(1.5 + density * 4.2))))

        base_colors = _cloud_palette(palette, scene_mode)
        for cloud_index in range(cloud_count):
            radius_x = int(rng.integers(max(52, width // 12), max(62, width // 4)))
            radius_y = int(rng.integers(max(28, height // 18), max(34, height // 8)))
            if scene_mode == "storm_building" and cloud_index % 2 == 0:
                radius_x = int(radius_x * 1.25)
                radius_y = int(radius_y * 1.18)
            center = (
                int(rng.integers(x0 + radius_x + 8, max(x0 + radius_x + 9, x1 - radius_x - 8))),
                int(rng.integers(y0 + radius_y + 8, max(y0 + radius_y + 9, y0 + int(height * 0.50)))),
            )

            layer_count = int(rng.integers(3, 5))
            for layer in range(layer_count):
                scale = 1.0 - layer * rng.uniform(0.10, 0.16)
                offset = (
                    int(rng.integers(-max(8, radius_x // 6), max(9, radius_x // 6))),
                    int(rng.integers(-max(6, radius_y // 5), max(7, radius_y // 5))),
                )
                layer_center = (center[0] + offset[0], center[1] + offset[1])
                contour = self._generate_cloud_polygon(
                    rng,
                    layer_center,
                    max(16, int(radius_x * scale)),
                    max(10, int(radius_y * scale)),
                    point_count=32 + layer * 4,
                    roughness=0.18 + layer * 0.025,
                    phase_bias=cloud_index * 0.8 + layer * 0.35,
                )
                contour = _clamp_points(contour, panel, pad=3)
                fill = base_colors[(cloud_index + layer) % len(base_colors)]
                draw.polygon(contour, fill=fill)
                if layer == 0:
                    draw.line(contour + [contour[0]], fill=_mix(palette.charcoal, fill, 0.48), width=1)
                self._stipple_polygon(draw, rng, contour, palette, scene_mode, density=0.40 - layer * 0.05)
                if layer % 2 == 0:
                    self._hatch_polygon(draw, rng, contour, palette, scene_mode, gap=max(8, radius_y // 5))

    def _generate_cloud_polygon(
        self,
        rng: np.random.Generator,
        center: tuple[int, int],
        radius_x: int,
        radius_y: int,
        point_count: int = 36,
        roughness: float = 0.22,
        phase_bias: float = 0.0,
    ) -> list[tuple[int, int]]:
        cx, cy = center
        phases = rng.uniform(0, math.tau, size=3) + phase_bias
        noise = rng.normal(0.0, 1.0, size=point_count)
        smooth_noise = np.convolve(np.r_[noise[-2:], noise, noise[:2]], np.ones(5) / 5, mode="valid")
        points: list[tuple[int, int]] = []

        for index in range(point_count):
            theta = math.tau * index / point_count
            low_frequency = (
                0.18 * math.sin(theta * 2.0 + phases[0])
                + 0.11 * math.sin(theta * 3.0 + phases[1])
                + 0.07 * math.sin(theta * 5.0 + phases[2])
            )
            edge_noise = float(smooth_noise[index]) * roughness * 0.28
            flatten = 0.76 + 0.12 * math.cos(theta - phases[1])
            radial = max(0.58, 1.0 + low_frequency + edge_noise)
            shoulder = 1.0 + 0.09 * math.sin(theta + phases[2])
            x = cx + math.cos(theta) * radius_x * radial * shoulder
            y = cy + math.sin(theta) * radius_y * radial * flatten
            x += math.sin(theta * 2.0 + phases[0]) * radius_x * 0.08
            y += math.cos(theta * 3.0 + phases[2]) * radius_y * 0.06
            points.append((int(round(x)), int(round(y))))

        return _dedupe_consecutive(points)

    def _stipple_polygon(
        self,
        draw: ImageDraw.ImageDraw,
        rng: np.random.Generator,
        polygon: list[tuple[int, int]],
        palette: Palette,
        scene_mode: str,
        density: float,
    ) -> None:
        x0, y0, x1, y1 = _bounds(polygon)
        area = max(1, (x1 - x0) * (y1 - y0))
        count = max(28, int(area / 330 * density))
        color_options = [
            _mix(palette.warm_ivory, palette.muted_blue_gray, 0.12),
            _mix(palette.charcoal, palette.warm_ivory, 0.58),
            _mix(palette.rust_red, palette.warm_ivory, 0.42),
        ]
        if scene_mode in {"humid", "post_storm"}:
            color_options.append(_mix(palette.muted_teal, palette.warm_ivory, 0.22))

        for _ in range(count):
            px = int(rng.integers(x0, max(x0 + 1, x1 + 1)))
            py = int(rng.integers(y0, max(y0 + 1, y1 + 1)))
            if _point_in_polygon(px, py, polygon):
                color = color_options[int(rng.integers(0, len(color_options)))]
                if rng.random() < 0.85:
                    draw.point((px, py), fill=color)
                else:
                    draw.line((px, py, px + 2, py), fill=color, width=1)

    def _hatch_polygon(
        self,
        draw: ImageDraw.ImageDraw,
        rng: np.random.Generator,
        polygon: list[tuple[int, int]],
        palette: Palette,
        scene_mode: str,
        gap: int,
    ) -> None:
        x0, y0, x1, y1 = _bounds(polygon)
        color = _mix(palette.charcoal, palette.warm_ivory, 0.48)
        if scene_mode in {"humid", "post_storm"}:
            color = _mix(palette.muted_teal, palette.warm_ivory, 0.36)

        for y in range(y0 + gap // 2, y1, gap):
            intersections = _horizontal_intersections(polygon, y)
            for start, end in zip(intersections[0::2], intersections[1::2]):
                if end - start < 6:
                    continue
                jitter = int(rng.integers(-3, 4))
                _draw_broken_line(
                    draw,
                    [(start + jitter, y), (end + jitter // 2, y + int(gap * 0.32))],
                    color,
                    1,
                    max(9, gap + 3),
                    int(rng.integers(0, gap + 4)),
                )

    def _draw_weather_lines(
        self,
        draw: ImageDraw.ImageDraw,
        rng: np.random.Generator,
        panel: tuple[int, int, int, int],
        weather: WeatherData,
        palette: Palette,
        scene_mode: str,
        layer: str,
        strength: float = 1.0,
    ) -> None:
        if strength <= 0:
            return
        strength = max(0.0, min(1.0, strength))
        traits = _scene_traits(scene_mode)
        x0, y0, x1, y1 = panel
        width = x1 - x0
        height = y1 - y0
        pressure_offset = weather.pressure_hpa - 1013.25
        wind_angle = math.radians(weather.wind_direction_degrees)
        speed = max(1.0, weather.wind_speed_kph)
        activity = traits["wind_activity"] * (0.65 + min(speed, 40) / 60)

        if layer == "back":
            line_count = max(1, int(round((2 + activity * 2) * (0.55 + strength * 0.45))))
            base_positions = np.linspace(0.28, 0.66, line_count)
            colors = (_mix(palette.muted_teal, palette.warm_ivory, 0.08), _mix(palette.ochre, palette.warm_ivory, 0.10))
        else:
            line_count = max(1, int(round((1 + activity) * (0.50 + strength * 0.50))))
            base_positions = np.linspace(0.36, 0.70, line_count)
            colors = (palette.muted_teal, _mix(palette.rust_red, palette.warm_ivory, 0.16))

        for index, position in enumerate(base_positions):
            jitter = rng.uniform(-0.035, 0.035)
            base_y = y0 + int(height * (position + jitter - pressure_offset / 260))
            amplitude = height * rng.uniform(0.015, 0.043)
            drift = math.sin(wind_angle + index * 0.4) * height * rng.uniform(0.025, 0.075)
            phase = wind_angle * 0.7 + rng.uniform(0, math.tau)
            wave_scale = rng.uniform(0.55, 1.15)
            points: list[tuple[int, int]] = []
            sample_count = 86 if layer == "back" else 64
            start = x0 + int(width * rng.uniform(0.04, 0.10))
            end = x1 - int(width * rng.uniform(0.05, 0.13))
            for x in np.linspace(start, end, sample_count):
                local = (x - start) / max(1, end - start)
                y = (
                    base_y
                    + math.sin(local * math.tau * wave_scale + phase) * amplitude
                    + math.sin(local * math.tau * 0.38 + phase / 2) * amplitude * 0.65
                    + local * drift
                )
                points.append((int(x), int(y)))
            color = colors[index % len(colors)]
            color = _mix(color, palette.warm_ivory, 1.0 - strength)
            width_px = 2 if strength > 0.55 and (layer == "front" or index % 2 == 0) else 1
            dash = int(rng.integers(15, 28)) if layer == "front" else int(rng.integers(20, 34))
            _draw_broken_line(draw, points, color, max(1, width_px), dash, int(rng.integers(0, 15)))
            if strength > 0.45 and layer == "front" and index == line_count - 1:
                self._draw_direction_arrow(draw, points, color)

        if layer == "back":
            self._draw_isobar_fragments(draw, rng, panel, weather, palette, scene_mode, strength)

    def _draw_direction_arrow(
        self,
        draw: ImageDraw.ImageDraw,
        points: list[tuple[int, int]],
        color: tuple[int, int, int],
    ) -> None:
        if len(points) < 5:
            return
        end = points[-6]
        prev = points[-11] if len(points) > 11 else points[0]
        angle = math.atan2(end[1] - prev[1], end[0] - prev[0])
        length = 18
        left = (
            int(end[0] - math.cos(angle - 0.5) * length),
            int(end[1] - math.sin(angle - 0.5) * length),
        )
        right = (
            int(end[0] - math.cos(angle + 0.5) * length),
            int(end[1] - math.sin(angle + 0.5) * length),
        )
        draw.line((left[0], left[1], end[0], end[1], right[0], right[1]), fill=color, width=2)

    def _draw_isobar_fragments(
        self,
        draw: ImageDraw.ImageDraw,
        rng: np.random.Generator,
        panel: tuple[int, int, int, int],
        weather: WeatherData,
        palette: Palette,
        scene_mode: str,
        strength: float = 1.0,
    ) -> None:
        x0, y0, x1, y1 = panel
        width = x1 - x0
        height = y1 - y0
        pressure_offset = weather.pressure_hpa - 1013.25
        count = 1 if strength < 0.45 else (2 if scene_mode in {"clear", "post_storm"} else 3)
        colors = (_mix(palette.rust_red, palette.warm_ivory, 0.10), _mix(palette.ochre, palette.warm_ivory, 0.08))

        for index in range(count):
            base_y = y0 + int(height * (0.44 + index * 0.13 - pressure_offset / 220))
            start = x0 + int(width * rng.uniform(0.03, 0.18))
            end = x1 - int(width * rng.uniform(0.06, 0.18))
            amplitude = height * rng.uniform(0.012, 0.032)
            phase = rng.uniform(0, math.tau)
            points = []
            for x in np.linspace(start, end, 70):
                local = (x - start) / max(1, end - start)
                y = base_y + math.sin(local * math.tau * rng.uniform(0.55, 0.95) + phase) * amplitude
                points.append((int(x), int(y)))
            color = _mix(colors[index % 2], palette.warm_ivory, 1.0 - strength)
            _draw_broken_line(draw, points, color, 1 if strength < 0.65 else 2, int(rng.integers(24, 38)), int(rng.integers(0, 20)))

    def _draw_marsh(
        self,
        draw: ImageDraw.ImageDraw,
        rng: np.random.Generator,
        panel: tuple[int, int, int, int],
        weather: WeatherData,
        palette: Palette,
        scene_mode: str,
    ) -> None:
        traits = _scene_traits(scene_mode)
        x0, y0, x1, y1 = panel
        width = x1 - x0
        height = y1 - y0
        horizon = y0 + int(height * 0.74)
        foreground = y0 + int(height * 0.88)
        water_top = y0 + int(height * 0.70)
        water = _mix(palette.muted_teal, palette.warm_ivory, 0.23 if scene_mode != "storm_building" else 0.12)
        marsh = _darken(palette.marsh_green, traits["marsh_darkness"])
        distant_marsh = _mix(marsh, palette.warm_ivory, 0.18)

        draw.rectangle((x0 + 2, water_top, x1 - 2, y1 - 2), fill=water)
        self._draw_distant_trees(draw, rng, panel, horizon - int(height * 0.05), palette, scene_mode)

        for layer in range(3):
            top = horizon + int(layer * height * 0.045)
            bottom = foreground + int(layer * height * 0.035)
            left = x0 + 2 + int(width * rng.uniform(0.00, 0.10))
            right = x1 - 2 - int(width * rng.uniform(0.00, 0.10))
            island = _marsh_island_polygon(rng, left, right, top, bottom, height, layer)
            island = _clamp_points(island, panel, pad=2)
            fill = distant_marsh if layer == 0 else _darken(marsh, layer * 0.08)
            draw.polygon(island, fill=fill)
            _draw_broken_line(draw, island[: max(3, len(island) // 2)], _mix(palette.ochre, palette.warm_ivory, 0.05), 2, 24, layer * 5)

        self._draw_tidal_creek(draw, rng, panel, weather, palette, scene_mode)
        self._draw_water_reflections(draw, rng, panel, water_top, foreground, palette, scene_mode)
        self._draw_marsh_grass(draw, rng, panel, horizon, palette, scene_mode)

    def _draw_tidal_creek(
        self,
        draw: ImageDraw.ImageDraw,
        rng: np.random.Generator,
        panel: tuple[int, int, int, int],
        weather: WeatherData,
        palette: Palette,
        scene_mode: str,
    ) -> None:
        x0, y0, x1, y1 = panel
        width = x1 - x0
        height = y1 - y0
        start = (x0 + int(width * (0.18 + rng.uniform(-0.04, 0.05))), y1 - 3)
        control_a = (x0 + int(width * (0.28 + rng.uniform(-0.05, 0.05))), y0 + int(height * 0.88))
        control_b = (x0 + int(width * (0.48 + rng.uniform(-0.05, 0.06))), y0 + int(height * 0.79))
        end = (x0 + int(width * (0.72 + rng.uniform(-0.06, 0.04))), y0 + int(height * 0.725))
        centerline = _cubic_bezier_points(start, control_a, control_b, end, 44)
        left_bank: list[tuple[int, int]] = []
        right_bank: list[tuple[int, int]] = []

        for index, point in enumerate(centerline):
            t = index / max(1, len(centerline) - 1)
            previous_point = centerline[max(0, index - 1)]
            next_point = centerline[min(len(centerline) - 1, index + 1)]
            dx = next_point[0] - previous_point[0]
            dy = next_point[1] - previous_point[1]
            length = math.hypot(dx, dy) or 1.0
            normal = (-dy / length, dx / length)
            width_at_t = int((1 - t) * width * 0.052 + t * width * 0.010)
            width_at_t += int(math.sin(t * math.tau * 1.4 + weather.wind_direction_degrees / 70) * width * 0.006)
            jitter = int(rng.integers(-3, 4))
            left_bank.append((int(point[0] + normal[0] * (width_at_t + jitter)), int(point[1] + normal[1] * (width_at_t + jitter))))
            right_bank.append((int(point[0] - normal[0] * (width_at_t - jitter)), int(point[1] - normal[1] * (width_at_t - jitter))))

        left_bank = _clamp_points(left_bank, panel, pad=3)
        right_bank = _clamp_points(right_bank, panel, pad=3)
        creek = _clamp_points(left_bank + list(reversed(right_bank)), panel, pad=3)
        creek_fill = _mix(palette.muted_teal, palette.warm_ivory, 0.08 if scene_mode in {"storm_building", "evening"} else 0.18)
        draw.polygon(creek, fill=creek_fill)
        _draw_broken_line(draw, left_bank, _mix(palette.ochre, palette.charcoal, 0.16), 2, 20, 2)
        _draw_broken_line(draw, right_bank, _mix(palette.ochre, palette.charcoal, 0.12), 2, 18, 7)

        for offset in (0.34, 0.52, 0.72):
            index = min(len(centerline) - 1, int(len(centerline) * offset))
            p = centerline[index]
            length = int(width * (0.035 * (1.0 - offset) + 0.008))
            draw.line((p[0] - length, p[1], p[0] + length, p[1] + 2), fill=_mix(palette.warm_ivory, creek_fill, 0.35), width=1)

    def _draw_water_reflections(
        self,
        draw: ImageDraw.ImageDraw,
        rng: np.random.Generator,
        panel: tuple[int, int, int, int],
        water_top: int,
        foreground: int,
        palette: Palette,
        scene_mode: str,
    ) -> None:
        x0, _, x1, _ = panel
        span = x1 - x0
        line_count = 12 if scene_mode in {"humid", "post_storm"} else 8
        color = _mix(palette.ochre, palette.warm_ivory, 0.18)
        if scene_mode == "storm_building":
            color = _mix(palette.charcoal, palette.warm_ivory, 0.52)

        for _ in range(line_count):
            y = int(rng.integers(water_top + 8, max(water_top + 10, foreground)))
            start = x0 + int(rng.integers(span // 18, max(span // 18 + 1, span // 2)))
            length = int(rng.integers(max(25, span // 12), max(26, span // 3)))
            _draw_broken_line(draw, [(start, y), (min(x1 - 10, start + length), y + int(rng.integers(-3, 4)))], color, 1, 16, int(rng.integers(0, 12)))

    def _draw_marsh_grass(
        self,
        draw: ImageDraw.ImageDraw,
        rng: np.random.Generator,
        panel: tuple[int, int, int, int],
        horizon: int,
        palette: Palette,
        scene_mode: str,
    ) -> None:
        x0, y0, x1, y1 = panel
        width = x1 - x0
        height = y1 - y0
        cluster_count = max(20, width // 46)
        dark = palette.charcoal if scene_mode in {"storm_building", "evening"} else _mix(palette.charcoal, palette.marsh_green, 0.25)

        for _ in range(cluster_count):
            base_x = int(rng.integers(x0 + 8, x1 - 8))
            base_y = int(rng.integers(horizon + 5, y1 - 6))
            blade_count = int(rng.integers(3, 9))
            for blade in range(blade_count):
                height_factor = 1.0 - (base_y - horizon) / max(1, y1 - horizon) * 0.42
                blade_h = int(rng.integers(max(9, height // 38), max(12, int(height // 9 * height_factor))))
                lean = int(rng.integers(-10, 11))
                x = base_x + int(rng.integers(-7, 8))
                color = dark if rng.random() < 0.22 else palette.marsh_green
                if rng.random() < 0.16:
                    color = palette.ochre
                draw.line((x, base_y, x + lean, base_y - blade_h), fill=color, width=2)
                if blade == blade_count - 1 and rng.random() < 0.45:
                    draw.line((x + lean, base_y - blade_h, x + lean + 5, base_y - blade_h + 4), fill=palette.ochre, width=2)

    def _draw_distant_trees(
        self,
        draw: ImageDraw.ImageDraw,
        rng: np.random.Generator,
        panel: tuple[int, int, int, int],
        baseline: int,
        palette: Palette,
        scene_mode: str,
    ) -> None:
        x0, y0, x1, _ = panel
        width = x1 - x0
        height = baseline - y0
        color = _darken(palette.marsh_green, 0.16 if scene_mode != "storm_building" else 0.30)
        tree_count = max(10, width // 92)

        for _ in range(tree_count):
            x = int(rng.integers(x0 + 16, x1 - 16))
            trunk_h = int(rng.integers(max(12, height // 12), max(14, height // 5)))
            if rng.random() < 0.28:
                draw.line((x, baseline, x, baseline - trunk_h), fill=color, width=2)
                crown_y = baseline - trunk_h
                for angle in np.linspace(-1.1, 1.1, 5):
                    end = (int(x + math.sin(angle) * trunk_h * 0.55), int(crown_y - math.cos(angle) * trunk_h * 0.35))
                    draw.line((x, crown_y, end[0], end[1]), fill=color, width=2)
            else:
                crown_w = int(rng.integers(max(14, width // 80), max(18, width // 42)))
                crown_h = int(rng.integers(max(8, height // 16), max(12, height // 8)))
                contour = self._generate_cloud_polygon(rng, (x, baseline - crown_h), crown_w, crown_h, 18, 0.16, 0.0)
                draw.polygon(contour, fill=color)

    def _draw_metadata_rail(
        self,
        draw: ImageDraw.ImageDraw,
        layout: dict[str, tuple[int, int, int, int] | int | float],
        weather: WeatherData,
        config: PlateConfig,
        palette: Palette,
        scene_mode: str,
    ) -> None:
        rail = _rect(layout["rail"])
        line = int(layout["line"])
        scale = float(layout["scale"])
        draw.rectangle(rail, outline=palette.charcoal, width=max(2, line))

        x0, y0, x1, y1 = rail
        padding = max(10, int(18 * scale))
        title_font = _font("mono", max(11, int(16 * scale)))
        label_font = _font("mono", max(9, int(11 * scale)))
        text_font = _font("mono", max(10, int(14 * scale)))
        small_font = _font("mono", max(9, int(12 * scale)))
        label_color = _mix(palette.rust_red, palette.warm_ivory, 0.18)
        rule_color = _mix(palette.ochre, palette.warm_ivory, 0.16)
        y = y0 + padding

        draw.text((x0 + padding, y), "FIELD NOTES", fill=palette.charcoal, font=title_font)
        y += max(20, int(31 * scale))
        draw.line((x0 + padding, y, x1 - padding, y), fill=rule_color, width=1)
        y += max(14, int(23 * scale))

        if config.show_metadata:
            groups = [
                ("PLACE", [weather.location_name.upper(), f"{weather.latitude:.4f}, {weather.longitude:.4f}"]),
                ("AIR", [weather.condition.upper(), f"{weather.temperature_c:.1f} C  {weather.humidity_percent}% RH", f"{weather.pressure_hpa:.1f} HPA"]),
                ("SKY", [f"CLOUD {weather.cloud_cover_percent}%", f"RAIN {weather.precipitation_probability_percent}%", scene_mode.replace("_", " ").upper()]),
                ("SUN / MOON", [f"{_time_label(weather.sunrise)} / {_time_label(weather.sunset)}", weather.moon_phase_name.upper(), f"{weather.moon_illumination_percent}% LUME"]),
                ("WIND", [f"{weather.wind_speed_kph:.1f} KPH", f"{weather.wind_direction_degrees:.0f} DEG"]),
            ]
            for group_index, (heading, values) in enumerate(groups):
                if group_index:
                    y += max(7, int(9 * scale))
                    draw.line((x0 + padding, y, x1 - padding, y), fill=rule_color, width=1)
                    y += max(10, int(15 * scale))
                draw.text((x0 + padding, y), heading, fill=label_color, font=label_font)
                y += max(14, int(18 * scale))
                for value in values:
                    for line_text in _wrap_text(draw, value, text_font, x1 - x0 - padding * 2):
                        draw.text((x0 + padding, y), line_text, fill=palette.charcoal, font=text_font)
                        y += max(13, int(18 * scale))

                if heading == "SUN / MOON":
                    self._draw_moon_phase_icon(draw, (x1 - padding - int(34 * scale), y - int(48 * scale)), int(14 * scale), weather, palette)
                if heading == "WIND":
                    self._draw_wind_compass(draw, (x1 - padding - int(34 * scale), y - int(34 * scale)), int(18 * scale), weather, palette)

        self._draw_rail_ticks(draw, rail, weather, palette)

    def _draw_moon_phase_icon(
        self,
        draw: ImageDraw.ImageDraw,
        center: tuple[int, int],
        radius: int,
        weather: WeatherData,
        palette: Palette,
    ) -> None:
        cx, cy = center
        radius = max(8, radius)
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=_mix(palette.muted_blue_gray, palette.warm_ivory, 0.35), outline=palette.muted_blue_gray, width=1)
        illumination = max(0, min(100, weather.moon_illumination_percent)) / 100
        shadow_width = int(radius * (1.4 - illumination))
        if "WANING" in weather.moon_phase_name.upper():
            draw.ellipse((cx - radius, cy - radius, cx - radius + shadow_width, cy + radius), fill=palette.warm_ivory)
        else:
            draw.ellipse((cx + radius - shadow_width, cy - radius, cx + radius, cy + radius), fill=palette.warm_ivory)
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline=palette.charcoal, width=1)

    def _draw_wind_compass(
        self,
        draw: ImageDraw.ImageDraw,
        center: tuple[int, int],
        radius: int,
        weather: WeatherData,
        palette: Palette,
    ) -> None:
        cx, cy = center
        radius = max(12, radius)
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline=_mix(palette.charcoal, palette.warm_ivory, 0.35), width=1)
        draw.line((cx, cy - radius, cx, cy + radius), fill=_mix(palette.charcoal, palette.warm_ivory, 0.45), width=1)
        draw.line((cx - radius, cy, cx + radius, cy), fill=_mix(palette.charcoal, palette.warm_ivory, 0.45), width=1)
        angle = math.radians(weather.wind_direction_degrees - 90)
        tip = (int(cx + math.cos(angle) * radius * 0.82), int(cy + math.sin(angle) * radius * 0.82))
        tail = (int(cx - math.cos(angle) * radius * 0.30), int(cy - math.sin(angle) * radius * 0.30))
        draw.line((tail[0], tail[1], tip[0], tip[1]), fill=palette.rust_red, width=2)
        draw.ellipse((tip[0] - 2, tip[1] - 2, tip[0] + 2, tip[1] + 2), fill=palette.rust_red)

    def _draw_rail_ticks(
        self,
        draw: ImageDraw.ImageDraw,
        rail: tuple[int, int, int, int],
        weather: WeatherData,
        palette: Palette,
    ) -> None:
        x0, y0, x1, y1 = rail
        usable = y1 - y0
        x = x1 - max(14, (x1 - x0) // 15)
        tick_color = _mix(palette.rust_red, palette.warm_ivory, 0.28)
        for step in range(7):
            y = y0 + int(usable * step / 6)
            tick = 8 if step % 3 else 14
            draw.line((x - tick, y, x, y), fill=tick_color, width=1)

        humidity_y = y1 - int(usable * max(0, min(100, weather.humidity_percent)) / 100)
        draw.rectangle((x - 17, humidity_y - 3, x + 1, humidity_y + 3), fill=_mix(palette.muted_teal, palette.warm_ivory, 0.05))

    def _draw_title_band(
        self,
        draw: ImageDraw.ImageDraw,
        layout: dict[str, tuple[int, int, int, int] | int | float],
        weather: WeatherData,
        config: PlateConfig,
        palette: Palette,
    ) -> None:
        title = _rect(layout["title"])
        line = int(layout["line"])
        scale = float(layout["scale"])
        x0, y0, x1, y1 = title
        draw.rectangle(title, outline=palette.charcoal, width=max(2, line))

        title_font = _font("serif-bold", max(20, int(38 * scale)))
        subtitle_font = _font("serif", max(13, int(20 * scale)))
        meta_font = _font("mono", max(11, int(15 * scale)))
        padding = max(12, int(22 * scale))

        draw.text((x0 + padding, y0 + padding), "LOWCOUNTRY ATMOSPHERIC PLATE", fill=palette.charcoal, font=title_font)
        draw.text((x0 + padding, y0 + padding + max(28, int(49 * scale))), "A DAILY RECORD OF SKY AND AIR", fill=palette.rust_red, font=subtitle_font)

        date_text = _date_label(weather.observation_time)
        plate_text = f"PLATE {config.plate_number}  /  {date_text}"
        bbox = draw.textbbox((0, 0), plate_text, font=meta_font)
        draw.text((x1 - padding - (bbox[2] - bbox[0]), y1 - padding - (bbox[3] - bbox[1])), plate_text, fill=palette.charcoal, font=meta_font)


def _layout(width: int, height: int) -> dict[str, tuple[int, int, int, int] | int | float]:
    scale = min(width / 1600, height / 1200)
    margin = max(18, int(52 * scale))
    border_gap = max(8, int(20 * scale))
    panel_gap = max(10, int(26 * scale))
    line = max(2, int(round(2.5 * scale)))
    rail_w = max(94, int(width * 0.17))
    title_h = max(54, int(height * 0.106))

    outer = (margin, margin, width - margin, height - margin)
    inner = (
        margin + border_gap,
        margin + border_gap,
        width - margin - border_gap,
        height - margin - border_gap,
    )
    ix0, iy0, ix1, iy1 = inner
    panel = (
        ix0 + panel_gap,
        iy0 + panel_gap,
        ix1 - panel_gap - rail_w - panel_gap,
        iy1 - panel_gap - title_h - panel_gap,
    )
    rail = (
        panel[2] + panel_gap,
        panel[1],
        ix1 - panel_gap,
        panel[3],
    )
    title = (
        panel[0],
        panel[3] + panel_gap,
        ix1 - panel_gap,
        iy1 - panel_gap,
    )
    return {
        "scale": scale,
        "line": line,
        "outer": outer,
        "inner": inner,
        "panel": panel,
        "rail": rail,
        "title": title,
    }


def _scene_traits(scene_mode: str) -> dict[str, float]:
    traits = {
        "clear": {
            "cloud_density": 0.42,
            "sky_texture": 0.55,
            "wind_activity": 0.58,
            "disk_scale": 1.08,
            "marsh_darkness": 0.00,
            "rust_accent": 0.32,
        },
        "humid": {
            "cloud_density": 0.92,
            "sky_texture": 0.78,
            "wind_activity": 0.70,
            "disk_scale": 0.93,
            "marsh_darkness": 0.06,
            "rust_accent": 0.38,
        },
        "overcast": {
            "cloud_density": 1.10,
            "sky_texture": 0.88,
            "wind_activity": 0.52,
            "disk_scale": 0.72,
            "marsh_darkness": 0.10,
            "rust_accent": 0.24,
        },
        "storm_building": {
            "cloud_density": 1.28,
            "sky_texture": 1.08,
            "wind_activity": 1.10,
            "disk_scale": 0.66,
            "marsh_darkness": 0.22,
            "rust_accent": 0.66,
        },
        "post_storm": {
            "cloud_density": 0.68,
            "sky_texture": 0.72,
            "wind_activity": 0.64,
            "disk_scale": 1.02,
            "marsh_darkness": 0.04,
            "rust_accent": 0.28,
        },
        "evening": {
            "cloud_density": 0.82,
            "sky_texture": 0.70,
            "wind_activity": 0.48,
            "disk_scale": 0.88,
            "marsh_darkness": 0.24,
            "rust_accent": 0.58,
        },
    }
    return traits.get(scene_mode, traits["humid"])


def _cloud_palette(palette: Palette, scene_mode: str) -> tuple[tuple[int, int, int], ...]:
    if scene_mode == "clear":
        return (
            _mix(palette.muted_blue_gray, palette.warm_ivory, 0.30),
            _mix(palette.ochre, palette.warm_ivory, 0.18),
            _mix(palette.muted_teal, palette.warm_ivory, 0.38),
        )
    if scene_mode == "storm_building":
        return (
            _mix(palette.muted_blue_gray, palette.charcoal, 0.16),
            _mix(palette.muted_teal, palette.charcoal, 0.10),
            _mix(palette.ochre, palette.charcoal, 0.05),
            _mix(palette.rust_red, palette.warm_ivory, 0.22),
        )
    if scene_mode == "overcast":
        return (
            palette.muted_blue_gray,
            _mix(palette.muted_blue_gray, palette.charcoal, 0.10),
            _mix(palette.muted_teal, palette.warm_ivory, 0.18),
        )
    if scene_mode == "evening":
        return (
            _mix(palette.rust_red, palette.muted_blue_gray, 0.32),
            _mix(palette.ochre, palette.rust_red, 0.20),
            _mix(palette.muted_teal, palette.charcoal, 0.08),
        )
    return (
        palette.muted_teal,
        palette.muted_blue_gray,
        _mix(palette.ochre, palette.warm_ivory, 0.08),
        _mix(palette.marsh_green, palette.warm_ivory, 0.18),
    )


def _rect(value: tuple[int, int, int, int] | int | float) -> tuple[int, int, int, int]:
    if not isinstance(value, tuple):
        raise TypeError("Expected a rectangle tuple.")
    return value


def _draw_broken_line(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[int, int]],
    color: tuple[int, int, int],
    width: int,
    dash: int,
    phase: int,
) -> None:
    if len(points) < 2:
        return

    distance = phase
    for start, end in zip(points, points[1:]):
        sx, sy = start
        ex, ey = end
        dx = ex - sx
        dy = ey - sy
        segment_length = max(1.0, math.hypot(dx, dy))
        steps = max(1, int(segment_length // 5))
        previous: tuple[int, int] | None = None
        for step in range(steps + 1):
            t = step / steps
            point = (int(round(sx + dx * t)), int(round(sy + dy * t)))
            draw_on = (int(distance / max(1, dash)) % 2) == 0
            if previous is not None and draw_on:
                draw.line((previous[0], previous[1], point[0], point[1]), fill=color, width=width)
            elif draw_on and width >= 2:
                draw.point(point, fill=color)
            previous = point
            distance += segment_length / steps


def _draw_metadata_row(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    label: str,
    value: str,
    text_font: ImageFont.ImageFont,
    small_font: ImageFont.ImageFont,
    palette: Palette,
    scale: float,
) -> int:
    x0, y0, x1, _ = box
    row_gap = max(4, int(6 * scale))
    label_gap = max(10, int(15 * scale))
    max_width = x1 - x0

    draw.text((x0, y0), label, fill=palette.rust_red, font=small_font)
    value_lines = _wrap_text(draw, value.upper(), text_font, max_width)
    y = y0 + label_gap
    for line in value_lines[:2]:
        draw.text((x0, y), line, fill=palette.charcoal, font=text_font)
        y += max(13, int(18 * scale))
    return y + row_gap


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    value: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    words = value.split()
    if not words:
        return [""]

    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if draw.textlength(candidate, font=font) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _font(kind: str, size: int) -> ImageFont.ImageFont:
    candidates = {
        "serif-bold": [
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf",
            "DejaVuSerif-Bold.ttf",
        ],
        "serif": [
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
            "DejaVuSerif.ttf",
        ],
        "mono": [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf",
            "DejaVuSansMono.ttf",
        ],
    }
    for candidate in candidates.get(kind, candidates["serif"]):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _mix(a: tuple[int, int, int], b: tuple[int, int, int], amount_b: float) -> tuple[int, int, int]:
    amount_b = max(0.0, min(1.0, amount_b))
    amount_a = 1.0 - amount_b
    return (
        int(a[0] * amount_a + b[0] * amount_b),
        int(a[1] * amount_a + b[1] * amount_b),
        int(a[2] * amount_a + b[2] * amount_b),
    )


def _rgb_luminance_array(pixels: np.ndarray) -> np.ndarray:
    return (
        pixels[:, :, 0] * 0.2126
        + pixels[:, :, 1] * 0.7152
        + pixels[:, :, 2] * 0.0722
    )


def _save_debug_stage(directory: str | Path, filename: str, image: Image.Image) -> None:
    output_dir = Path(directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(
        output_dir / filename,
        format="PNG",
        optimize=False,
        compress_level=9,
    )


def _darken(color: tuple[int, int, int], amount: float) -> tuple[int, int, int]:
    amount = max(0.0, min(0.75, amount))
    return (
        int(color[0] * (1.0 - amount)),
        int(color[1] * (1.0 - amount)),
        int(color[2] * (1.0 - amount)),
    )


def _stable_seed(seed: int, weather: WeatherData) -> int:
    payload = json.dumps(asdict(weather), sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(f"{seed}:{payload}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _bounds(points: list[tuple[int, int]]) -> tuple[int, int, int, int]:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _dedupe_consecutive(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not points:
        return []
    deduped = [points[0]]
    for point in points[1:]:
        if point != deduped[-1]:
            deduped.append(point)
    if len(deduped) > 1 and deduped[0] == deduped[-1]:
        deduped.pop()
    return deduped


def _clamp_points(
    points: list[tuple[int, int]],
    bounds: tuple[int, int, int, int],
    pad: int = 0,
) -> list[tuple[int, int]]:
    x0, y0, x1, y1 = bounds
    return [
        (
            max(x0 + pad, min(x1 - pad, x)),
            max(y0 + pad, min(y1 - pad, y)),
        )
        for x, y in points
    ]


def _point_in_polygon(x: int, y: int, polygon: list[tuple[int, int]]) -> bool:
    inside = False
    count = len(polygon)
    j = count - 1
    for i in range(count):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) or 1) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def _horizontal_intersections(polygon: list[tuple[int, int]], y: int) -> list[int]:
    intersections: list[int] = []
    for start, end in zip(polygon, polygon[1:] + polygon[:1]):
        x1, y1 = start
        x2, y2 = end
        if y1 == y2:
            continue
        if min(y1, y2) <= y < max(y1, y2):
            t = (y - y1) / (y2 - y1)
            intersections.append(int(round(x1 + t * (x2 - x1))))
    return sorted(intersections)


def _cubic_bezier_points(
    p0: tuple[int, int],
    p1: tuple[int, int],
    p2: tuple[int, int],
    p3: tuple[int, int],
    count: int,
) -> list[tuple[int, int]]:
    points = []
    for t in np.linspace(0.0, 1.0, count):
        one = 1.0 - t
        x = one**3 * p0[0] + 3 * one**2 * t * p1[0] + 3 * one * t**2 * p2[0] + t**3 * p3[0]
        y = one**3 * p0[1] + 3 * one**2 * t * p1[1] + 3 * one * t**2 * p2[1] + t**3 * p3[1]
        points.append((int(round(x)), int(round(y))))
    return points


def _cover_crop_box(
    source_size: tuple[int, int],
    target_size: tuple[int, int],
    anchor_x: float,
    anchor_y: float,
) -> tuple[int, int, int, int]:
    source_w, source_h = source_size
    target_w, target_h = target_size
    if source_w <= 0 or source_h <= 0 or target_w <= 0 or target_h <= 0:
        raise ValueError("Source and target sizes must be positive.")

    source_ratio = source_w / source_h
    target_ratio = target_w / target_h
    anchor_x = max(0.0, min(1.0, anchor_x))
    anchor_y = max(0.0, min(1.0, anchor_y))

    if source_ratio > target_ratio:
        crop_h = source_h
        crop_w = int(round(source_h * target_ratio))
        left = int(round((source_w - crop_w) * anchor_x))
        top = 0
    else:
        crop_w = source_w
        crop_h = int(round(source_w / target_ratio))
        left = 0
        top = int(round((source_h - crop_h) * anchor_y))

    left = max(0, min(source_w - crop_w, left))
    top = max(0, min(source_h - crop_h, top))
    return (left, top, left + crop_w, top + crop_h)


def _latest_archive_images(archive_dir: Path) -> list[Path]:
    if not archive_dir.exists():
        return []
    candidates = [
        path
        for path in archive_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ]
    return sorted(candidates, key=lambda path: (path.stat().st_mtime, path.name), reverse=True)


def _marsh_island_polygon(
    rng: np.random.Generator,
    left: int,
    right: int,
    top: int,
    bottom: int,
    panel_height: int,
    layer: int,
) -> list[tuple[int, int]]:
    point_count = int(rng.integers(12, 18))
    xs = np.linspace(left, right, point_count)
    top_points = []
    phase = rng.uniform(0, math.tau)
    bottom_phase = rng.uniform(0, math.tau)
    for index, x in enumerate(xs):
        local = index / max(1, point_count - 1)
        rise = math.sin(local * math.tau * rng.uniform(0.55, 1.05) + phase) * panel_height * (0.011 + layer * 0.004)
        rise += rng.normal(0, panel_height * 0.004)
        top_points.append((int(x), int(top + rise)))

    bottom_points = []
    for index, x in enumerate(reversed(xs)):
        local = index / max(1, point_count - 1)
        sag = math.sin(local * math.tau * rng.uniform(0.45, 0.90) + bottom_phase) * panel_height * (0.010 + layer * 0.003)
        sag += rng.normal(0, panel_height * 0.005)
        bottom_points.append((int(x), int(bottom + sag)))
    return top_points + bottom_points


def _parse_datetime(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _is_daytime(weather: WeatherData) -> bool:
    observation = _parse_datetime(weather.observation_time)
    sunrise = _parse_datetime(weather.sunrise)
    sunset = _parse_datetime(weather.sunset)
    if observation is None or sunrise is None or sunset is None:
        return True
    return sunrise <= observation <= sunset


def _time_label(value: str) -> str:
    parsed = _parse_datetime(value)
    if parsed is None:
        return value
    return parsed.strftime("%H:%M")


def _date_label(value: str) -> str:
    parsed = _parse_datetime(value)
    if parsed is None:
        return value[:10]
    return parsed.strftime("%Y-%m-%d")
