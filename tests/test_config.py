from __future__ import annotations

import unittest
from pathlib import Path

from weatherplate.config import load_plate_config, load_weather_data
from weatherplate.models import PlateConfig, WeatherData


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def test_default_config_loads(self) -> None:
        config = load_plate_config(PROJECT_ROOT / "config" / "default.toml")

        self.assertIsInstance(config, PlateConfig)
        self.assertEqual(config.width, 1600)
        self.assertEqual(config.height, 1200)
        self.assertEqual(config.palette_name, "lowcountry")
        self.assertEqual(config.render_mode, "composite")
        self.assertEqual(config.base_image_path, "art/current/base-art.png")
        self.assertEqual(config.artwork_processing, "preserve")
        self.assertEqual(config.color_grade_strength, 0.0)
        self.assertGreater(config.weather_overlay_strength, 0.0)
        self.assertEqual(config.minimum_base_width, 800)
        self.assertEqual(config.minimum_base_height, 600)

    def test_sample_weather_data_loads(self) -> None:
        weather = load_weather_data(PROJECT_ROOT / "examples" / "bluffton-sample.json")

        self.assertIsInstance(weather, WeatherData)
        self.assertEqual(weather.location_name, "Bluffton, South Carolina")
        self.assertEqual(weather.humidity_percent, 78)
        self.assertEqual(weather.condition, "Partly cloudy")


if __name__ == "__main__":
    unittest.main()
