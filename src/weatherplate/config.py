from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

from weatherplate.models import PlateConfig, WeatherData


def load_weather_data(path: str | Path) -> WeatherData:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Weather data JSON must contain an object.")
    return WeatherData.from_dict(payload)


def load_plate_config(path: str | Path) -> PlateConfig:
    with Path(path).open("rb") as handle:
        payload = tomllib.load(handle)

    plate_payload: dict[str, Any]
    if "plate" in payload:
        if not isinstance(payload["plate"], dict):
            raise ValueError("The [plate] section must contain key-value settings.")
        plate_payload = payload["plate"]
    else:
        plate_payload = payload

    return PlateConfig.from_dict(plate_payload)

