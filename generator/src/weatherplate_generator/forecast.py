from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


SCENE_MODES = ("clear", "humid", "overcast", "storm_building", "post_storm", "evening")


@dataclass(frozen=True)
class Forecast:
    location_name: str
    latitude: float
    longitude: float
    observation_time: str
    temperature_c: float
    humidity_percent: int
    pressure_hpa: float
    wind_speed_kph: float
    wind_direction_degrees: float
    cloud_cover_percent: int
    precipitation_probability_percent: int
    condition: str
    sunrise: str
    sunset: str
    moon_phase_name: str
    moon_illumination_percent: int

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Forecast":
        return cls(
            location_name=str(_required(payload, "location_name")),
            latitude=float(_required(payload, "latitude")),
            longitude=float(_required(payload, "longitude")),
            observation_time=str(_required(payload, "observation_time")),
            temperature_c=float(_required(payload, "temperature_c")),
            humidity_percent=int(round(float(_required(payload, "humidity_percent")))),
            pressure_hpa=float(_required(payload, "pressure_hpa")),
            wind_speed_kph=float(_required(payload, "wind_speed_kph")),
            wind_direction_degrees=float(_required(payload, "wind_direction_degrees")),
            cloud_cover_percent=int(round(float(_required(payload, "cloud_cover_percent")))),
            precipitation_probability_percent=int(
                round(float(_required(payload, "precipitation_probability_percent")))
            ),
            condition=str(_required(payload, "condition")),
            sunrise=str(_required(payload, "sunrise")),
            sunset=str(_required(payload, "sunset")),
            moon_phase_name=str(_required(payload, "moon_phase_name")),
            moon_illumination_percent=int(
                round(float(_required(payload, "moon_illumination_percent")))
            ),
        )


def load_forecast(path: str | Path) -> Forecast:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Forecast JSON must contain an object.")
    return Forecast.from_dict(payload)


def select_scene_mode(forecast: Forecast, seed: int) -> str:
    roll = (seed % 1000) / 1000
    cloud = max(0, min(100, forecast.cloud_cover_percent))
    humidity = max(0, min(100, forecast.humidity_percent))
    rain = max(0, min(100, forecast.precipitation_probability_percent))
    observation = _parse_datetime(forecast.observation_time)

    if observation is not None and (observation.hour >= 18 or observation.hour < 5):
        return "evening"
    if rain >= 55 or (cloud >= 74 and forecast.pressure_hpa < 1012):
        return "storm_building"
    if humidity >= 70 and cloud >= 45:
        return "humid" if roll < 0.82 else "storm_building"
    if cloud >= 68:
        return "overcast"
    if forecast.pressure_hpa > 1018 and rain <= 22:
        return "post_storm" if roll < 0.55 else "clear"
    if cloud <= 28 and rain <= 18:
        return "clear"
    return SCENE_MODES[int(roll * len(SCENE_MODES)) % len(SCENE_MODES)]


def _required(payload: dict[str, Any], key: str) -> Any:
    if key not in payload:
        raise ValueError(f"Missing forecast field: {key}")
    return payload[key]


def _parse_datetime(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None

