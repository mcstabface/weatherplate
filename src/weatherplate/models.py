from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _required(payload: dict[str, Any], key: str) -> Any:
    if key not in payload:
        raise ValueError(f"Missing required field: {key}")
    return payload[key]


def _as_float(payload: dict[str, Any], key: str) -> float:
    return float(_required(payload, key))


def _as_int(payload: dict[str, Any], key: str) -> int:
    return int(round(float(_required(payload, key))))


def _as_str(payload: dict[str, Any], key: str) -> str:
    value = _required(payload, key)
    if value is None:
        raise ValueError(f"Field cannot be null: {key}")
    return str(value)


@dataclass(frozen=True)
class WeatherData:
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
    def from_dict(cls, payload: dict[str, Any]) -> "WeatherData":
        return cls(
            location_name=_as_str(payload, "location_name"),
            latitude=_as_float(payload, "latitude"),
            longitude=_as_float(payload, "longitude"),
            observation_time=_as_str(payload, "observation_time"),
            temperature_c=_as_float(payload, "temperature_c"),
            humidity_percent=_as_int(payload, "humidity_percent"),
            pressure_hpa=_as_float(payload, "pressure_hpa"),
            wind_speed_kph=_as_float(payload, "wind_speed_kph"),
            wind_direction_degrees=_as_float(payload, "wind_direction_degrees"),
            cloud_cover_percent=_as_int(payload, "cloud_cover_percent"),
            precipitation_probability_percent=_as_int(
                payload, "precipitation_probability_percent"
            ),
            condition=_as_str(payload, "condition"),
            sunrise=_as_str(payload, "sunrise"),
            sunset=_as_str(payload, "sunset"),
            moon_phase_name=_as_str(payload, "moon_phase_name"),
            moon_illumination_percent=_as_int(payload, "moon_illumination_percent"),
        )


@dataclass(frozen=True)
class PlateConfig:
    width: int = 1600
    height: int = 1200
    output_path: str = "output/sample-plate.png"
    plate_number: str = "I"
    seed: int = 42
    palette_name: str = "lowcountry"
    show_metadata: bool = True
    render_mode: str = "composite"
    base_image_path: str = "art/current/base-art.png"
    artwork_processing: str = "preserve"
    color_grade_strength: float = 0.0
    weather_overlay_strength: float = 0.45
    paper_texture_strength: float = 0.45
    crop_anchor_x: float = 0.5
    crop_anchor_y: float = 0.55
    minimum_base_width: int = 800
    minimum_base_height: int = 600
    save_artwork_stages: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PlateConfig":
        base = cls()
        return cls(
            width=int(payload.get("width", base.width)),
            height=int(payload.get("height", base.height)),
            output_path=str(payload.get("output_path", base.output_path)),
            plate_number=str(payload.get("plate_number", base.plate_number)),
            seed=int(payload.get("seed", base.seed)),
            palette_name=str(payload.get("palette_name", base.palette_name)),
            show_metadata=bool(payload.get("show_metadata", base.show_metadata)),
            render_mode=str(payload.get("render_mode", base.render_mode)),
            base_image_path=str(payload.get("base_image_path", base.base_image_path)),
            artwork_processing=str(
                payload.get("artwork_processing", base.artwork_processing)
            ),
            color_grade_strength=float(
                payload.get("color_grade_strength", base.color_grade_strength)
            ),
            weather_overlay_strength=float(
                payload.get(
                    "weather_overlay_strength",
                    payload.get("overlay_strength", base.weather_overlay_strength),
                )
            ),
            paper_texture_strength=float(
                payload.get("paper_texture_strength", base.paper_texture_strength)
            ),
            crop_anchor_x=float(
                payload.get(
                    "crop_anchor_x",
                    payload.get("main_art_crop_anchor_x", base.crop_anchor_x),
                )
            ),
            crop_anchor_y=float(
                payload.get(
                    "crop_anchor_y",
                    payload.get("main_art_crop_anchor_y", base.crop_anchor_y),
                )
            ),
            minimum_base_width=int(
                payload.get("minimum_base_width", base.minimum_base_width)
            ),
            minimum_base_height=int(
                payload.get("minimum_base_height", base.minimum_base_height)
            ),
            save_artwork_stages=str(
                payload.get("save_artwork_stages", base.save_artwork_stages)
            ),
        )


@dataclass(frozen=True)
class ArtworkManifest:
    schema_version: int
    generated_at: str
    generator_host: str
    workflow_name: str
    workflow_version: str
    prompt_summary: str
    seed: int
    source_width: int
    source_height: int
    sha256: str
    weather_scene: str
    generation_status: str

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ArtworkManifest":
        return cls(
            schema_version=int(_required(payload, "schema_version")),
            generated_at=_as_str(payload, "generated_at"),
            generator_host=_as_str(payload, "generator_host"),
            workflow_name=_as_str(payload, "workflow_name"),
            workflow_version=_as_str(payload, "workflow_version"),
            prompt_summary=_as_str(payload, "prompt_summary"),
            seed=int(_required(payload, "seed")),
            source_width=_as_int(payload, "source_width"),
            source_height=_as_int(payload, "source_height"),
            sha256=_as_str(payload, "sha256").lower(),
            weather_scene=_as_str(payload, "weather_scene"),
            generation_status=_as_str(payload, "generation_status"),
        )
