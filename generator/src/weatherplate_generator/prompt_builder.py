from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path

from weatherplate_generator.forecast import Forecast


BASE_POSITIVE = [
    "Lowcountry South Carolina salt marsh",
    "winding tidal creek through spartina grass",
    "distant palmetto and pine silhouettes",
    "vintage scientific weather atlas",
    "watercolor and lithographic print",
    "aged warm ivory paper",
    "muted blue-gray sky",
    "marsh green",
    "ochre",
    "restrained rust-red accents",
    "natural atmospheric depth",
    "museum-quality field plate",
    "soft pigment granulation",
    "subtle paper texture",
    "no text",
    "no labels",
    "no border",
    "no frame",
    "no infographic",
    "no modern structures",
    "no people",
]

NEGATIVE_PROMPT = [
    "text",
    "letters",
    "captions",
    "labels",
    "typography",
    "borders",
    "frames",
    "dashboards",
    "user interfaces",
    "infographics",
    "geometric flat shapes",
    "vector art",
    "clip art",
    "polygon art",
    "low-detail illustration",
    "modern buildings",
    "roads",
    "people",
    "boats",
    "vehicles",
    "photographic realism",
    "oversaturated color",
    "neon color",
    "malformed horizon",
    "duplicated trees",
    "floating objects",
    "signature",
    "artist signature",
    "handwriting",
    "script",
    "inscription",
    "printed caption",
    "footer text",
    "museum label",
    "plate title",
    "watermark",
    "provenance mark",
]

SCENE_MODIFIERS = {
    "clear": [
        "open pale sky",
        "light clouds only",
        "warm eastern light direction",
        "low atmospheric haze",
        "calm reflective water",
        "lighter marsh values",
    ],
    "humid": [
        "soft humid haze",
        "moderate cloud density",
        "diffuse overhead light",
        "warm damp color temperature",
        "slightly reflective tidal water",
        "deep green marsh shadows",
    ],
    "overcast": [
        "dense cloud cover",
        "flat north light",
        "cool muted color temperature",
        "high atmospheric haze",
        "low water reflectivity",
        "subdued marsh darkness",
    ],
    "storm_building": [
        "towering cloud density",
        "dramatic western light direction",
        "cool gray-green color temperature",
        "heavy atmospheric haze",
        "building storm intensity",
        "dark marsh foreground",
    ],
    "post_storm": [
        "broken clearing clouds",
        "clean low light direction",
        "fresh cool-warm color balance",
        "lingering mist",
        "high water reflectivity",
        "glossy dark marsh edges",
    ],
    "evening": [
        "late evening light direction",
        "dim warm color temperature",
        "purple-gray atmospheric haze",
        "quiet cloud density",
        "muted water reflectivity",
        "dark marsh silhouettes",
    ],
}


@dataclass(frozen=True)
class PromptBundle:
    positive: str
    negative: str
    summary: str


def build_prompts(
    forecast: Forecast,
    scene_mode: str,
    seed: int,
    styles_path: str | Path | None = None,
) -> PromptBundle:
    positive_parts = _load_style_list(styles_path, "positive") or BASE_POSITIVE
    negative_parts = _load_style_list(styles_path, "negative") or NEGATIVE_PROMPT
    scene_parts = SCENE_MODIFIERS[scene_mode]

    weather_parts = [
        f"{forecast.condition.lower()} sky",
        f"{forecast.cloud_cover_percent}% cloud cover interpreted painterly",
        f"{forecast.humidity_percent}% humidity haze",
        f"{forecast.wind_speed_kph:.1f} kph wind suggested in grass movement",
    ]
    ordered = positive_parts + scene_parts + weather_parts
    # Stable de-duplication keeps prompt output deterministic.
    positive = ", ".join(dict.fromkeys(part.strip() for part in ordered if part.strip()))
    negative = ", ".join(dict.fromkeys(part.strip() for part in negative_parts if part.strip()))
    digest = hashlib.sha256(f"{forecast.location_name}:{scene_mode}:{seed}".encode()).hexdigest()
    summary = f"{scene_mode} Lowcountry marsh plate, {forecast.condition}, seed {seed}, ref {digest[:8]}"
    return PromptBundle(positive=positive, negative=negative, summary=summary)


def _load_style_list(path: str | Path | None, key: str) -> list[str]:
    if path is None:
        return []
    style_path = Path(path)
    if not style_path.exists():
        return []
    with style_path.open("rb") as handle:
        payload = tomllib.load(handle)
    values = payload.get("base", {}).get(key, [])
    if not isinstance(values, list):
        raise ValueError(f"Style prompt key base.{key} must be a list.")
    return [str(value) for value in values]
