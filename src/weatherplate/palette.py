from __future__ import annotations

from dataclasses import dataclass

RGBColor = tuple[int, int, int]


@dataclass(frozen=True)
class Palette:
    name: str
    warm_ivory: RGBColor
    charcoal: RGBColor
    muted_blue_gray: RGBColor
    marsh_green: RGBColor
    ochre: RGBColor
    rust_red: RGBColor
    muted_teal: RGBColor


LOWCOUNTRY = Palette(
    name="lowcountry",
    warm_ivory=(238, 229, 205),
    charcoal=(40, 43, 40),
    muted_blue_gray=(109, 130, 142),
    marsh_green=(77, 103, 75),
    ochre=(178, 132, 58),
    rust_red=(137, 69, 51),
    muted_teal=(67, 123, 116),
)

PALETTES: dict[str, Palette] = {
    LOWCOUNTRY.name: LOWCOUNTRY,
}


def get_palette(name: str) -> Palette:
    try:
        return PALETTES[name]
    except KeyError as exc:
        available = ", ".join(sorted(PALETTES))
        raise ValueError(f"Unknown palette '{name}'. Available palettes: {available}") from exc

