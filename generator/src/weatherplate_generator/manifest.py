from __future__ import annotations

import json
import socket
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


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

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ValueError("schema_version must be 1.")
        _parse_datetime(self.generated_at)
        for name in (
            "generator_host",
            "workflow_name",
            "workflow_version",
            "prompt_summary",
            "sha256",
            "weather_scene",
            "generation_status",
        ):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} must be non-empty.")
        if self.source_width <= 0 or self.source_height <= 0:
            raise ValueError("source dimensions must be positive.")
        if len(self.sha256) != 64:
            raise ValueError("sha256 must be a 64-character hex digest.")
        int(self.sha256, 16)
        if self.generation_status != "success":
            raise ValueError("generation_status must be success.")

    def to_json(self) -> str:
        self.validate()
        return json.dumps(asdict(self), indent=2, sort_keys=True) + "\n"


def build_manifest(
    *,
    workflow_name: str,
    workflow_version: str,
    prompt_summary: str,
    seed: int,
    source_width: int,
    source_height: int,
    sha256: str,
    weather_scene: str,
    generation_status: str = "success",
) -> ArtworkManifest:
    manifest = ArtworkManifest(
        schema_version=1,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        generator_host=socket.gethostname(),
        workflow_name=workflow_name,
        workflow_version=workflow_version,
        prompt_summary=prompt_summary,
        seed=seed,
        source_width=source_width,
        source_height=source_height,
        sha256=sha256,
        weather_scene=weather_scene,
        generation_status=generation_status,
    )
    manifest.validate()
    return manifest


def write_manifest(path: str | Path, manifest: ArtworkManifest) -> Path:
    manifest_path = Path(path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    return manifest_path


def load_manifest(path: str | Path) -> ArtworkManifest:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Manifest JSON must be an object.")
    manifest = ArtworkManifest(**payload)
    manifest.validate()
    return manifest


def _parse_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))

