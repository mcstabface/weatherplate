from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class WorkflowNodes:
    positive_prompt: str
    negative_prompt: str
    sampler: str
    latent_image: str
    checkpoint: str
    save_image: str

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "WorkflowNodes":
        required = (
            "positive_prompt",
            "negative_prompt",
            "sampler",
            "latent_image",
            "checkpoint",
            "save_image",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise ValueError(f"Missing workflow_nodes fields: {', '.join(missing)}")
        return cls(**{key: str(payload[key]) for key in required})


@dataclass(frozen=True)
class GeneratorConfig:
    comfyui_base_url: str
    workflow_path: str
    forecast_json_path: str
    output_directory: str
    staging_directory: str
    archive_directory: str
    pi_host: str
    pi_user: str
    pi_repo_path: str
    ssh_identity_file: str
    remote_inbox_image_path: str
    remote_inbox_manifest_path: str
    remote_python_command: str
    image_width: int
    image_height: int
    generation_timeout_seconds: int
    poll_interval_seconds: float
    workflow_name: str
    workflow_version: str
    default_checkpoint: str
    default_seed_mode: str
    fixed_seed: int
    retain_local_generations: bool
    sanitize_generated_art: bool
    trim_top_percent: float
    trim_right_percent: float
    trim_bottom_percent: float
    trim_left_percent: float
    detect_light_border: bool
    light_border_threshold: float
    maximum_auto_trim_percent: float
    workflow_nodes: WorkflowNodes


def load_config(path: str | Path) -> GeneratorConfig:
    config_path = Path(path)
    with config_path.open("rb") as handle:
        payload = tomllib.load(handle)

    workflow_nodes_payload = payload.get("workflow_nodes")
    if not isinstance(workflow_nodes_payload, dict):
        raise ValueError("Missing [workflow_nodes] table.")

    required = {
        "comfyui_base_url",
        "workflow_path",
        "forecast_json_path",
        "output_directory",
        "staging_directory",
        "archive_directory",
        "pi_host",
        "pi_user",
        "pi_repo_path",
        "ssh_identity_file",
        "remote_inbox_image_path",
        "remote_inbox_manifest_path",
        "remote_python_command",
        "image_width",
        "image_height",
        "generation_timeout_seconds",
        "poll_interval_seconds",
        "workflow_name",
        "workflow_version",
        "default_checkpoint",
        "default_seed_mode",
        "fixed_seed",
        "retain_local_generations",
    }
    missing = sorted(key for key in required if key not in payload)
    if missing:
        raise ValueError(f"Missing config fields: {', '.join(missing)}")

    seed_mode = str(payload["default_seed_mode"])
    if seed_mode not in {"fixed", "daily", "random"}:
        raise ValueError("default_seed_mode must be fixed, daily, or random.")

    return GeneratorConfig(
        comfyui_base_url=str(payload["comfyui_base_url"]).rstrip("/"),
        workflow_path=_resolve_path(config_path, str(payload["workflow_path"])),
        forecast_json_path=_resolve_path(config_path, str(payload["forecast_json_path"])),
        output_directory=_resolve_path(config_path, str(payload["output_directory"])),
        staging_directory=_resolve_path(config_path, str(payload["staging_directory"])),
        archive_directory=_resolve_path(config_path, str(payload["archive_directory"])),
        pi_host=str(payload["pi_host"]),
        pi_user=str(payload["pi_user"]),
        pi_repo_path=str(payload["pi_repo_path"]),
        ssh_identity_file=str(payload["ssh_identity_file"]),
        remote_inbox_image_path=str(payload["remote_inbox_image_path"]),
        remote_inbox_manifest_path=str(payload["remote_inbox_manifest_path"]),
        remote_python_command=str(payload["remote_python_command"]),
        image_width=int(payload["image_width"]),
        image_height=int(payload["image_height"]),
        generation_timeout_seconds=int(payload["generation_timeout_seconds"]),
        poll_interval_seconds=float(payload["poll_interval_seconds"]),
        workflow_name=str(payload["workflow_name"]),
        workflow_version=str(payload["workflow_version"]),
        default_checkpoint=str(payload["default_checkpoint"]),
        default_seed_mode=seed_mode,
        fixed_seed=int(payload["fixed_seed"]),
        retain_local_generations=bool(payload["retain_local_generations"]),
        sanitize_generated_art=bool(payload.get("sanitize_generated_art", True)),
        trim_top_percent=float(payload.get("trim_top_percent", 2.0)),
        trim_right_percent=float(payload.get("trim_right_percent", 2.0)),
        trim_bottom_percent=float(payload.get("trim_bottom_percent", 6.0)),
        trim_left_percent=float(payload.get("trim_left_percent", 2.0)),
        detect_light_border=bool(payload.get("detect_light_border", True)),
        light_border_threshold=float(payload.get("light_border_threshold", 0.90)),
        maximum_auto_trim_percent=float(payload.get("maximum_auto_trim_percent", 10.0)),
        workflow_nodes=WorkflowNodes.from_dict(workflow_nodes_payload),
    )


def _resolve_path(config_path: Path, value: str) -> str:
    path = Path(value).expanduser()
    if path.is_absolute() or path.exists():
        return str(path)
    return str((config_path.parent / path).resolve())
