from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

from weatherplate_generator.config import GeneratorConfig


@dataclass(frozen=True)
class CommandResult:
    args: list[str]
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class PublishResult:
    image_transfer: CommandResult
    manifest_transfer: CommandResult
    ingest: CommandResult
    render: CommandResult | None


class PublishError(RuntimeError):
    """Raised when publishing to the Pi fails."""


def build_scp_command(
    config: GeneratorConfig,
    local_path: str | Path,
    remote_path: str,
) -> list[str]:
    command = ["scp"]
    if config.ssh_identity_file:
        command.extend(["-i", str(Path(config.ssh_identity_file).expanduser())])
    command.extend([str(local_path), f"{config.pi_user}@{config.pi_host}:{shlex.quote(remote_path)}"])
    return command


def build_ssh_ingest_command(config: GeneratorConfig) -> list[str]:
    remote = (
        f"cd {shlex.quote(config.pi_repo_path)} && "
        f"PYTHONPATH=src {shlex.quote(config.remote_python_command)} -m weatherplate ingest "
        f"--image {shlex.quote(config.remote_inbox_image_path)} "
        f"--manifest {shlex.quote(config.remote_inbox_manifest_path)}"
    )
    return _ssh_command(config, remote)


def build_ssh_render_command(config: GeneratorConfig) -> list[str]:
    remote = (
        f"cd {shlex.quote(config.pi_repo_path)} && "
        f"PYTHONPATH=src {shlex.quote(config.remote_python_command)} -m weatherplate render "
        "--mode composite "
        "--base-image art/current/base-art.png "
        "--data examples/bluffton-sample.json "
        "--output output/current.png"
    )
    return _ssh_command(config, remote)


def publish_to_pi(
    config: GeneratorConfig,
    image_path: str | Path,
    manifest_path: str | Path,
    runner=subprocess.run,
) -> PublishResult:
    image_transfer = _run(build_scp_command(config, image_path, config.remote_inbox_image_path), runner)
    if image_transfer.returncode != 0:
        raise PublishError("SCP image transfer failed.")

    manifest_transfer = _run(build_scp_command(config, manifest_path, config.remote_inbox_manifest_path), runner)
    if manifest_transfer.returncode != 0:
        raise PublishError("SCP manifest transfer failed.")

    ingest = _run(build_ssh_ingest_command(config), runner)
    if ingest.returncode != 0:
        raise PublishError("Remote ingest failed.")

    render = _run(build_ssh_render_command(config), runner)
    if render.returncode != 0:
        raise PublishError("Remote composite render failed.")

    return PublishResult(
        image_transfer=image_transfer,
        manifest_transfer=manifest_transfer,
        ingest=ingest,
        render=render,
    )


def dry_run_commands(
    config: GeneratorConfig,
    image_path: str | Path,
    manifest_path: str | Path,
) -> list[list[str]]:
    return [
        build_scp_command(config, image_path, config.remote_inbox_image_path),
        build_scp_command(config, manifest_path, config.remote_inbox_manifest_path),
        build_ssh_ingest_command(config),
        build_ssh_render_command(config),
    ]


def _ssh_command(config: GeneratorConfig, remote: str) -> list[str]:
    command = ["ssh"]
    if config.ssh_identity_file:
        command.extend(["-i", str(Path(config.ssh_identity_file).expanduser())])
    command.extend([f"{config.pi_user}@{config.pi_host}", remote])
    return command


def _run(command: list[str], runner) -> CommandResult:
    completed = runner(command, capture_output=True, text=True)
    return CommandResult(
        args=command,
        returncode=int(completed.returncode),
        stdout=str(completed.stdout),
        stderr=str(completed.stderr),
    )

