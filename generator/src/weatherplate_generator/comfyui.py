from __future__ import annotations

import copy
import json
import shutil
import time
from pathlib import Path
from typing import Any

import requests

from weatherplate_generator.config import WorkflowNodes


class ComfyUIError(RuntimeError):
    """Raised for ComfyUI request, workflow, or response failures."""


def load_workflow(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ComfyUIError("ComfyUI workflow JSON must be an object.")
    return payload


def patch_workflow(
    workflow: dict[str, Any],
    nodes: WorkflowNodes,
    *,
    positive_prompt: str,
    negative_prompt: str,
    seed: int,
    width: int,
    height: int,
    checkpoint_name: str | None = None,
) -> dict[str, Any]:
    patched = copy.deepcopy(workflow)
    _set_node_input(patched, nodes.positive_prompt, "text", positive_prompt)
    _set_node_input(patched, nodes.negative_prompt, "text", negative_prompt)
    _set_node_input(patched, nodes.sampler, "seed", int(seed))
    _set_node_input(patched, nodes.latent_image, "width", int(width))
    _set_node_input(patched, nodes.latent_image, "height", int(height))
    _validate_node_inputs(patched, nodes.save_image, ["filename_prefix"])
    if checkpoint_name:
        _set_node_input(patched, nodes.checkpoint, "ckpt_name", checkpoint_name)
    else:
        _validate_node_inputs(patched, nodes.checkpoint, ["ckpt_name"])
    return patched


class ComfyUIClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: int,
        poll_interval_seconds: float,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.session = session or requests.Session()

    def run_workflow(
        self,
        workflow: dict[str, Any],
        save_node_id: str,
        output_directory: str | Path,
    ) -> Path:
        prompt_id = self.submit_workflow(workflow)
        history = self.poll_history(prompt_id)
        return self.fetch_output_image(history, prompt_id, save_node_id, output_directory)

    def submit_workflow(self, workflow: dict[str, Any]) -> str:
        response = self.session.post(f"{self.base_url}/prompt", json={"prompt": workflow}, timeout=30)
        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError as exc:
            raise ComfyUIError("ComfyUI /prompt returned non-JSON response.") from exc
        prompt_id = payload.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise ComfyUIError("ComfyUI /prompt response did not include prompt_id.")
        return prompt_id

    def poll_history(self, prompt_id: str) -> dict[str, Any]:
        deadline = time.monotonic() + self.timeout_seconds
        while time.monotonic() < deadline:
            response = self.session.get(f"{self.base_url}/history/{prompt_id}", timeout=30)
            response.raise_for_status()
            try:
                payload = response.json()
            except ValueError as exc:
                raise ComfyUIError("ComfyUI history returned non-JSON response.") from exc
            if not isinstance(payload, dict):
                raise ComfyUIError("ComfyUI history response must be an object.")
            entry = payload.get(prompt_id)
            if entry is None:
                time.sleep(self.poll_interval_seconds)
                continue
            if not isinstance(entry, dict):
                raise ComfyUIError("ComfyUI history entry is malformed.")
            status = entry.get("status", {})
            if isinstance(status, dict):
                status_text = str(status.get("status_str", "")).lower()
                if status_text in {"error", "failed"}:
                    raise ComfyUIError(f"ComfyUI workflow failed: {status}")
                if status.get("completed") is False:
                    raise ComfyUIError(f"ComfyUI workflow did not complete: {status}")
            if "outputs" not in entry:
                raise ComfyUIError("ComfyUI history entry is missing outputs.")
            return entry
        raise TimeoutError(f"ComfyUI workflow timed out after {self.timeout_seconds} seconds.")

    def fetch_output_image(
        self,
        history_entry: dict[str, Any],
        prompt_id: str,
        save_node_id: str,
        output_directory: str | Path,
    ) -> Path:
        outputs = history_entry.get("outputs")
        if not isinstance(outputs, dict):
            raise ComfyUIError("ComfyUI outputs are malformed.")
        save_output = outputs.get(save_node_id)
        if not isinstance(save_output, dict):
            raise ComfyUIError(f"ComfyUI output for save node {save_node_id!r} is missing.")
        images = save_output.get("images")
        if not isinstance(images, list) or not images:
            raise ComfyUIError(f"ComfyUI save node {save_node_id!r} produced no images.")
        first = images[0]
        if not isinstance(first, dict):
            raise ComfyUIError("ComfyUI image metadata is malformed.")

        output_dir = Path(output_directory)
        output_dir.mkdir(parents=True, exist_ok=True)
        target = output_dir / f"{prompt_id}.png"
        abs_path = first.get("abs_path")
        if isinstance(abs_path, str) and Path(abs_path).exists():
            shutil.copyfile(abs_path, target)
            return target

        filename = first.get("filename")
        if not isinstance(filename, str) or not filename:
            raise ComfyUIError("ComfyUI image metadata is missing filename.")
        response = self.session.get(
            f"{self.base_url}/view",
            params={
                "filename": filename,
                "subfolder": first.get("subfolder", ""),
                "type": first.get("type", "output"),
            },
            timeout=60,
        )
        response.raise_for_status()
        target.write_bytes(response.content)
        return target


def _set_node_input(
    workflow: dict[str, Any],
    node_id: str,
    input_name: str,
    value: Any,
) -> None:
    _validate_node_inputs(workflow, node_id, [input_name])
    workflow[node_id]["inputs"][input_name] = value


def _validate_node_inputs(
    workflow: dict[str, Any],
    node_id: str,
    input_names: list[str],
) -> None:
    if node_id not in workflow:
        raise ComfyUIError(f"Configured workflow node {node_id!r} is missing.")
    node = workflow[node_id]
    if not isinstance(node, dict):
        raise ComfyUIError(f"Workflow node {node_id!r} must be an object.")
    inputs = node.get("inputs")
    if not isinstance(inputs, dict):
        raise ComfyUIError(f"Workflow node {node_id!r} is missing inputs.")
    missing = [name for name in input_names if name not in inputs]
    if missing:
        raise ComfyUIError(
            f"Workflow node {node_id!r} is missing expected inputs: {', '.join(missing)}"
        )

