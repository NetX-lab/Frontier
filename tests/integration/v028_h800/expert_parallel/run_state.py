"""Read the native completion receipt shared by trace and routing analysis."""

import json
from pathlib import Path
from typing import Any


def read_run_state(run_path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    if not run_path.is_file():
        return None, [f"run state is missing: {run_path.name}"]
    try:
        state = json.loads(run_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return None, [f"run state could not be read: {type(error).__name__}: {error}"]
    if not isinstance(state, dict):
        return None, ["run state must be a JSON object"]
    errors: list[str] = []
    if state.get("status") != "succeeded":
        errors.append(f"run status is {state.get('status')!r}")
    for field in ("error", "trace_archive_error", "observer_archive_error"):
        value = state.get(field)
        if value:
            errors.append(f"run {field}: {value}")
    if "errors" in state:
        value = state["errors"]
        if isinstance(value, list):
            errors.extend(f"run errors: {item}" for item in value)
        else:
            errors.append(f"run errors must be a list: {value!r}")
    for field in ("cleanup_errors", "observer_errors", "observer_alignment_errors"):
        value = state.get(field)
        if isinstance(value, list):
            errors.extend(f"run {field}: {item}" for item in value)
        elif value:
            errors.append(f"run {field} must be a list: {value!r}")
    shutdown = state.get("shutdown")
    if isinstance(shutdown, dict) and shutdown.get("shutdown_clean") is not True:
        errors.append(f"run shutdown was not clean: {shutdown}")
    if state.get("observer_status") not in (None, "complete"):
        errors.append(f"observer status is {state.get('observer_status')!r}")
    return state, errors
