"""Parser for official examples/architecture/**/*.sh presets and CLI round-trip serializer."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

_VAR_DEFAULT_RE = re.compile(r'^(?:export\s+)?([A-Z0-9_]+)="\$\{\1:-(.*)\}"$')
_VAR_PLAIN_RE = re.compile(r'^(?:export\s+)?([A-Z0-9_]+)=("([^"]*)"|([^\s#]+))')
_EXEC_WRAPPER_RE = re.compile(r'^\s*exec\s+bash\s+"\$SCRIPT_DIR/([^"]+)"')
_CMD_BLOCK_RE = re.compile(r"^CMD=\((.*?)\n\)", re.DOTALL | re.MULTILINE)
_CMD_APPEND_MULTI_RE = re.compile(r"^CMD\+=\((.*?)\n\)", re.DOTALL | re.MULTILINE)
_CMD_APPEND_SINGLE_RE = re.compile(r"^CMD\+=\(([^\n]+)\)$", re.MULTILINE)
_TOKEN_RE = re.compile(r'"((?:\\.|[^"\\])*)"|(\S+)')
_INLINE_VAR_RE = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}|\$([A-Z0-9_]+)")


def _unescape_bash_dquote(raw: str) -> str:
    return raw.replace('\\"', '"').replace("\\\\", "\\")


def _coerce_value(raw: str) -> Any:
    stripped = raw.strip()
    low = stripped.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    try:
        if "." not in stripped and "e" not in low:
            return int(stripped)
        return float(stripped)
    except ValueError:
        return raw


def _expand_vars(token: str, env_vars: dict[str, str], repo_root: Path) -> str:
    def _sub(match: re.Match[str]) -> str:
        var_name = match.group(1) or match.group(3)
        fallback = match.group(2)
        if var_name == "REPO_ROOT":
            return str(repo_root)
        if var_name in env_vars:
            return env_vars[var_name]
        if fallback is not None:
            return fallback
        return match.group(0)

    return _INLINE_VAR_RE.sub(_sub, token)


def _extract_env_and_cmd(
    script_path: Path,
    repo_root: Path,
    inherited_env: dict[str, str] | None = None,
    visited: set[Path] | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    resolved = script_path.resolve()
    seen = set(visited or set())
    if resolved in seen or not resolved.is_file():
        return (dict(inherited_env or {"REPO_ROOT": str(repo_root)}), {})
    seen.add(resolved)

    text = resolved.read_text(encoding="utf-8")
    env_vars: dict[str, str] = {"REPO_ROOT": str(repo_root)}
    if inherited_env:
        env_vars.update(inherited_env)

    # Extract VAR="${VAR:-default}" (only applied if not already set by wrapper)
    # and explicit VAR=value / export VAR=value overrides.
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m_def = _VAR_DEFAULT_RE.match(stripped)
        if m_def:
            var_name, default_val = m_def.group(1), _unescape_bash_dquote(m_def.group(2))
            if var_name not in env_vars:
                env_vars[var_name] = _expand_vars(default_val, env_vars, repo_root)
            continue
        m_plain = _VAR_PLAIN_RE.match(stripped)
        if m_plain:
            var_name = m_plain.group(1)
            raw_val = (
                _unescape_bash_dquote(m_plain.group(3))
                if m_plain.group(3) is not None
                else m_plain.group(4)
            )
            if var_name not in {"REPO_ROOT", "SCRIPT_DIR", "PYTHONPATH"} and "$(" not in raw_val:
                if var_name not in env_vars:
                    env_vars[var_name] = _expand_vars(raw_val, env_vars, repo_root)

    # Follow wrapper scripts of the form: exec bash "$SCRIPT_DIR/target.sh" ...
    for line in text.splitlines():
        m_exec = _EXEC_WRAPPER_RE.match(line)
        if m_exec:
            target = (resolved.parent / m_exec.group(1)).resolve()
            return _extract_env_and_cmd(target, repo_root, env_vars, seen)

    def _parse_cmd_tokens(block: str, out: dict[str, Any]) -> None:
        # Strip whole-line comments before tokenizing
        cleaned_lines = [
            ln for ln in block.splitlines() if not ln.lstrip().startswith("#")
        ]
        cleaned_block = "\n".join(cleaned_lines)
        raw_tokens = [
            _unescape_bash_dquote(m.group(1)) if m.group(1) is not None else m.group(2)
            for m in _TOKEN_RE.finditer(cleaned_block)
        ]
        i = 0
        while i < len(raw_tokens) and not raw_tokens[i].startswith("--"):
            i += 1
        while i < len(raw_tokens):
            tok = raw_tokens[i]
            if tok == '"$@"' or tok == "$@":
                i += 1
                continue
            if tok.startswith("--no-"):
                out[tok[5:]] = False
                i += 1
            elif tok.startswith("--"):
                key = tok[2:]
                vals: list[str] = []
                j = i + 1
                while j < len(raw_tokens) and not raw_tokens[j].startswith("--"):
                    if raw_tokens[j] not in {'"$@"', "$@"}:
                        vals.append(_expand_vars(raw_tokens[j], env_vars, repo_root))
                    j += 1
                if not vals:
                    out[key] = True
                elif len(vals) == 1:
                    out[key] = _coerce_value(vals[0])
                else:
                    out[key] = [_coerce_value(v) for v in vals]
                i = j
            else:
                i += 1

    params: dict[str, Any] = {}
    cmd_match = _CMD_BLOCK_RE.search(text)
    if cmd_match:
        _parse_cmd_tokens(cmd_match.group(1), params)

    # Also parse top-level unconditional CMD+=(...) blocks (both single-line and multi-line)
    for m_append in _CMD_APPEND_MULTI_RE.finditer(text):
        _parse_cmd_tokens(m_append.group(1), params)
    for m_append in _CMD_APPEND_SINGLE_RE.finditer(text):
        _parse_cmd_tokens(m_append.group(1), params)

    # Honor common conditional flag blocks in official scripts
    if "ENABLE_CHUNKED_PREFILL" in env_vars:
        chunked_on = env_vars["ENABLE_CHUNKED_PREFILL"].lower() == "true"
        if "--cluster_config_prefill_replica_scheduler_config_enable_chunked_prefill" in text:
            params["cluster_config_prefill_replica_scheduler_config_enable_chunked_prefill"] = (
                chunked_on
            )
        else:
            params["vllm_v1_scheduler_config_enable_chunked_prefill"] = chunked_on
    if "ENABLE_PREFIX_CACHING" in env_vars:
        params["vllm_v1_scheduler_config_enable_prefix_caching"] = (
            env_vars["ENABLE_PREFIX_CACHING"].lower() == "true"
        )
    if "ENABLE_DUMMY_MODE" in env_vars:
        dummy_on = env_vars["ENABLE_DUMMY_MODE"].lower() == "true"
        params["random_forrest_execution_time_predictor_config_enable_dummy_mode"] = dummy_on
        if dummy_on and "DUMMY_EXEC_TIME_MS" in env_vars:
            params["random_forrest_execution_time_predictor_config_dummy_execution_time_ms"] = (
                _coerce_value(env_vars["DUMMY_EXEC_TIME_MS"])
            )
    if "ENABLE_SPEC_DECODE" in env_vars:
        params["speculative_decoding_config_enabled"] = (
            env_vars["ENABLE_SPEC_DECODE"].lower() == "true"
        )
    if "ENABLE_CUDA_GRAPH" in env_vars and env_vars["ENABLE_CUDA_GRAPH"].lower() == "true":
        params["use_cuda_graph"] = True
        params.setdefault("cudagraph_capture_sizes", [8, 16, 32, 64])

    return env_vars, params


def _parse_script(script_path: Path, examples_root: Path, repo_root: Path) -> dict[str, Any] | None:
    text = script_path.read_text(encoding="utf-8")
    rel = script_path.relative_to(examples_root)
    parts = rel.parts
    # Only include canonical <category>/<mode>/<script>.sh presets (skip top-level aliases)
    if len(parts) < 3:
        return None

    category = parts[0]
    mode = parts[1]
    preset_id = str(rel.with_suffix("")).replace("\\", "/")

    # Extract header comments for description
    desc_lines: list[str] = []
    for line in text.splitlines()[1:18]:
        stripped = line.strip()
        if stripped.startswith("#"):
            content = stripped.lstrip("#").strip()
            if content and not content.startswith("==="):
                desc_lines.append(content)
        elif stripped:
            break
    description = " ".join(desc_lines[:3])

    _, params = _extract_env_and_cmd(script_path, repo_root)
    if not params:
        return None

    # Normalize single-value CLI flags for array-typed schema fields (e.g. --thinking_round_prefill_tokens 64)
    from ui.studio.server.schema import get_studio_schema

    schema_fields = get_studio_schema()["fields"]
    for key, val in list(params.items()):
        if schema_fields.get(key, {}).get("type") == "array" and not isinstance(val, list):
            params[key] = [val]

    # Make output dir relative to outputs/ cleanly
    if "metrics_config_output_dir" in params:
        out_val = str(params["metrics_config_output_dir"])
        repo_str = str(repo_root)
        if out_val.startswith(repo_str):
            params["metrics_config_output_dir"] = out_val[len(repo_str) :].lstrip("/")

    title = script_path.stem.replace("_", " ").title()
    return {
        "id": preset_id,
        "title": title,
        "category": category,
        "mode": mode,
        "description": description,
        "script_path": str(script_path.relative_to(repo_root)),
        "params": params,
    }


def load_presets(repo_root: Path) -> list[dict[str, Any]]:
    """Scan examples/architecture/{co-location,pdd,pd-af-disagg}/**/*.sh into preset entries."""
    examples_root = repo_root / "examples" / "architecture"
    if not examples_root.is_dir():
        return []

    presets: list[dict[str, Any]] = []
    for script_path in sorted(examples_root.rglob("*.sh")):
        if script_path.name in {"run_all.sh", "run_dummy_smoke_matrix.sh"}:
            continue
        parsed = _parse_script(script_path, examples_root, repo_root)
        if parsed is not None:
            presets.append(parsed)
    return presets


def _is_flag_like_string(val: Any) -> bool:
    return isinstance(val, str) and val.lstrip().startswith("-")


def build_cli_args(
    params: dict[str, Any], schema_fields: dict[str, dict[str, Any]]
) -> list[str]:
    """Serialize a validated Studio config dict into Frontier CLI args safely."""
    args: list[str] = []
    for key, val in params.items():
        if val is None or val == "":
            continue
        meta = schema_fields.get(key)
        if meta is None:
            raise ValueError(f"Unknown Frontier configuration field: {key!r}")
        field_type = meta.get("type")

        if field_type == "boolean":
            if not isinstance(val, bool):
                raise ValueError(f"Field '{key}' expects a boolean, got {type(val).__name__}.")
            args.append(f"--{key}" if val else f"--no-{key}")
        elif field_type == "integer":
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"Field '{key}' expects an integer, got {type(val).__name__}.")
            args.extend([f"--{key}", str(val)])
        elif field_type == "number":
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"Field '{key}' expects a finite number, got {val!r}.")
            args.extend([f"--{key}", str(val)])
        elif field_type == "array":
            if not isinstance(val, (list, tuple)):
                raise ValueError(f"Field '{key}' expects an array, got {type(val).__name__}.")
            if len(val) > 0:
                item_type = meta.get("item_type")
                serialized_items: list[str] = []
                for item in val:
                    if isinstance(item, (list, tuple, dict)) or item is None:
                        raise ValueError(f"Field '{key}' contains invalid array item {item!r}.")
                    if item_type == "boolean":
                        if not isinstance(item, bool):
                            raise ValueError(f"Field '{key}' expects boolean array items, got {item!r}.")
                        serialized_items.append("true" if item else "false")
                        continue
                    if item_type == "integer":
                        if isinstance(item, bool) or not isinstance(item, int):
                            raise ValueError(f"Field '{key}' expects integer array items, got {item!r}.")
                    elif item_type == "number":
                        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
                            raise ValueError(f"Field '{key}' expects finite numeric array items, got {item!r}.")
                    elif item_type == "string":
                        if not isinstance(item, str):
                            raise ValueError(f"Field '{key}' expects string array items, got {item!r}.")
                        if _is_flag_like_string(item):
                            raise ValueError(f"Field '{key}' cannot contain flag-like operand {item!r}.")
                    elif _is_flag_like_string(item):
                        raise ValueError(f"Field '{key}' cannot contain flag-like operand {item!r}.")
                    serialized_items.append(str(item))
                args.append(f"--{key}")
                args.extend(serialized_items)
        elif field_type == "object":
            if not isinstance(val, dict):
                raise ValueError(f"Field '{key}' expects a JSON object, got {type(val).__name__}.")
            value_type = meta.get("value_type")
            for k, v in val.items():
                if not isinstance(k, str):
                    raise ValueError(f"Field '{key}' expects string object keys, got {k!r}.")
                if value_type == "boolean":
                    if not isinstance(v, bool):
                        raise ValueError(f"Field '{key}' expects boolean object values, got {v!r}.")
                elif value_type == "integer":
                    if isinstance(v, bool) or not isinstance(v, int):
                        raise ValueError(f"Field '{key}' expects integer object values, got {v!r}.")
                elif value_type == "number":
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                        raise ValueError(f"Field '{key}' expects finite numeric object values, got {v!r}.")
                elif value_type == "string":
                    if not isinstance(v, str):
                        raise ValueError(f"Field '{key}' expects string object values, got {v!r}.")
                elif isinstance(v, (list, tuple, dict)) or (isinstance(v, float) and not math.isfinite(v)):
                    raise ValueError(f"Field '{key}' contains invalid object value {v!r}.")
            args.extend([f"--{key}", json.dumps(val, allow_nan=False)])
        else:
            if not isinstance(val, str):
                raise ValueError(f"Field '{key}' expects a string, got {type(val).__name__}.")
            if _is_flag_like_string(val):
                raise ValueError(f"Field '{key}' cannot start with '-' ({val!r}).")
            args.extend([f"--{key}", val])
    return args
