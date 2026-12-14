#!/usr/bin/env python3
"""Collect pinned Hugging Face file identities and build the T01 manifest.

The gated Meta repository exposes file identities through its tree endpoint even
when file downloads are denied. Public copies are accepted only after their
bytes match those identities: regular files use the Git blob SHA-1 and LFS files
use the LFS SHA-256. Large model weights are never downloaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


MIRRORS = (
    "https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror",
    "https://artifactory.stepfun-inc.com/artifactory/api/huggingfaceml/huggingface-mirror",
)
FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)
LLAMA_OFFICIAL_REVISION = "f4a84bcc480f3281dedf0f8d0d7da6be3a57742f"
LLAMA_CANDIDATES = (
    {
        "repo_id": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "revision": "e6d5338aa07a836803bfb874d19498b9ab918a04",
    },
    {
        "repo_id": "unsloth/Llama-3.1-8B-Instruct",
        "revision": "2f8563d9823175c14532d4cb880596456dd6d9a9",
    },
    {
        "repo_id": "aifeifei798/Meta-Llama-3.1-8B-Instruct",
        "revision": "0c65bc9a23fb254e90f7cd4ba4c61a2cc11ee18f",
    },
)
MODELS = {
    "llama3.1-8b": {
        "repo_id": "meta-llama/Llama-3.1-8B-Instruct",
        "revision": LLAMA_OFFICIAL_REVISION,
        "frontier_config": "data/config/models/llama3.1-8b.json",
        "candidates": LLAMA_CANDIDATES,
    },
    "qwen3-a3b-30b-moe": {
        "repo_id": "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "revision": "d253a4fc1cd1282cf04cb5ff05bfb05e3d84f879",
        "frontier_config": "data/config/models/qwen3-a3b-30b-moe.json",
        "candidates": (),
    },
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_id(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def curl_to_file(url: str, destination: Path, timeout: int, fail: bool = False) -> dict[str, Any]:
    command = [
        "curl",
        "--noproxy",
        "*",
        "--location",
        "--silent",
        "--show-error",
        "--max-time",
        str(timeout),
        "--output",
        str(destination),
        "--write-out",
        "%{http_code}\n%{size_download}\n%{url_effective}\n",
    ]
    if fail:
        command.insert(4, "--fail")
    command.append(url)
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    output = result.stdout.splitlines()
    if result.returncode != 0 or len(output) < 3:
        detail = result.stderr.strip() or f"curl exit status {result.returncode}"
        return {
            "http_status": int(output[0]) if output and output[0].isdigit() else None,
            "size_bytes": destination.stat().st_size if destination.exists() else None,
            "effective_url": output[2] if len(output) > 2 else None,
            "error": detail,
        }
    try:
        status = int(output[0])
        transferred = int(float(output[1]))
    except ValueError:
        return {
            "http_status": None,
            "size_bytes": destination.stat().st_size if destination.exists() else transferred if "transferred" in locals() else None,
            "effective_url": output[2],
            "error": "Could not parse curl status metadata",
        }
    return {
        "http_status": status,
        "size_bytes": destination.stat().st_size if destination.exists() else transferred,
        "effective_url": output[2],
        "error": None,
    }


def read_repo_api(repo_id: str, scratch: Path, label: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    attempts: list[dict[str, Any]] = []
    for mirror_index, mirror in enumerate(MIRRORS):
        destination = scratch / f"api-{label}-{mirror_index}-{repo_id.replace('/', '_')}.json"
        result = curl_to_file(f"{mirror}/api/models/{repo_id}", destination, timeout=60)
        attempt = {"mirror": mirror, "url": f"{mirror}/api/models/{repo_id}", **result}
        attempts.append(attempt)
        if result["http_status"] == 200:
            try:
                payload = json.loads(destination.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                attempt["error"] = f"Invalid model API JSON: {exc}"
                continue
            if payload.get("sha") and isinstance(payload.get("siblings"), list):
                return payload, attempts
            attempt["error"] = "Model API response lacks sha or siblings"
    return None, attempts


def read_repo_tree(
    repo_id: str,
    revision: str,
    scratch: Path,
    label: str,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    attempts: list[dict[str, Any]] = []
    for mirror_index, mirror in enumerate(MIRRORS):
        url = f"{mirror}/api/models/{repo_id}/tree/{revision}?recursive=true"
        destination = scratch / f"tree-{label}-{mirror_index}-{repo_id.replace('/', '_')}.json"
        result = curl_to_file(url, destination, timeout=120)
        attempt = {"mirror": mirror, "url": url, **result}
        attempts.append(attempt)
        if result["http_status"] != 200:
            continue
        try:
            payload = json.loads(destination.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            attempt["error"] = f"Invalid tree JSON: {exc}"
            continue
        if not isinstance(payload, list):
            attempt["error"] = "Tree response is not a list"
            continue
        files = {
            item["path"]: item
            for item in payload
            if isinstance(item, dict) and item.get("type") == "file" and item.get("path")
        }
        return files, attempts
    return {}, attempts


def recursive_diff(left: Any, right: Any, prefix: str = "") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in left:
                rows.append({"field": path, "frontier": "<missing>", "upstream": right[key], "equal": False})
            elif key not in right:
                rows.append({"field": path, "frontier": left[key], "upstream": "<missing>", "equal": False})
            else:
                rows.extend(recursive_diff(left[key], right[key], path))
        return rows
    if left != right:
        rows.append({"field": prefix, "frontier": left, "upstream": right, "equal": False})
    else:
        rows.append({"field": prefix, "frontier": left, "upstream": right, "equal": True})
    return rows


def markdown_value(value: Any) -> str:
    return "`" + json.dumps(value, ensure_ascii=False, sort_keys=True) + "`"


def official_identity(repo_id: str, revision: str, entry: dict[str, Any]) -> dict[str, Any]:
    lfs = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else None
    lfs_sha256 = lfs.get("oid") if lfs and lfs.get("oid") and set(str(lfs["oid"])) != {"*"} else None
    return {
        "repository": repo_id,
        "revision": revision,
        "size_bytes": entry.get("size"),
        "blob_id": entry.get("oid") if not lfs_sha256 else None,
        "lfs_sha256": lfs_sha256,
    }


def candidate_identity_matches(official: dict[str, Any], candidate: dict[str, Any]) -> bool:
    if candidate.get("size_bytes") != official.get("size_bytes"):
        return False
    if official.get("lfs_sha256"):
        candidate_sha256 = candidate.get("sha256") or candidate.get("computed_sha256")
        return candidate_sha256 == official["lfs_sha256"]
    return candidate.get("computed_blob_id") == official.get("blob_id")


def fetch_file_from_repo(
    repo_id: str,
    revision: str,
    filename: str,
    scratch: Path,
    label: str,
) -> tuple[dict[str, Any], Path | None]:
    attempts: list[dict[str, Any]] = []
    selected_path: Path | None = None
    for mirror_index, mirror in enumerate(MIRRORS):
        url = f"{mirror}/{repo_id}/resolve/{revision}/{filename}"
        destination = scratch / f"{label}-{filename.replace('/', '_')}-{mirror_index}.download"
        result = curl_to_file(url, destination, timeout=300)
        attempt = {"mirror": mirror, "url": url, **result}
        attempts.append(attempt)
        if result["http_status"] == 200:
            selected_path = destination
            break
    selected = next((item for item in attempts if item["http_status"] == 200), attempts[-1] if attempts else {})
    record = {
        "http_status": selected.get("http_status"),
        "size_bytes": selected.get("size_bytes"),
        "url": selected.get("url"),
        "effective_url": selected.get("effective_url"),
        "error": selected.get("error"),
        "attempts": attempts,
    }
    return record, selected_path


def candidate_file_checks(
    candidate: dict[str, str],
    official_files: dict[str, dict[str, Any]],
    scratch: Path,
    label: str,
) -> tuple[dict[str, Any], dict[str, Path]]:
    repo_id = candidate["repo_id"]
    revision = candidate["revision"]
    tree, tree_attempts = read_repo_tree(repo_id, revision, scratch, f"candidate-{label}")
    record: dict[str, Any] = {
        "repository": repo_id,
        "revision": revision,
        "tree_attempts": tree_attempts,
        "files": {},
    }
    paths: dict[str, Path] = {}
    for filename in FILES:
        entry = tree.get(filename)
        if entry is None:
            record["files"][filename] = {
                "http_status": None,
                "size_bytes": None,
                "computed_blob_id": None,
                "computed_sha256": None,
                "match": False,
                "error": "File is absent from candidate tree",
            }
            continue
        fetch_record, path = fetch_file_from_repo(repo_id, revision, filename, scratch, f"candidate-{label}")
        file_record: dict[str, Any] = {
            **fetch_record,
            "tree_identity": {
                "size_bytes": entry.get("size"),
                "blob_id": entry.get("oid") if not entry.get("lfs") else None,
                "lfs_sha256": (entry.get("lfs") or {}).get("oid"),
            },
            "computed_blob_id": None,
            "computed_sha256": None,
            "match": False,
        }
        if path is not None:
            data = path.read_bytes()
            file_record["size_bytes"] = len(data)
            file_record["computed_blob_id"] = git_blob_id(data)
            file_record["computed_sha256"] = sha256_bytes(data)
            official = official_files.get(filename)
            file_record["match"] = bool(official and candidate_identity_matches(
                official["identity"], file_record
            ))
            paths[filename] = path
        record["files"][filename] = file_record
    return record, paths


def collect(repo_root: Path, output_root: Path, scratch: Path) -> dict[str, Any]:
    scratch.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    result_manifest: dict[str, Any] = {
        "schema_version": 2,
        "mirror_preference": list(MIRRORS),
        "models": {},
    }
    comparisons: dict[str, list[dict[str, Any]]] = {}
    report_lines: list[str] = [
        "# vLLM 0.28.0 T01 upstream file evidence",
        "",
        "Official identities come from the pinned repository tree endpoint. Regular files use the Git blob SHA-1; LFS files use the LFS SHA-256. Public source files are staged only after their downloaded bytes match the official identity.",
        "",
        "## Official metadata",
        "",
        "| Model | File | Metadata HTTP | Size (bytes) | Blob ID | LFS SHA-256 | Metadata URL |",
        "| --- | --- | ---: | ---: | --- | --- | --- |",
    ]

    for stem, model in MODELS.items():
        repo_id = model["repo_id"]
        revision = model["revision"]
        upstream_dir = output_root / stem
        upstream_dir.mkdir(parents=True, exist_ok=True)
        api, api_attempts = read_repo_api(repo_id, scratch, f"official-{stem}")
        tree, tree_attempts = read_repo_tree(repo_id, revision, scratch, f"official-{stem}")
        metadata_url = next((item["url"] for item in tree_attempts if item.get("http_status") == 200), None)
        official_files: dict[str, dict[str, Any]] = {}
        for filename in FILES:
            entry = tree.get(filename)
            if entry is None:
                continue
            official_files[filename] = {
                "identity": official_identity(repo_id, revision, entry),
                "metadata": {
                    "url": metadata_url,
                    "http_status": next((item.get("http_status") for item in tree_attempts if item.get("http_status") == 200), None),
                },
                "tree_entry": entry,
            }
            identity = official_files[filename]["identity"]
            report_lines.append(
                f"| `{stem}` | `{filename}` | {official_files[filename]['metadata']['http_status'] or '—'} | {identity.get('size_bytes') or '—'} | `{identity.get('blob_id') or '—'}` | `{identity.get('lfs_sha256') or '—'}` | {metadata_url or '—'} |"
            )
        model_record: dict[str, Any] = {
            "repo_id": repo_id,
            "frontier_config": model["frontier_config"],
            "api_attempts": api_attempts,
            "tree_attempts": tree_attempts,
            "revision": revision,
            "gated": api.get("gated") if api else None,
            "official_metadata_url": metadata_url,
            "files": {},
            "candidate_checks": [],
        }
        selected_paths: dict[str, Path] = {}
        candidates = list(model.get("candidates", ()))
        for candidate_index, candidate in enumerate(candidates):
            candidate_record, candidate_paths = candidate_file_checks(
                candidate, official_files, scratch, f"{stem}-{candidate_index}"
            )
            model_record["candidate_checks"].append(candidate_record)
            for filename, path in candidate_paths.items():
                if candidate_record["files"][filename].get("match") and filename not in selected_paths:
                    selected_paths[filename] = path

        for filename in FILES:
            official_record = official_files.get(filename)
            if official_record is None:
                model_record["files"][filename] = {
                    "http_status": None,
                    "size_bytes": None,
                    "sha256": None,
                    "url": None,
                    "source": None,
                    "official_identity": None,
                    "official_metadata": None,
                    "official_file_attempts": [],
                    "candidate_match": None,
                    "error": "Not present in the pinned repository file list",
                }
                continue

            official_fetch, official_path = fetch_file_from_repo(
                repo_id, revision, filename, scratch, f"official-{stem}"
            )
            official_identity_record = official_record["identity"]
            source_record: dict[str, Any] | None = None
            source_path: Path | None = None
            if official_path is not None:
                data = official_path.read_bytes()
                computed = {
                    "size_bytes": len(data),
                    "computed_blob_id": git_blob_id(data),
                    "sha256": sha256_bytes(data),
                }
                if candidate_identity_matches(official_identity_record, {
                    "size_bytes": computed["size_bytes"],
                    "computed_blob_id": computed["computed_blob_id"],
                    "sha256": computed["sha256"],
                }):
                    source_record = {
                        "repository": repo_id,
                        "revision": revision,
                        "url": official_fetch["url"],
                        "public_url": official_fetch["url"],
                        "http_status": official_fetch["http_status"],
                        "size_bytes": computed["size_bytes"],
                        "sha256": computed["sha256"],
                        "computed_blob_id": computed["computed_blob_id"],
                        "kind": "official",
                    }
                    source_path = official_path
            if source_record is None and filename in selected_paths:
                source_path = selected_paths[filename]
                candidate_record = next(
                    record for record in model_record["candidate_checks"]
                    if record["files"].get(filename, {}).get("match")
                    and record["files"][filename].get("computed_sha256") == sha256_file(source_path)
                )
                candidate_file = candidate_record["files"][filename]
                source_record = {
                    "repository": candidate_record["repository"],
                    "revision": candidate_record["revision"],
                    "url": candidate_file["url"],
                    "public_url": candidate_file["url"],
                    "http_status": candidate_file["http_status"],
                    "size_bytes": candidate_file["size_bytes"],
                    "sha256": candidate_file["computed_sha256"],
                    "computed_blob_id": candidate_file["computed_blob_id"],
                    "kind": "public_copy",
                }
            file_record = {
                "http_status": source_record["http_status"] if source_record else official_fetch.get("http_status"),
                "size_bytes": source_record["size_bytes"] if source_record else official_fetch.get("size_bytes"),
                "sha256": source_record["sha256"] if source_record else None,
                "url": source_record["url"] if source_record else official_fetch.get("url"),
                "effective_url": official_fetch.get("effective_url"),
                "error": None if source_record else "No downloaded file matched the official identity",
                "attempts": official_fetch.get("attempts", []),
                "official_file_attempts": official_fetch.get("attempts", []),
                "official_identity": official_identity_record,
                "official_metadata": official_record["metadata"],
                "source": source_record,
                "candidate_match": {
                    "repository": source_record["repository"],
                    "revision": source_record["revision"],
                } if source_record and source_record["kind"] == "public_copy" else None,
                "candidate_results": [
                    {
                        "repository": candidate_record["repository"],
                        "revision": candidate_record["revision"],
                        **candidate_record["files"].get(filename, {}),
                    }
                    for candidate_record in model_record["candidate_checks"]
                ],
            }
            model_record["files"][filename] = file_record
            if source_path is not None:
                selected_paths[filename] = source_path

        local_config_path = repo_root / model["frontier_config"]
        model_record["frontier_config_sha256"] = sha256_file(local_config_path) if local_config_path.is_file() else None
        model_record["download_files"] = [
            filename
            for filename in FILES
            if filename != "config.json" and model_record["files"][filename].get("source")
        ]
        upstream_config_path = selected_paths.get("config.json")
        if upstream_config_path is not None and local_config_path.is_file():
            config_path = upstream_dir / "config.json"
            data = upstream_config_path.read_bytes()
            if config_path.exists() and config_path.read_bytes() != data:
                raise FileExistsError(f"Existing upstream config differs from verified bytes: {config_path}")
            config_path.write_bytes(data)
            upstream_data = json.loads(data)
            frontier_data = json.loads(local_config_path.read_text())
            comparisons[stem] = recursive_diff(frontier_data, upstream_data)
            model_record["config_comparison"] = comparisons[stem]
        else:
            comparisons[stem] = []
            model_record["config_comparison"] = None
        model_record["d15"] = None
        if stem == "llama3.1-8b" and upstream_config_path is not None:
            upstream_data = json.loads(upstream_config_path.read_text())
            frontier_data = json.loads(local_config_path.read_text())
            model_record["d15"] = {
                "official_vocab_size": upstream_data.get("vocab_size"),
                "official_eos_token_id": upstream_data.get("eos_token_id"),
                "frontier_vocab_size": frontier_data.get("vocab_size"),
                "frontier_eos_token_id": frontier_data.get("eos_token_id"),
                "condition_satisfied": upstream_data.get("vocab_size") == 128256,
                "frontier_config_sha256": model_record["frontier_config_sha256"],
            }
        result_manifest["models"][stem] = model_record

    report_lines.extend(["", "## File source and candidate checks", ""])
    for stem, model in MODELS.items():
        record = result_manifest["models"][stem]
        report_lines.extend([f"### `{stem}`", ""])
        for filename in FILES:
            file_record = record["files"][filename]
            identity = file_record.get("official_identity")
            report_lines.extend([
                f"#### `{filename}`",
                "",
                f"Official identity: `{json.dumps(identity, ensure_ascii=False, sort_keys=True) if identity else 'unavailable'}`.",
                "",
                "| Candidate/source | Revision | HTTP | Size | Computed blob ID | Computed SHA-256 | Match | URL |",
                "| --- | --- | ---: | ---: | --- | --- | --- | --- |",
            ])
            for candidate in file_record.get("candidate_results", []):
                report_lines.append(
                    f"| `{candidate.get('repository')}` | `{candidate.get('revision')}` | {candidate.get('http_status') or '—'} | {candidate.get('size_bytes') or '—'} | `{candidate.get('computed_blob_id') or '—'}` | `{candidate.get('computed_sha256') or '—'}` | {'yes' if candidate.get('match') else 'no'} | {candidate.get('url') or '—'} |"
                )
            source = file_record.get("source")
            if source:
                report_lines.append(
                    f"| selected `{source['kind']}` | `{source['revision']}` | {source['http_status']} | {source['size_bytes']} | `{source['computed_blob_id']}` | `{source['sha256']}` | yes | {source['url']} |"
                )
            else:
                report_lines.append("| selected source | — | — | — | — | — | no | — |")
            report_lines.append("")

        report_lines.extend([
            "## Config comparison",
            "",
            f"Pinned revision: `{record['revision']}`.",
            "",
            "| Field | Checked-in Frontier | Upstream | Equal |",
            "| --- | --- | --- | --- |",
        ])
        if record["config_comparison"] is None:
            report_lines.append("| _comparison unavailable_ | Upstream config was not verified | — | — |")
        else:
            for row in record["config_comparison"]:
                report_lines.append(
                    f"| `{row['field']}` | {markdown_value(row['frontier'])} | {markdown_value(row['upstream'])} | {'yes' if row['equal'] else 'no'} |"
                )
        report_lines.append("")

    llama_record = result_manifest["models"]["llama3.1-8b"]
    d15 = llama_record.get("d15")
    if d15:
        d15_text = (
            f"The verified official Llama config reports `vocab_size={d15['official_vocab_size']}` and "
            f"`eos_token_id={json.dumps(d15['official_eos_token_id'])}`. The checked-in Frontier config now reports "
            f"`vocab_size={d15['frontier_vocab_size']}` and `eos_token_id={json.dumps(d15['frontier_eos_token_id'])}`. "
            f"D15 condition satisfied: `{d15['condition_satisfied']}`. The pinned Frontier config hash is "
            f"`{d15['frontier_config_sha256']}`."
        )
    else:
        d15_text = (
            "The checked-in Llama config reports `vocab_size=128258` and `eos_token_id=[128256, 128001, 128008, 128009]`, "
            "but no verified official config bytes were available. D15 remains unresolved and the worker must fail closed."
        )
    report_lines.extend(["## D15 result", "", d15_text, ""])

    manifest_path = output_root / "files_manifest.json"
    report_path = output_root / "config_comparison.md"
    manifest_path.write_text(json.dumps(result_manifest, indent=2, ensure_ascii=False) + "\n")
    report_path.write_text("\n".join(report_lines))
    return result_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        default=Path(os.environ.get("FRONTIER_TMP_ROOT", "/data/ycfeng/tmp")) / "v028-h800-upstream",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "upstream")
    args = parser.parse_args()
    try:
        manifest = collect(args.repo_root.resolve(), args.output_dir.resolve(), args.scratch_dir.resolve())
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, StopIteration) as exc:
        print(f"upstream collection failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        stem: {
            "revision": model["revision"],
            "frontier_config_sha256": model["frontier_config_sha256"],
            "files": {
                name: {
                    "http_status": row["http_status"],
                    "size_bytes": row["size_bytes"],
                    "sha256": row["sha256"],
                    "source": row["source"],
                }
                for name, row in model["files"].items()
            },
        }
        for stem, model in manifest["models"].items()
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
