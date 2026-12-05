from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from prepare_t01 import prepare_all


MODEL_CONFIGS = {
    "llama3.1-8b": ("llama3.1-8b.json", 128256),
    "qwen3-a3b-30b-moe": ("qwen3-a3b-30b-moe.json", 151936),
}
TOKENIZER_FILES = (
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def prepared_inputs_fixture(tmp_path: Path) -> dict[str, Any]:
    repo_root = tmp_path / "repo"
    config_root = repo_root / "data" / "config" / "models"
    config_root.mkdir(parents=True)
    upstream_root = tmp_path / "upstream"
    upstream_root.mkdir()
    output_root = tmp_path / "cache" / "models"
    mirror_preference = ["https://mirror-one.invalid/hf", "https://mirror-two.invalid/hf"]
    model_records: dict[str, Any] = {}
    payloads: dict[str, bytes] = {}

    for stem, (config_name, vocab_size) in MODEL_CONFIGS.items():
        config_bytes = json.dumps({"model_type": stem, "vocab_size": vocab_size}).encode()
        config_relative = f"data/config/models/{config_name}"
        (repo_root / config_relative).write_bytes(config_bytes)
        files = {}
        for filename in TOKENIZER_FILES:
            file_bytes = f"{stem}:{filename}:fixture".encode()
            payload_hash = sha256(file_bytes)
            payloads[payload_hash] = file_bytes
            source_url = f"{mirror_preference[0]}/{stem}/revision/{filename}"
            files[filename] = {
                "http_status": 200,
                "sha256": payload_hash,
                "source": {"url": source_url},
            }
        model_records[stem] = {
            "repo_id": f"fixture/{stem}",
            "revision": f"revision-{stem}",
            "frontier_config": config_relative,
            "frontier_config_sha256": sha256(config_bytes),
            "download_files": list(TOKENIZER_FILES),
            "files": files,
        }

    manifest_path = upstream_root / "files_manifest.json"
    manifest_path.write_text(json.dumps({
        "schema_version": 2,
        "mirror_preference": mirror_preference,
        "models": model_records,
    }))
    fetch_attempts: list[str] = []

    def fetch_file(url: str, destination: Path, expected_hash: str) -> None:
        fetch_attempts.append(url)
        if url.startswith(mirror_preference[0]):
            raise OSError("synthetic first-mirror failure")
        payload = payloads[expected_hash]
        destination.write_bytes(payload)
        assert sha256(payload) == expected_hash

    prepared = prepare_all(
        output_root=output_root,
        manifest_path=manifest_path,
        repo_root=repo_root,
        fetch_file=fetch_file,
    )
    return {
        "repo_root": repo_root,
        "manifest_path": manifest_path,
        "output_root": output_root,
        "prepared": prepared,
        "manifest": json.loads(manifest_path.read_text()),
        "fetch_attempts": fetch_attempts,
        "mirror_preference": mirror_preference,
    }
