from __future__ import annotations

import json
from pathlib import Path

import pytest

from prepared_inputs import expected_model_manifest, read_upstream_manifest, verify_prepared_models


def test_cpu_preparation_builds_weight_free_directories_and_uses_manifest_mirrors(prepared_inputs_fixture):
    fixture = prepared_inputs_fixture
    assert set(fixture["prepared"]) == {"llama3.1-8b", "qwen3-a3b-30b-moe"}
    assert len(fixture["fetch_attempts"]) == 2 * 3 * 2
    for index in range(0, len(fixture["fetch_attempts"]), 2):
        assert fixture["fetch_attempts"][index].startswith(fixture["mirror_preference"][0])
        assert fixture["fetch_attempts"][index + 1].startswith(fixture["mirror_preference"][1])
    for stem, model_path in fixture["prepared"].items():
        model = fixture["manifest"]["models"][stem]
        expected_entries = set(model["download_files"]) | {"config.json", "PREPARED_MANIFEST.json"}
        assert {entry.name for entry in model_path.iterdir()} == expected_entries
        prepared_manifest = json.loads((model_path / "PREPARED_MANIFEST.json").read_text())
        assert prepared_manifest["repo_id"] == model["repo_id"]
        assert set(prepared_manifest["files"]) == expected_entries - {"PREPARED_MANIFEST.json"}
        assert all((model_path / filename).is_file() for filename in model["download_files"])
    second = verify_prepared_models(
        fixture["output_root"], fixture["manifest_path"], fixture["repo_root"]
    )
    assert set(second) == set(fixture["prepared"])


def test_prepared_verifier_names_missing_file(prepared_inputs_fixture):
    fixture = prepared_inputs_fixture
    missing = fixture["prepared"]["llama3.1-8b"] / "tokenizer.json"
    missing.unlink()
    with pytest.raises(RuntimeError, match="tokenizer.json"):
        verify_prepared_models(
            fixture["output_root"], fixture["manifest_path"], fixture["repo_root"]
        )


def test_prepared_verifier_names_altered_file(prepared_inputs_fixture):
    fixture = prepared_inputs_fixture
    altered = fixture["prepared"]["qwen3-a3b-30b-moe"] / "generation_config.json"
    altered.write_text("altered")
    with pytest.raises(RuntimeError, match="generation_config.json"):
        verify_prepared_models(
            fixture["output_root"], fixture["manifest_path"], fixture["repo_root"]
        )


def test_manifest_public_copy_special_tokens_file_is_prepared_when_pinned():
    manifest = read_upstream_manifest()
    expected = expected_model_manifest("llama3.1-8b", manifest["models"]["llama3.1-8b"])
    assert "special_tokens_map.json" in expected["files"]
    assert {"generation_config.json", "tokenizer.json", "tokenizer_config.json"}.issubset(
        expected["files"]
    )
