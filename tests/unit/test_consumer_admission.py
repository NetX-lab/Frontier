"""Unit tests for the two-route consumer admission gateway and preflight pinning."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from types import SimpleNamespace

import pytest

from frontier import main as frontier_main
from frontier.types import MeasurementType
from frontier.config import (
    SimulationConfig,
    SpeculativeDecodingConfig,
    global_vars,
)
from frontier.config.quantization_manager import QuantizationManager
from frontier.execution_time_predictor.step5 import (
    load_step5_attention_input_union,
    load_step5_attention_rows,
)
from frontier.provenance import (
    AdmissionError,
    AdmissionPolicy,
    HISTORICAL_ALLOWLIST_FILENAME,
    PRODUCER_FAMILIES,
    ProvenanceEnvelopeV2,
    admit_path,
    build_run_admission_snapshot,
    canonical_sha256,
    file_sha256,
    generation_dir,
    has_admitted_or_present_input,
    load_historical_allowlist,
    open_admitted_binary,
    open_admitted_text,
    read_admitted_bytes,
    read_admitted_external_qualified_json,
    read_admitted_json,
    read_admitted_text,
)
from frontier.simulator import Simulator
from frontier.spec_decode.proposer_profile import load_decode_draft_proposer_latency_profile
from frontier.training import cli as training_cli
from frontier.utils.admitted_io import read_admitted_csv, read_admitted_csv_with_metadata
from tests.helpers.provenance_fixtures import (
    publish_test_generation,
    write_external_qualified_receipt,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOWLIST_PATH = REPO_ROOT / "data" / "profiling" / "vllm" / HISTORICAL_ALLOWLIST_FILENAME


@pytest.fixture(autouse=True)
def _reset_simulation_globals():
    """Reset process-wide config and quantization singletons around every test."""

    def _reset() -> None:
        global_vars.reset_global_vars()
        QuantizationManager._instance = None
        QuantizationManager._initialized = False
        global_vars.QUANTIZATION_MANAGER = None

    _reset()
    try:
        yield
    finally:
        _reset()


def _write_csv(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _proposer_profile_payload() -> dict:
    return {
        "entries": [
            {
                "method": "deepseek_mtp",
                "model_name": "Qwen/Qwen2.5-7B-Instruct",
                "attn_tp_size": 1,
                "num_speculative_tokens": 1,
                "spec_verify_request_count": 1,
                "latency_ms": 0.42,
            }
        ],
        "metadata": {"source": "unit_test"},
    }


def _copy_allowlisted_repo_subset(tmp_path: Path, relpath: str) -> tuple[Path, Path, Path]:
    repo_copy = tmp_path / "repo"
    allowlist_dest = repo_copy / "data" / "profiling" / "vllm" / HISTORICAL_ALLOWLIST_FILENAME
    allowlist_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ALLOWLIST_PATH, allowlist_dest)
    target = repo_copy / "data" / "profiling" / "vllm" / relpath
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data" / "profiling" / "vllm" / relpath, target)
    return repo_copy, allowlist_dest, target


# ---------------------------------------------------------------------------
# Route 1: Staged per-family generations
# ---------------------------------------------------------------------------


def test_route1_resolves_staged_path_and_populates_hardware_metadata(tmp_path: Path) -> None:
    root = tmp_path / "compute"
    csv_src = _write_csv(tmp_path / "src_linear_op.csv", "m,n,k,time_us\n128,128,128,4.2\n")
    manifest, flat_paths = publish_test_generation(
        root,
        "linear_op",
        {"linear_op.csv": csv_src},
        vllm_version_label="v0.10.2",
        device_sku="h800",
        device_names=("NVIDIA H800",),
        mirror_flat=True,
    )
    flat_path = root / "linear_op.csv"
    staged_path = generation_dir(root, "linear_op", manifest.generation_id) / "linear_op.csv"
    assert flat_paths["linear_op.csv"] == flat_path

    admitted = admit_path(
        flat_path,
        policy=AdmissionPolicy.strict(expected_vllm_version="v0.10.2"),
        producer_family="linear_op",
    )

    assert admitted.route == "staged_generation"
    assert admitted.requested_path == Path(os.path.abspath(os.fspath(flat_path)))
    assert admitted.resolved_path == staged_path
    assert "generations" in admitted.resolved_path.parts
    assert admitted.resolved_path != flat_path
    assert admitted.generation_id == manifest.generation_id
    assert admitted.producer_family == "linear_op"
    assert admitted.vllm_version_label == "v0.10.2"
    assert admitted.verification_status == "verified"
    assert admitted.device_sku == "h800"
    assert admitted.device_names == ("NVIDIA H800",)
    assert admitted.runtime_fingerprint
    assert admitted.sha256 == file_sha256(staged_path)

    df, read_meta = read_admitted_csv_with_metadata(
        flat_path,
        policy=AdmissionPolicy.strict(expected_vllm_version="v0.10.2"),
        producer_family="linear_op",
    )
    assert list(df["time_us"]) == [4.2]
    assert read_meta == admitted


def test_route1_succeeds_without_flat_mirror_and_ignores_tampered_flat_mirror(tmp_path: Path) -> None:
    root = tmp_path / "compute"
    canonical_text = "m,n,k,time_us\n64,64,64,1.5\n"
    csv_src = _write_csv(tmp_path / "src_linear.csv", canonical_text)
    _, staged = publish_test_generation(
        root,
        "linear_op",
        {"linear_op.csv": csv_src},
        vllm_version_label="v0.10.2",
        device_sku="h800",
        mirror_flat=False,
    )
    flat_path = root / "linear_op.csv"
    assert not flat_path.exists()

    present, meta = has_admitted_or_present_input(flat_path, producer_family="linear_op")
    assert present and meta is not None and meta.resolved_path == staged["linear_op.csv"]
    assert read_admitted_text(flat_path, producer_family="linear_op")[0] == canonical_text

    # Corrupting the non-authoritative flat mirror cannot poison consumer reads.
    flat_path.write_text("m,n,k,time_us\n1,1,1,99999.0\n", encoding="utf-8")
    df = read_admitted_csv(flat_path, producer_family="linear_op")
    assert list(df["time_us"]) == [1.5]

    # Same-byte-size tamper of the staged file triggers SHA-256 verification failure;
    # length-changing tamper triggers byte-size verification failure.
    same_len = canonical_text.replace("1.5", "9.9")
    assert len(same_len) == len(canonical_text)
    staged["linear_op.csv"].write_text(same_len, encoding="utf-8")
    with pytest.raises(AdmissionError, match="sha256|SHA-256"):
        read_admitted_bytes(flat_path, producer_family="linear_op")

    staged["linear_op.csv"].write_text("tampered", encoding="utf-8")
    with pytest.raises(AdmissionError, match="byte size"):
        read_admitted_bytes(flat_path, producer_family="linear_op")


def test_route1_multi_family_precedence_and_ambiguous_ownership_rejection(tmp_path: Path) -> None:
    root = tmp_path / "compute"
    lin_src = _write_csv(tmp_path / "lin.csv", "x\n1\n")
    moe_src = _write_csv(tmp_path / "moe.csv", "x\n2\n")
    publish_test_generation(root, "linear_op", {"linear_op.csv": lin_src}, vllm_version_label="v0.10.2")
    publish_test_generation(root, "moe", {"moe.csv": moe_src}, vllm_version_label="v0.10.2")

    picked = admit_path(root / "moe.csv", producer_family=("linear_op", "moe"))
    assert picked.producer_family == "moe"

    dup_src = _write_csv(tmp_path / "shared.csv", "x\n3\n")
    publish_test_generation(root, "linear_op", {"shared.csv": dup_src}, vllm_version_label="v0.10.2")
    publish_test_generation(root, "moe", {"shared.csv": dup_src}, vllm_version_label="v0.10.2")
    with pytest.raises(AdmissionError, match="Ambiguous Route 1 ownership"):
        admit_path(root / "shared.csv", producer_family=("linear_op", "moe"))


def test_route1_corrupt_pointer_fails_closed_without_falling_back_to_route2(tmp_path: Path) -> None:
    allowlist = load_historical_allowlist(ALLOWLIST_PATH)
    sample_relpath = next(iter(sorted(allowlist.files)))
    sample_version = sample_relpath.split("/", 1)[0]
    repo_copy, allowlist_copy, target = _copy_allowlisted_repo_subset(tmp_path, sample_relpath)

    # Plant a corrupt Route 1 pointer in target.parent: MUST fail closed, never Route 2 fallback.
    pointer = target.parent / "current.linear_op"
    pointer.write_text("nonexistent_gen\n", encoding="utf-8")

    policy = AdmissionPolicy.strict(
        expected_vllm_version=sample_version,
        repo_root=repo_copy,
        allowlist_path=allowlist_copy,
    )
    with pytest.raises(AdmissionError):
        admit_path(target, policy=policy)


def test_route1_step_b_direct_generation_and_rollback_detection(tmp_path: Path) -> None:
    root = tmp_path / "compute"
    src1 = _write_csv(tmp_path / "src1.csv", "v\n1\n")
    src2 = _write_csv(tmp_path / "src2.csv", "v\n2\n")
    publish_test_generation(
        root, "linear_op", {"linear_op.csv": src1}, generation_id="gen_old", vllm_version_label="v0.10.2"
    )
    staged_old = generation_dir(root, "linear_op", "gen_old") / "linear_op.csv"
    assert admit_path(staged_old).generation_id == "gen_old"

    publish_test_generation(
        root, "linear_op", {"linear_op.csv": src2}, generation_id="gen_new", vllm_version_label="v0.10.2"
    )
    with pytest.raises(AdmissionError, match="points to 'gen_new'|not 'gen_old'"):
        admit_path(staged_old)

    (root / "current.linear_op").unlink()
    with pytest.raises(AdmissionError, match="Uncommitted generation"):
        admit_path(staged_old)


def test_route1_rejects_quarantine_symlinks_and_version_or_status_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "compute"
    src = _write_csv(tmp_path / "src.csv", "a\n1\n")
    manifest, _ = publish_test_generation(
        root, "linear_op", {"linear_op.csv": src}, vllm_version_label="v0.10.2"
    )
    staged_path = generation_dir(root, "linear_op", manifest.generation_id) / "linear_op.csv"

    with pytest.raises(AdmissionError, match="vllm_version_label"):
        admit_path(
            root / "linear_op.csv",
            policy=AdmissionPolicy.strict(expected_vllm_version="v0.28.0"),
            producer_family="linear_op",
        )

    debug_file = tmp_path / "foo.unverified_debug.json"
    debug_file.write_text("{}", encoding="utf-8")
    with pytest.raises(AdmissionError, match="Quarantined"):
        admit_path(debug_file)

    link_path = tmp_path / "link_linear.csv"
    link_path.symlink_to(staged_path)
    with pytest.raises(AdmissionError, match="Symlink"):
        admit_path(link_path)

    # Partial verification_status and partial coverage_status fail strict admission even if forged on disk.
    partial_status_root = tmp_path / "partial_status_root"
    ps_manifest, _ = publish_test_generation(
        partial_status_root,
        "linear_op",
        {"linear_op.csv": src},
        vllm_version_label="v0.10.2",
        verification_status="verified",
        admitted=True,
        coverage_status="complete",
    )
    ps_file = generation_dir(partial_status_root, "linear_op", ps_manifest.generation_id) / "manifest.json"
    ps_payload = json.loads(ps_file.read_text(encoding="utf-8"))
    ps_payload["provenance"]["verification_status"] = "partial"
    ps_file.write_text(json.dumps(ps_payload, indent=2), encoding="utf-8")
    with pytest.raises(AdmissionError):
        admit_path(partial_status_root / "linear_op.csv", producer_family="linear_op")

    partial_cov_root = tmp_path / "partial_cov_root"
    pc_manifest, _ = publish_test_generation(
        partial_cov_root,
        "linear_op",
        {"linear_op.csv": src},
        vllm_version_label="v0.10.2",
        verification_status="verified",
        admitted=True,
        coverage_status="complete",
    )
    pc_file = generation_dir(partial_cov_root, "linear_op", pc_manifest.generation_id) / "manifest.json"
    pc_payload = json.loads(pc_file.read_text(encoding="utf-8"))
    pc_payload["coverage_status"] = "partial"
    pc_file.write_text(json.dumps(pc_payload, indent=2), encoding="utf-8")
    with pytest.raises(AdmissionError):
        admit_path(partial_cov_root / "linear_op.csv", producer_family="linear_op")


# ---------------------------------------------------------------------------
# Route 2: Closed historical_allowlist.json & pure-stdlib guarantee
# ---------------------------------------------------------------------------


def test_route2_dynamic_allowlist_coverage_and_fail_closed_tamper(tmp_path: Path) -> None:
    allowlist = load_historical_allowlist(ALLOWLIST_PATH)
    assert len(allowlist.files) > 0
    versions_present = {rel.split("/", 1)[0] for rel in allowlist.files}
    assert versions_present == {"v0.10.2", "v0.28.0", "step-5-preview"}

    for ver in sorted(versions_present):
        rel = next(r for r in sorted(allowlist.files) if r.startswith(f"{ver}/"))
        full_path = REPO_ROOT / "data" / "profiling" / "vllm" / rel
        admitted = admit_path(
            full_path,
            policy=AdmissionPolicy.strict(expected_vllm_version=ver, repo_root=REPO_ROOT),
        )
        assert admitted.route == "historical_allowlist"
        assert admitted.vllm_version_label == ver
        assert admitted.allowlist_relpath == rel
        assert admitted.allowlist_sha256 == file_sha256(ALLOWLIST_PATH)
        other_ver = "v0.28.0" if ver != "v0.28.0" else "v0.10.2"
        with pytest.raises(AdmissionError, match="vLLM version"):
            admit_path(
                full_path,
                policy=AdmissionPolicy.strict(expected_vllm_version=other_ver, repo_root=REPO_ROOT),
            )

    sample_rel = next(iter(sorted(allowlist.files)))
    repo_copy, allowlist_copy, copied_target = _copy_allowlisted_repo_subset(tmp_path, sample_rel)
    policy_copy = AdmissionPolicy.strict(repo_root=repo_copy, allowlist_path=allowlist_copy)
    assert admit_path(copied_target, policy=policy_copy).allowlist_relpath == sample_rel

    # Unlisted new file under data/profiling/vllm/ must be rejected.
    unlisted = repo_copy / "data" / "profiling" / "vllm" / "v0.10.2" / "compute" / "h800" / "m" / "new.csv"
    _write_csv(unlisted, "x\n1\n")
    with pytest.raises(AdmissionError, match="Historical allowlist verification failed"):
        admit_path(unlisted, policy=policy_copy)

    # Tampering an allowlisted file fails SHA-256 verification.
    copied_target.write_text("corrupted\n", encoding="utf-8")
    with pytest.raises(AdmissionError, match="Historical allowlist verification failed"):
        admit_path(copied_target, policy=policy_copy)


def test_provenance_admission_imports_without_runtime_packages_in_subprocess() -> None:
    blocked = ",".join([
        "numpy", "pandas", "scipy", "sklearn", "torch",
        "vllm", "packaging", "fasteners", "frontier.config", "frontier.utils",
    ])
    probe = (
        "import importlib, sys\n"
        "blocked = set(sys.argv[1].split(','))\n"
        "for name in list(sys.modules):\n"
        "    if any(name == b or name.startswith(b + '.') for b in blocked):\n"
        "        del sys.modules[name]\n"
        "for b in blocked:\n"
        "    sys.modules[b] = None\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if any(name == b or name.startswith(b + '.') for b in blocked):\n"
        "            raise ModuleNotFoundError(name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "import frontier.provenance.admission as adm\n"
        "assert adm.AdmissionPolicy.strict().allow_development_only is False\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe, blocked],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr


# ---------------------------------------------------------------------------
# TOCTOU snapshot pinning & verified readers
# ---------------------------------------------------------------------------


def test_run_admission_snapshot_pins_digest_against_midrun_tamper_and_pointer_swap(tmp_path: Path) -> None:
    root = tmp_path / "compute"
    canonical_csv = "m,time_us\n16,2.0\n"
    src1 = _write_csv(tmp_path / "src1.csv", canonical_csv)
    src2 = _write_csv(tmp_path / "src2.csv", "m,time_us\n32,9.0\n")
    publish_test_generation(
        root, "linear_op", {"linear_op.csv": src1}, generation_id="gen_a", vllm_version_label="v0.10.2"
    )
    staged_a = generation_dir(root, "linear_op", "gen_a") / "linear_op.csv"
    flat_path = root / "linear_op.csv"
    snapshot = build_run_admission_snapshot([(flat_path, "linear_op")], vllm_version_label="v0.10.2")
    assert len(snapshot.snapshot_digest) == 64

    # Mid-run pointer swap to a different valid generation still resolves pinned gen_a.
    publish_test_generation(
        root, "linear_op", {"linear_op.csv": src2}, generation_id="gen_b", vllm_version_label="v0.10.2"
    )
    df = read_admitted_csv(flat_path, snapshot=snapshot, producer_family="linear_op")
    assert list(df["time_us"]) == [2.0]

    with open_admitted_text(flat_path, snapshot=snapshot, producer_family="linear_op") as fh:
        assert "2.0" in fh.read()
    with open_admitted_binary(flat_path, snapshot=snapshot, producer_family="linear_op") as bfh:
        assert b"2.0" in bfh.read()

    # Modifying the pinned staged bytes mid-run raises AdmissionError on read.
    tampered_same_len = canonical_csv.replace("2.0", "9.0")
    assert len(tampered_same_len) == len(canonical_csv)
    staged_a.write_text(tampered_same_len, encoding="utf-8")
    with pytest.raises(AdmissionError, match="SHA-256"):
        read_admitted_csv(flat_path, snapshot=snapshot, producer_family="linear_op")


# ---------------------------------------------------------------------------
# Decision A: step5_attention strict rejection vs explicit dev-only opt-in
# ---------------------------------------------------------------------------


def test_decision_a_step5_attention_requires_explicit_dev_policy_and_enforces_contract(tmp_path: Path) -> None:
    root = tmp_path / "step5"
    src = _write_csv(
        tmp_path / "attention_kernel_timing_rows.csv",
        "op_name,batch_size,seq_len,latency_us,admitted_for_timing\nmla_prefill,1,128,5.0,True\n",
    )
    publish_test_generation(
        root,
        "step5_attention",
        {"attention_kernel_timing_rows.csv": src},
        vllm_version_label="step-5-preview",
        admitted=False,
        verification_status="development_only",
    )
    staged_flat = root / "attention_kernel_timing_rows.csv"

    # Strict default rejects development_only artifacts.
    with pytest.raises(AdmissionError):
        admit_path(staged_flat, producer_family="step5_attention")
    with pytest.raises(AdmissionError):
        load_step5_attention_rows(
            staged_flat, SimpleNamespace(), SimpleNamespace(), MeasurementType.CUDA_EVENT
        )
    with pytest.raises(AdmissionError):
        load_step5_attention_input_union(
            None,
            None,
            SimpleNamespace(),
            SimpleNamespace(),
            None,
            staged_flat,
            MeasurementType.CUDA_EVENT,
        )

    # Explicit development_only policy admits valid step5_attention.
    dev_policy = AdmissionPolicy(allow_development_only=True)
    admitted = admit_path(staged_flat, policy=dev_policy, producer_family="step5_attention")
    assert admitted.verification_status == "development_only"
    assert len(read_admitted_csv(staged_flat, policy=dev_policy, producer_family="step5_attention")) == 1

    # Loophole guards: disallowed verification_status / coverage_status / surrogate provider fail even with dev policy.
    bad_root_status = tmp_path / "step5_partial_status"
    publish_test_generation(
        bad_root_status,
        "step5_attention",
        {"attention_kernel_timing_rows.csv": src},
        vllm_version_label="step-5-preview",
        admitted=False,
        verification_status="partial",
        coverage_status="complete",
    )
    with pytest.raises(AdmissionError, match="verification_status"):
        admit_path(bad_root_status / "attention_kernel_timing_rows.csv", policy=dev_policy, producer_family="step5_attention")

    bad_root_cov = tmp_path / "step5_partial_cov"
    cov_manifest, _ = publish_test_generation(
        bad_root_cov,
        "step5_attention",
        {"attention_kernel_timing_rows.csv": src},
        vllm_version_label="step-5-preview",
        admitted=False,
        verification_status="development_only",
        coverage_status="complete",
    )
    cov_file = generation_dir(bad_root_cov, "step5_attention", cov_manifest.generation_id) / "manifest.json"
    cov_payload = json.loads(cov_file.read_text(encoding="utf-8"))
    cov_payload["coverage_status"] = "partial"
    cov_file.write_text(json.dumps(cov_payload, indent=2), encoding="utf-8")
    cov_ptr = bad_root_cov / "current.step5_attention"
    cov_ptr_payload = json.loads(cov_ptr.read_text(encoding="utf-8"))
    cov_ptr_payload["manifest_sha256"] = file_sha256(cov_file)
    cov_ptr.write_text(json.dumps(cov_ptr_payload, indent=2), encoding="utf-8")
    with pytest.raises(AdmissionError, match="coverage_status"):
        admit_path(bad_root_cov / "attention_kernel_timing_rows.csv", policy=dev_policy, producer_family="step5_attention")

    # Even if an external manifest claims an unadmitted surrogate provider, runtime admission must fail closed.
    bad_root_provider = tmp_path / "step5_surrogate"
    prov_manifest, _ = publish_test_generation(
        bad_root_provider,
        "step5_attention",
        {"attention_kernel_timing_rows.csv": src},
        vllm_version_label="step-5-preview",
        admitted=False,
        verification_status="development_only",
        coverage_status="complete",
    )
    manifest_file = generation_dir(bad_root_provider, "step5_attention", prov_manifest.generation_id) / "manifest.json"
    manifest_payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest_payload["provenance"]["executed_provider"] = "memory_estimation_surrogate"
    manifest_payload["provenance"]["runtime_fingerprint"] = ""
    rebuilt_env = ProvenanceEnvelopeV2.from_dict(manifest_payload["provenance"])
    manifest_payload["provenance"] = rebuilt_env.to_dict()
    prov_json_file = generation_dir(bad_root_provider, "step5_attention", prov_manifest.generation_id) / "provenance.json"
    prov_json_file.write_text(json.dumps(manifest_payload["provenance"], indent=2), encoding="utf-8")
    manifest_payload["provenance_sha256"] = canonical_sha256(manifest_payload["provenance"])
    manifest_file.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    prov_ptr = bad_root_provider / "current.step5_attention"
    prov_ptr_payload = json.loads(prov_ptr.read_text(encoding="utf-8"))
    prov_ptr_payload["manifest_sha256"] = file_sha256(manifest_file)
    prov_ptr.write_text(json.dumps(prov_ptr_payload, indent=2), encoding="utf-8")
    with pytest.raises(
        AdmissionError,
        match="executed_provider='memory_estimation_surrogate' is not allowed|failed runtime contract",
    ):
        admit_path(bad_root_provider / "attention_kernel_timing_rows.csv", policy=dev_policy, producer_family="step5_attention")

    # admitted=False is rejected for admitted_by_default=True families even with allow_development_only=True.
    lin_bad = tmp_path / "lin_unadmitted"
    publish_test_generation(
        lin_bad,
        "linear_op",
        {"linear_op.csv": src},
        vllm_version_label="v0.10.2",
        admitted=False,
        verification_status="development_only",
    )
    with pytest.raises(AdmissionError, match="admitted_by_default|Non-development"):
        admit_path(lin_bad / "linear_op.csv", policy=dev_policy, producer_family="linear_op")


# ---------------------------------------------------------------------------
# Decision B: external_qualified_receipt.v1 (proposer_profile & dsa_full_dummy)
# ---------------------------------------------------------------------------


def test_decision_b_proposer_profile_strict_admission_and_negative_cases(tmp_path: Path) -> None:
    assert "proposer_profile" not in PRODUCER_FAMILIES
    profile = tmp_path / "proposer_profile.json"
    profile.write_text(json.dumps(_proposer_profile_payload()), encoding="utf-8")

    # Missing sibling .admission.json fails closed.
    with pytest.raises(AdmissionError, match="Unadmitted|Missing external qualification receipt"):
        load_decode_draft_proposer_latency_profile(
            profile_file=str(profile),
            supported_methods={"deepseek_mtp"},
        )

    # Valid external_qualified_receipt.v1 succeeds under AdmissionPolicy.strict() & SpeculativeDecodingConfig.
    receipt = write_external_qualified_receipt(
        profile,
        artifact_kind="proposer_profile",
        vllm_version_label="v0.28.0",
        device_sku="h800",
    )
    lookup = load_decode_draft_proposer_latency_profile(
        profile_file=str(profile),
        supported_methods={"deepseek_mtp"},
    )
    assert len(lookup) == 1
    spec_cfg = SpeculativeDecodingConfig(
        enabled=True,
        method="deepseek_mtp",
        mtp_num_layers=1,
        mtp_n_predict=1,
        num_speculative_tokens=1,
        committed_tokens_per_iteration=1,
        decode_draft_proposer_latency_profile_file=str(profile),
    )
    assert len(spec_cfg._decode_draft_proposer_latency_profile) == 1

    # Negative receipt cases must all raise AdmissionError.
    orig_receipt = json.loads(receipt.read_text(encoding="utf-8"))

    # 1. Non-PASS verdict
    receipt.write_text(json.dumps({**orig_receipt, "verdict": "FAIL"}), encoding="utf-8")
    with pytest.raises(AdmissionError, match="verdict"):
        read_admitted_json(profile, expected_artifact_kind="proposer_profile")

    # 2. Wrong artifact_kind
    receipt.write_text(json.dumps({**orig_receipt, "artifact_kind": "dsa_full_dummy"}), encoding="utf-8")
    with pytest.raises(AdmissionError, match="artifact_kind"):
        read_admitted_json(profile, expected_artifact_kind="proposer_profile")

    # 3. Byte-size mismatch
    receipt.write_text(json.dumps({**orig_receipt, "byte_size": orig_receipt["byte_size"] + 1}), encoding="utf-8")
    with pytest.raises(AdmissionError, match="byte_size"):
        read_admitted_json(profile, expected_artifact_kind="proposer_profile")

    # 4. Empty evidence list
    receipt.write_text(json.dumps({**orig_receipt, "evidence": []}), encoding="utf-8")
    with pytest.raises(AdmissionError, match="evidence"):
        read_admitted_json(profile, expected_artifact_kind="proposer_profile")

    # 5. Evidence path traversal
    receipt.write_text(
        json.dumps({**orig_receipt, "evidence": [{"path": "../escape.txt", "sha256": "0" * 64}]}),
        encoding="utf-8",
    )
    with pytest.raises(AdmissionError, match="Unconfined|escape"):
        read_admitted_json(profile, expected_artifact_kind="proposer_profile")

    # 6. Missing device_sku
    receipt.write_text(json.dumps({**orig_receipt, "device_sku": ""}), encoding="utf-8")
    with pytest.raises(AdmissionError, match="device_sku"):
        read_admitted_json(profile, expected_artifact_kind="proposer_profile")

    # 7. Invalid vllm_version_label
    receipt.write_text(json.dumps({**orig_receipt, "vllm_version_label": "v9.99.9"}), encoding="utf-8")
    with pytest.raises(AdmissionError, match="vLLM version"):
        read_admitted_json(profile, expected_artifact_kind="proposer_profile")

    # 8. SHA-256 mismatch on artifact bytes
    receipt.write_text(json.dumps(orig_receipt), encoding="utf-8")
    profile.write_text(json.dumps({**_proposer_profile_payload(), "metadata": {"source": "tampered"}}), encoding="utf-8")
    with pytest.raises(AdmissionError, match="sha256 mismatch"):
        read_admitted_json(profile, expected_artifact_kind="proposer_profile")

    # 9. Symlink receipt
    receipt.unlink()
    real_receipt = tmp_path / "real_receipt.json"
    real_receipt.write_text(json.dumps(orig_receipt), encoding="utf-8")
    receipt.symlink_to(real_receipt)
    with pytest.raises(AdmissionError, match="Symlink"):
        read_admitted_json(profile, expected_artifact_kind="proposer_profile")


def test_decision_b_dsa_full_dummy_external_qualified_receipt(tmp_path: Path) -> None:
    native_cfg = tmp_path / "native_config.json"
    native_cfg.write_text('{"graph_mode": "FULL"}', encoding="utf-8")
    evidence = tmp_path / "qualification_log.txt"
    evidence.write_text("kernel_only verified\n", encoding="utf-8")
    sidecar = tmp_path / "dsa_full_dummy.json"
    payload = {
        "schema_version": "dsa_full_dummy.v1",
        "rows": [{"q_len": 16, "kv_len": 64, "time_us": 12.0}],
    }
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    receipt = sidecar.with_suffix(".admission.json")
    receipt_payload = {
        "schema_version": "dsa_full_dummy.v1",
        "verdict": "PASS",
        "vllm_version_label": "v0.28.0",
        "sidecar_sha256": file_sha256(sidecar),
        "native_config": {"path": native_cfg.name, "sha256": file_sha256(native_cfg)},
        "evidence": [{"path": evidence.name, "sha256": file_sha256(evidence)}],
    }
    receipt.write_text(json.dumps(receipt_payload, indent=2), encoding="utf-8")

    parsed, admitted = read_admitted_external_qualified_json(
        sidecar, expected_artifact_kind="dsa_full_dummy"
    )
    assert admitted.route == "external_qualified_receipt"
    assert parsed["schema_version"] == "dsa_full_dummy.v1"

    # Tampered native_config reference fails closed.
    native_cfg.write_text('{"graph_mode": "TAMPERED"}', encoding="utf-8")
    with pytest.raises(AdmissionError, match="digest|SHA-256|sha256"):
        read_admitted_external_qualified_json(sidecar, expected_artifact_kind="dsa_full_dummy")


# ---------------------------------------------------------------------------
# Entry points & preflight pinning
# ---------------------------------------------------------------------------


def test_preflight_pinning_blocks_unadmitted_inputs_in_simulation_config_main_and_training_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad_csv = _write_csv(tmp_path / "bad_linear_op.csv", "x\n1\n")
    metrics_dir = tmp_path / "metrics_out"
    log_dir = tmp_path / "cluster_logs"

    argv = [
        "frontier.main",
        "--vllm_version", "v0.10.2",
        "--simulation_mode", "offline",
        "--sys_arch", "co-location",
        "--cluster_config_num_replicas", "1",
        "--replica_config_model_name", "qwen2_dense_test",
        "--replica_config_attn_tensor_parallel_size", "1",
        "--replica_config_num_pipeline_stages", "1",
        "--cc_backend_config_type", "analytical",
        "--replica_scheduler_config_type", "vllm_v1",
        "--no-random_forrest_execution_time_predictor_config_enable_dummy_mode",
        "--random_forrest_execution_time_predictor_config_linear_op_input_file", str(bad_csv),
        "--random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling",
        "--metrics_config_output_dir", str(metrics_dir),
        "--enable_cluster_event_logging",
        "--cluster_event_log_dir", str(log_dir),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    cfg = SimulationConfig.create_from_cli_args()
    with pytest.raises(AdmissionError, match="Unadmitted"):
        cfg.pin_admission_snapshot()

    with pytest.raises(AdmissionError, match="Unadmitted"):
        Simulator(cfg)
    with pytest.raises(AdmissionError, match="Unadmitted"):
        frontier_main.main()
    assert not list((metrics_dir / "qwen2_dense_test").rglob("*.csv"))
    assert not log_dir.exists()

    # CLI training fails closed during preflight before trainer execution or output artifacts.
    train_out = tmp_path / "train_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "frontier.training.cli",
            "linear_op",
            "--vllm_version", "v0.10.2",
            "--measurement_type", "CUDA_EVENT",
            "--dataset_path", str(bad_csv),
            "--output_dir", str(train_out),
            "--model_name", "meta-llama/Llama-2-7b-hf",
            "--device", "a100",
            "--tensor_parallel_size", "1",
        ],
    )
    with pytest.raises(AdmissionError, match="Unadmitted"):
        training_cli.main()
    assert not train_out.exists()

    gdn_out = tmp_path / "gdn_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "frontier.training.cli",
            "gdn",
            "--vllm_version", "v0.10.2",
            "--dataset_path", str(bad_csv),
            "--output_dir", str(gdn_out),
            "--model_name", "gdn",
            "--model_architecture_profile", "gdn",
            "--quant_signature", "none",
            "--device", "mi355x",
            "--tensor_parallel_size", "1",
            "--measurement_type", "DEVICE_EVENT",
            "--runtime_stack_signature", "sig",
        ],
    )
    assert training_cli.main() == 1
    assert not gdn_out.exists()
