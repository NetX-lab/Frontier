"""Offline reached-shape, immutable-workload and isolated native-policy checks."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from frontier.profiling.common.model_config import ModelConfig
from frontier.profiling.attention.step5_attn import main
from frontier.profiling.attention.step5_attn.inputs import read_profile_inputs

SCRIPTS = Path(__file__).resolve().parents[1] / "comparison/step5_profiling"
sys.path.insert(0, str(SCRIPTS))
import stage_profile_package as job  # noqa: E402


def probe_cells():
    return read_profile_inputs(job.REPO_ROOT / job.PROBE_INPUTS, cudagraph_capture_sizes=(1, 2))


def test_reached_shapes_are_not_a_cartesian_grid_or_qps_batch_guess():
    cells = probe_cells()
    assert len(cells) == 18
    assert {cell.global_layer_id for cell in cells} == {0, 3}
    prefill = [cell for cell in cells if cell.phase == "prefill"]
    assert {(cell.query_lens, cell.context_lens) for cell in prefill} == {
        ((6144,), (0,)), ((16,), (6128,))}
    assert {cell.graph_mode for cell in prefill} == {"none"}
    decode = [cell for cell in cells if cell.phase == "decode"]
    assert {cell.batch_size for cell in decode} == {1, 2}
    assert {cell.context_lens[0] for cell in decode} == {6144, 6656, 7160, 7167}
    assert {cell.graph_mode for cell in decode} == {"full"}
    config = ModelConfig.from_model_name("stepfun-ai/Step-5-Preview")
    for cell in cells:
        workload = cell.workload(config, block_size=16, max_model_len=7168)
        assert max(workload.sequence_lengths) <= 7168
        if cell.global_layer_id == 3:
            assert all(context % config.sparse_config["region_block_size"] == 0
                       for context in cell.context_lens)
    assert max(max(cell.sequence_lens) for cell in cells) == 7168


@pytest.mark.parametrize("records", [[], [{"global_layer_id": 0, "query_lens": [1],
                                         "context_lens": [6144], "phase": "prefill"}]])
def test_explicit_inputs_reject_empty_or_false_prefill(tmp_path, records):
    path = tmp_path / "inputs.json"
    path.write_text(json.dumps(records))
    with pytest.raises(ValueError):
        read_profile_inputs(path, cudagraph_capture_sizes=(1, 2))


def test_explicit_inputs_reject_duplicate_cells(tmp_path):
    path = tmp_path / "inputs.json"
    record = json.loads((job.REPO_ROOT / job.PROBE_INPUTS).read_text())[0]
    path.write_text(json.dumps([record, record]))
    with pytest.raises(ValueError, match="distinct"):
        read_profile_inputs(path, cudagraph_capture_sizes=(1, 2))


def test_probe_manifest_uses_the_existing_producers_and_complete_native_policy(tmp_path, capsys):
    stage = tmp_path / "not_created"
    manifest = job.describe_probe(stage)
    assert not stage.exists()
    assert manifest["purpose"].startswith("SMALL_OPERATOR_PROBE_ONLY")
    assert manifest["gpu_tag"] == "H200" and manifest["charged_group"] == "step_main"
    assert (manifest["gpus"], manifest["cpus"], manifest["mem_gb"]) == (1, 8, 32)
    assert manifest["expected_attention_event_rows"] == 18
    assert manifest["expected_attention_gpu_active_rows"] == 4
    assert manifest["expected_linear_rows"] == 16
    assert manifest["linear_plan"]["num_tokens"] == [1, 2, 16, 6144]
    assert manifest["workload"]["sha256"]["manifest.json"] == job.WORKLOAD_MANIFEST_SHA256
    assert manifest["workload"]["sha256"]["SHA256SUMS"] == job.WORKLOAD_SUMS_SHA256
    assert manifest["workload"]["upstream_commit"] == "68f891b"
    assert not manifest["admitted"] and len(manifest["blocks"]) == 3
    policy = manifest["native_probe_policy"]
    assert policy["max_num_seqs"] == 2
    assert policy["max_num_batched_tokens"] >= policy["max_model_len"] == 7168
    assert policy["cudagraph_capture_sizes"] == [1, 2]
    assert not policy["enable_chunked_prefill"] and not policy["enable_prefix_caching"]
    worker = manifest["worker_command"]
    assert worker.count("-m frontier.profiling.attention.step5_attn.main") == 1
    assert worker.count("-m frontier.profiling.linear_op.main") == 2
    assert worker.count("--max_tokens 6144") == 2
    assert "--max-time-cv 0.05" in worker and "--profile-iterations 10" in worker
    assert "--device h200" in worker and "tee" in worker and "set -euo pipefail" in worker
    assert "--gpu-tag H200 --charged-group step_main" in manifest["submission_command"]
    assert shlex.split(manifest["submission_command"])[-1] == worker
    subprocess.run(["bash", "-n"], input=worker, text=True, check=True)
    main.main([*manifest["attention_arguments"], "--dry-run"])
    result = json.loads(capsys.readouterr().out)
    assert result["rows"] == 18 and result["gpu_active_rows"] == 4
    assert result["native_max_num_seqs"] == 2
    assert result["native_max_num_batched_tokens"] == 14336
    assert not result["enable_chunked_prefill"]


@pytest.mark.parametrize("gpus", [0, 2, 8])
def test_probe_rejects_distributed_allocations(tmp_path, gpus):
    with pytest.raises(ValueError, match="isolated"):
        job.describe_probe(tmp_path, gpus=gpus)


def test_workload_mismatch_rejected_before_staging(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "WORKLOAD_MANIFEST_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="immutable D18"):
        job.describe_probe(tmp_path)
    assert not (tmp_path / "manifest.json").exists()


@pytest.mark.parametrize("driver,compat", [("570.124.06", "1"), ("580.82.07", "0"), ("590.1", "0")])
def test_worker_checks_driver_before_python_without_loading_old_compat_on_new_hosts(tmp_path, driver, compat):
    binaries = tmp_path / "bin"
    binaries.mkdir()
    for name, content in {
        "nvidia-smi": f'#!/bin/bash\necho "{driver}"\n',
        "python3": '#!/bin/bash\nif [ "$1" = "-" ]; then exit 0; fi\n'
                   'echo "COMPAT=$VLLM_ENABLE_CUDA_COMPATIBILITY LD=${LD_LIBRARY_PATH-}"\n',
    }.items():
        path = binaries / name
        path.write_text(content)
        path.chmod(0o755)
    env = {**os.environ, "PATH": f"{binaries}:{os.environ['PATH']}",
           "TMPDIR": str(tmp_path), "LD_LIBRARY_PATH": "/fixture/native/lib"}
    result = subprocess.run(["bash", str(job.REPO_ROOT / "tests/comparison/step5_profiling/run_on_worker.sh"),
                             "-c", "CPU_STUB_ONLY"], env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.index("WORKER_HOST_DRIVER") < result.stdout.index("COMPAT=")
    assert f"COMPAT={compat}" in result.stdout
    assert ("/usr/local/cuda-13.0/compat" in result.stdout) == (compat == "1")


def test_stage_copies_exact_workload_and_hashes_every_payload(tmp_path):
    dependencies = tmp_path / "site"
    dependencies.mkdir()
    (dependencies / "dependency_fixture.py").write_text("# CPU-only package fixture\n")
    stage = tmp_path / "stage"
    manifest = job.stage_probe(stage, dependency_site=dependencies)
    for relative_path, digest in manifest["sha256"].items():
        assert hashlib.sha256((stage / relative_path).read_bytes()).hexdigest() == digest
    for path in (job.REPO_ROOT / job.WORKLOAD).iterdir():
        assert (stage / job.WORKLOAD / path.name).read_bytes() == path.read_bytes()
    assert (stage / job.PROBE_INPUTS).is_file()
    assert (stage / "tests/comparison/step5_profiling/verify_fixed_probe.py").is_file()
    assert (stage / "tests/comparison/step5_profiling/judge_attention_smoke.py").is_file()
    assert not (stage / "task_memory").exists()
    assert not any("stepmind_env.sh" in name for name in manifest["sha256"])
    with pytest.raises(FileExistsError):
        job.stage_probe(stage, dependency_site=dependencies)


def test_launcher_materializes_h200_resources_without_platform_imports(tmp_path, monkeypatch, preemptible=False):
    path = job.REPO_ROOT / "tests/comparison/step5_profiling/submit_profiling_job.py"
    spec = importlib.util.spec_from_file_location("step5_submit_cpu_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = {}
    resources_module = ModuleType("steptron.exp.base_exp")
    resources_module.ResourceConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    stepmind_module = ModuleType("steptron.utils.stepmind")

    def spawn(resources, **kwargs):
        calls.update(resources=vars(resources), **kwargs)
        return SimpleNamespace(rjob=SimpleNamespace(meta=SimpleNamespace(name="CPU_FIXTURE_NOT_A_JOB")),
                               poll=lambda: "CPU_FIXTURE_ONLY")

    stepmind_module.spawn_tasks = spawn
    monkeypatch.setitem(sys.modules, resources_module.__name__, resources_module)
    monkeypatch.setitem(sys.modules, stepmind_module.__name__, stepmind_module)
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    monkeypatch.setenv("BRAINPP_ACCESS_KEY", "CPU_FIXTURE_NOT_A_CREDENTIAL")
    monkeypatch.setenv("BRAINPP_SECRET_KEY", "CPU_FIXTURE_NOT_A_CREDENTIAL")
    manifest = job.describe_probe(tmp_path / "stage", preemptible=preemptible)
    monkeypatch.chdir(tmp_path)
    argv = shlex.split(manifest["submission_command"])
    monkeypatch.setattr(sys, "argv", argv[3:])
    assert module.main() == 0
    assert calls["charged_group"] == "step_main"
    assert calls["resources"]["positive_tags"] == ["H200"]
    assert calls["resources"]["gpu"] == 1 and calls["resources"]["cpu"] == 8
    assert calls["resources"]["mem_gb"] == 32
    assert calls["resources"]["preemptible"] is manifest["preemptible"] is preemptible
    assert calls["resources"]["image"] == manifest["image"]


def test_preemptible_launcher_materializes_h200_resources_without_platform_imports(tmp_path, monkeypatch):
    test_launcher_materializes_h200_resources_without_platform_imports(tmp_path, monkeypatch, preemptible=True)


def test_dry_run_verifier_retains_normal_cli_log_prefix(monkeypatch):
    path = job.REPO_ROOT / "tests/comparison/step5_profiling/verify_fixed_probe.py"
    spec = importlib.util.spec_from_file_location("step5_verify_cpu_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    text = 'WARNING native runtime remains unqualified\n{\n  "rows": 18\n}\n'
    monkeypatch.setattr(module.subprocess, "check_output", lambda *args, **kwargs: text)
    result, logs = module.dry_run(["CPU_FIXTURE_NOT_A_COMMAND"], stage=job.REPO_ROOT, env={})
    assert result == {"rows": 18}
    assert logs == ["WARNING native runtime remains unqualified"]


@pytest.mark.parametrize("method", ["cuda_event", "record_function"])
def test_actual_fixed_probe_linear_cli_accepts_6144_prefill(method, tmp_path):
    from stage_linear_op_profile import profile_arguments

    tokens = tuple(sorted({cell.num_tokens for cell in probe_cells()}))
    args = profile_arguments(tmp_path, method, tokens=tokens, device="h200")
    result = subprocess.run(
        [sys.executable, "-B", "-m", "frontier.profiling.linear_op.main", *args, "--dry_run"],
        cwd=job.REPO_ROOT, env={**os.environ, "VLLM_TARGET_DEVICE": "cpu"},
        text=True, capture_output=True, check=True,
    )
    lines = result.stdout.splitlines()
    planned = json.loads("\n".join(lines[lines.index("{"):]))
    assert sorted(planned["num_tokens"]) == [1, 2, 16, 6144]
    plans = planned["models"]["stepfun-ai/Step-5-Preview"]["plans"]
    assert [item["padded_n_expanded_embd"] for item in plans] == [1536, 13824]


@pytest.fixture
def staged_vllm_package(tmp_path, monkeypatch):
    """Stage an importable CPU-only vLLM package tree for the native code paths."""
    for name in tuple(sys.modules):
        if name == "vllm" or name.startswith("vllm."):
            monkeypatch.delitem(sys.modules, name)
    root = tmp_path / "installed/vllm"
    names = ("vllm", "vllm.models.step5.nvidia.model", "vllm.forward_context",
              "vllm.model_executor.layers.fused_moe.router.router_factory",
              "vllm.model_executor.layers.fused_moe.router.routing_simulator_router",
              "vllm.model_executor.layers.fused_moe.router.gate_linear",
              "vllm.models.step5.nvidia.layernorm", "vllm.model_executor.layers.fused_moe.oracle.fp8",
              "vllm.model_executor.layers.fused_moe.oracle.unquantized")
    modules = {}
    for name in names:
        relative = Path(*name.split(".")[1:])
        path = root / ("__init__.py" if name == "vllm" else relative.with_suffix(".py"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("class GateLinear:\n    def forward(self, x):\n        return x\n"
                        "def make_step5_rms_norm(*args, **kwargs):\n    return GateLinear()\n"
                        + ('__version__ = "0.0.0-cpu-fixture"\n' if name == "vllm" else ""))
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        monkeypatch.setitem(sys.modules, name, module)
        modules[name] = module
    monkeypatch.setenv("VLLM_MOE_ROUTING_SIMULATION_STRATEGY", "position_cyclic")
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    return root, modules


def test_native_facts_report_only_the_installed_vllm_version(monkeypatch):
    from frontier.profiling.common.runtime_identity import collect_native_facts
    fake_vllm = ModuleType("vllm")
    fake_vllm.__version__ = "0.11.1rc7.dev0+gcpufixture"
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    assert collect_native_facts() == {"shared": {"vllm": "0.11.1rc7.dev0+gcpufixture"}}


def test_legacy_identity_omits_native_facts_and_bound_fingerprint_uses_shared_only():
    from dataclasses import replace
    from frontier.profiling.common.runtime_identity import RuntimeIdentity, canonical_json
    identity = RuntimeIdentity({"vllm": "same-version"}, "source", "config", "hash", "CPU", "sm00", "schema", "quant", {"tp": 1}, "NONE")
    old = {"runtime_versions": {"vllm": "same-version"}, "source_revision": "source", "device_name": "CPU", "device_capability": "sm00", "graph_mode": "NONE"}
    assert identity.fingerprint == hashlib.sha256(canonical_json(old).encode()).hexdigest()[:16]
    assert "native_facts" not in identity.columns() and "native_facts" not in identity.to_json()
    first = replace(identity, native_facts={"shared": {"image": "derived"}, "imports": {"gate": 1}, "callables": {}})
    second = replace(first, native_facts={"shared": {"image": "derived"}, "imports": {"norm": 2}, "callables": {}})
    assert first.fingerprint == second.fingerprint != identity.fingerprint
    assert first.columns()["native_facts"] != second.columns()["native_facts"]


def test_step_measurement_columns_declare_the_installed_runtime_stack(monkeypatch):
    from frontier.profiling.common.runtime_identity import step5_measurement_columns
    fake_torch = ModuleType("torch")
    fake_torch.__version__, fake_torch.version = "cpu_torch", SimpleNamespace(cuda="cpu_cuda")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr("importlib.metadata.version", lambda name: f"{name}_cpu")
    assert step5_measurement_columns() == {"evidence_kind": "native_measurement",
        "runtime_stack_signature": ("vllm=vllm_cpu;torch=cpu_torch;cuda=cpu_cuda;"
                                    "triton=triton_cpu;flashinfer=flashinfer-python_cpu")}


def test_source_job_seals_file_artifacts_and_propagates_actual_image(tmp_path):
    from source_package import describe_job, stage_package
    repo, dependency = tmp_path / "repo", tmp_path / "dependencies"
    for name in ("frontier", "data/config", "tests/comparison/step5_profiling"):
        (repo / name).mkdir(parents=True)
    dependency.mkdir()
    for name in ("submit_profiling_job.py", "run_on_worker.sh"):
        (repo / "tests/comparison/step5_profiling" / name).write_text("# source fixture\n")
    artifact = tmp_path / "full_receipt.json"
    artifact.write_text('{"schema_version":"native_installed_sources.v1"}')
    stage = tmp_path / "stage"
    image = "explicit-cpu-test@sha256:" + "d" * 64
    manifest = describe_job(stage, "source-fixture", worker_command="true", image=image)
    args = shlex.split(manifest["submission_command"])
    assert args[args.index("--image") + 1] == manifest["image"] == image
    result = stage_package(stage, manifest, repo_root=repo, dependency_site=dependency,
                           additional_files=((artifact, "profile_artifacts/full_receipt.json"),))
    assert result["sha256"]["profile_artifacts/full_receipt.json"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert "--image " + image in (stage / "submit.sh").read_text()


def test_missing_native_adapter_cannot_describe_a_new_generation(tmp_path):
    plan = json.loads((job.REPO_ROOT / "tests/comparison/step5_profiling/p0_profile_plan.json").read_text())
    plan.update(generation="new-source", vllm_version="missing-derived-adapter", native_reference={})
    path = tmp_path / "profile_plan.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="Unsupported|Unknown|adapter|version"):
        job.describe_p0_profiles(tmp_path / "stage", "new-source", role="PREFILL", profile_plan=path)
    assert not (tmp_path / "stage").exists()
