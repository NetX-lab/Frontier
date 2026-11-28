"""Stage one native Step-5-Preview P/D run for native_pd_worker.py and submit_native_pd.py.

The run definition (`r1_run.json` for ticket 08 run R1) gives the resources, engine, ports,
timeouts and waves. The stage directory, which must lie inside the local workspace that the
job mounts, receives:

- the shared harness in its repository layout under `tests/`, and the worker and the pinned
  probe helpers at its root, because the worker imports the helpers from its own directory;
- `engine.json`, the base engine both roles serve, completed from the adapter record;
- `trace/waves.json` and one pd_replay trace directory per wave, or for a canonical run the
  common workload and the replay plan in the trace directory of each server lifecycle;
- `preflight.json`, the node plan, server command and environment of every node position,
  built by the same functions the worker calls, with placeholder hosts; a run that lists
  `lifecycles` has one set of rows per lifecycle, tagged with its name;
- `config.json`, which the worker and the submitter read.

The staged code must be committed: the stage records the source commit and the SHA-256 of
every staged file, the installed vLLM sources and the model metadata the worker checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[3]
CALIBRATION = REPO / "tests/comparison/calibration"
sys.path[:0] = [str(CALIBRATION), str(REPO / "tests/comparison/dp_placement_pp")]
import native_pd_diagnostics as diagnostics  # noqa: E402
from native_pd_worker import (  # noqa: E402
    host_probe_environment, lifecycle_runs, node_plan, pd_state_environment)
from pd_replay import instance_devices, instance_env, kv_transfer_config  # noqa: E402
from serving_metrics import expected_pull_prompt_sources  # noqa: E402
from vllm_replay import adapter_record, local_model_config, runtime_version, server_command  # noqa: E402

HARNESS_FILES = (
    "frontier/config/vllm_versions.py",
    "frontier/profiling/common/vllm_compat.py",
    "tests/comparison/calibration/pd_replay.py",
    "tests/comparison/calibration/pd_proxy.py",
    "tests/comparison/calibration/pd_metrics.py",
    "tests/comparison/calibration/serving_metrics.py",
    "tests/comparison/dp_placement_pp/vllm_replay.py",
    "tests/comparison/stage_admission_pp/vllm_burst_driver.py",
    "tests/integration/step5_pd/run_waves.py",
)
WORKER = "tests/comparison/calibration/native_pd_worker.py"
HOST_PROBE = "tests/integration/step5_pd/host_probe_bootstrap"
CLOUD_ROOT = Path("/mnt/codesign-exp/ycfeng")
ROLES = ("prefill", "decode")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def engine_config(definition: dict) -> dict:
    """Complete the run's engine with the adapter's version, image and tokenizer setting."""
    version = definition["vllm_version"]
    adapter = adapter_record(version)
    engine = dict(definition["engine"], vllm_version=version,
                  native_reference=dict(adapter["native_reference"]),
                  skip_tokenizer_init=adapter["skip_tokenizer_init"])
    runtime_version(engine)
    return engine


def installed_source_hashes(listing: Path, installed_package: str) -> dict[str, str]:
    """Map package-relative names to the SHA-256 recorded inside the image."""
    prefix = str(Path(installed_package).parent) + "/"
    hashes = {}
    for line in listing.read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        if path.startswith(prefix):
            hashes[path[len(prefix):]] = digest
    if not hashes:
        raise ValueError(f"{listing} lists no file under {prefix}")
    return hashes


def wave_traces(definition: dict, namespace: str) -> dict[str, list[dict]]:
    traces = {}
    for wave in definition["waves"]:
        traces[wave["name"]] = [
            {"request_id": f"{namespace}-{wave['name']}-{index}", "segment": wave["name"],
             "role": "gating" if wave["name"] == definition["gating_wave"] else "recorded",
             "arrived_at": round(index * wave["spacing_s"], 6), "num_prefill_tokens": length,
             "num_decode_tokens": wave["num_decode_tokens"],
             **({key: wave[key] for key in ("prompt_id", "stream", "cancel_after_first_content",
                                           "cancel_after_decode_submit_s") if key in wave})}
            for index, length in enumerate(wave["prompt_lengths"])]
    return traces


def stage_canonical(definition: dict, stage: Path, config: dict) -> None:
    """Stage common bytes and Step phase policy, with no R2 observation bootstrap.

    Each server lifecycle replays the common workload with the run's plan and the lifecycle's
    own `replay` entries.
    """
    from tests.integration.step5_pd.canonical_replay import canonical_workload

    if "pd_state_observation" in definition or "role_num_gpu_blocks_override" in definition:
        raise ValueError("Canonical serving must not inherit R2 instrumentation or diagnostic block limits")
    settings = definition["canonical_replay"]
    workload = REPO / settings["workload"]
    canonical_workload(workload)
    plan = {key: settings[key] for key in (
        "kind", "idle_timeout_s", "idle_poll_s", "concurrent_requests", "decode_profile_windows", "length_sweep")
        if key in settings}
    plan["dp_size"] = definition["engine"]["data_parallel_size"]
    replays = [lifecycle["replay"] for lifecycle in definition.get("lifecycles", [{"replay": {}}])]
    for replay, (_, _, trace) in zip(replays, lifecycle_runs(config), strict=True):
        shutil.copytree(workload, stage / trace / "workload")
        (stage / trace / "replay_plan.json").write_text(json.dumps(plan | replay, indent=1))
    relative = "tests/integration/step5_pd/canonical_replay.py"
    shutil.copy2(REPO / relative, stage / relative)
    (stage / "qualification_dependency.json").write_text(json.dumps({
        "status": "UNVERIFIED", "kind": settings["kind"],
        "required_before_reference_admission": [
            "Parent-owned R2 content/lifetime verdict",
            f"{definition['resources']['gpu_type']} TP8/DP{plan['dp_size']}/EP{8 * plan['dp_size']}/PP1 native startup on both roles",
            "Effective MRv2 selection: Triton available, no explicit MRv1 override, no unsupported features",
            "Resolved 7168 context / 8192 token budget / 128 sequences and unchanged native FP8 exclusions",
            "6144 prompt token IDs accepted without expansion and 1024 real streamed output IDs per request",
            "MRv2 FULL runtime rows plus healthy continued serving at reached decode batches; capture alone is insufficient",
            "DP lane and TP-rank attribution: built-in graph tables are unlabeled and only output-rank stats are returned",
            "Observed lane participation, D recompute tail, idle/KV release and no transfer failures"],
        "native_graph_evidence": {
            "source_runner": "MRv2 v1/worker/gpu/model_runner.py",
            "builtin_metrics": "Source-wired on real MRv2 batches after DP synchronization; native observation pending",
            "emission_prerequisites": "cudagraph_metrics=true, log_stats enabled, INFO output and an active log interval",
            "limits": "FULL table rows require healthy completion; PIECEWISE/config/capture alone do not prove replay; unlabeled tables do not prove every lane or TP rank"},
        "auxiliary_policy": "Soft diagnostics only; never stop healthy native work on a validator verdict"
    }, indent=1))


def preflight(config: dict, model_dir: Path) -> list[dict]:
    """Run the worker's node plan and the server preparation for every node position."""
    replica, gpu = config["replica"], config["gpu"]
    peers = [{"host": f"node{index}", "ip": f"10.255.0.{index + 1}"} for index in range(replica)]
    devices = [str(index) for index in range(gpu)]
    rows = []
    for peer in peers:
        plan = node_plan(config, peers, peer["host"], devices)
        role, port = plan["role"], config["http_ports"][plan["role"]]
        selected = instance_devices({}, engine=plan["engine"], role=role)
        env, changed = instance_env(config["mode"], plan["engine"], Path("/nonexistent"), {},
                                    selected[role], observer=None, role=role)
        env, state_changed = pd_state_environment(config, role, Path("/worker-local-scratch"),
                                                  Path(config["script"]).parent, env)
        changed.update(state_changed)
        env, probe_changed = host_probe_environment(config, role, Path("/worker-local-scratch"),
                                                    Path(config["script"]).parent, env)
        changed.update(probe_changed)
        env, diagnostics_changed = diagnostics.environment(
            config, Path(config["script"]).parent, Path("/worker-local-diagnostics"), env)
        changed.update(diagnostics_changed)
        command = server_command(plan["engine"], model_dir, port) + [
            "--kv-transfer-config", json.dumps(kv_transfer_config(plan["engine"], role, port))]
        rows.append({"host": peer["host"], "position": plan["position"], "role": role,
                     "lane": plan["lane"], "headless": plan["engine"]["headless"],
                     "urls": plan["urls"], "server_command": command[1:], "server_env_set": changed})
    return rows


def staged_preflight(config: dict, model_dir: Path) -> list[dict]:
    """Preflight rows of every server lifecycle; a listed lifecycle tags its rows with its name."""
    return [row | ({} if name is None else {"lifecycle": name})
            for name, settings, _ in lifecycle_runs(config) for row in preflight(settings, model_dir)]


def build(definition: dict, *, stage: Path, workspace: Path, output_dir: Path, model_dir: Path,
          image_source_hashes: Path, probe_dir: Path, job_tag: str, source: dict) -> dict:
    if not stage.resolve().is_relative_to(workspace.resolve()):
        raise ValueError("The stage must lie inside the workspace the job mounts")
    if not output_dir.is_absolute() or not output_dir.is_relative_to(CLOUD_ROOT):
        raise ValueError(f"Cloud output must stay inside {CLOUD_ROOT}")
    version = definition["vllm_version"]
    adapter = adapter_record(version)
    local_model_config(model_dir, version)
    stage.mkdir(parents=True, exist_ok=False)
    for relative in HARNESS_FILES:
        (stage / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / relative, stage / relative)
    # Bind staged modules even when PYTHONPATH inherits a full Frontier checkout.
    # config remains a namespace package, avoiding its heavy repository __init__.
    (stage / "frontier/__init__.py").write_text('"""Staged native version checks."""\n')
    shutil.copy2(REPO / WORKER, stage / Path(WORKER).name)
    # The worker imports the diagnostics module; only a configured run loads its bootstrap.
    shutil.copy2(CALIBRATION / "native_pd_diagnostics.py", stage / "native_pd_diagnostics.py")
    if "diagnostics" in definition:
        shutil.copytree(REPO / "tests/integration/step5_pd/diagnostics_bootstrap",
                        stage / "diagnostics_bootstrap", ignore=shutil.ignore_patterns("__pycache__"))
    for name, expected in definition["probe_helpers"].items():
        if sha256(probe_dir / name) != expected:
            raise ValueError(f"Pinned probe helper changed: {probe_dir / name}")
        shutil.copy2(probe_dir / name, stage / name)
    engine = engine_config(definition)
    (stage / "engine.json").write_text(json.dumps(engine, indent=1, sort_keys=True))
    if "canonical_replay" not in definition:
        block_size = engine["block_size"]
        expected_sources = {}
        for wave, rows in wave_traces(definition, job_tag).items():
            (stage / "trace" / wave).mkdir(parents=True)
            (stage / "trace" / wave / "request_ids.json").write_text(json.dumps({"rows": rows}, indent=1))
            totals = {"local_compute": 0, "local_cache_hit": 0, "external_kv_transfer": 0}
            for row in rows:
                for name, value in expected_pull_prompt_sources(row["num_prefill_tokens"], block_size).items():
                    totals[name] += value
            expected_sources[wave] = totals
        lease = adapter["kv_connector_extra_config"]["kv_lease_duration"]
        (stage / "trace" / "waves.json").write_text(json.dumps({
            "waves": [wave["name"] for wave in definition["waves"]],
            "gating_wave": definition["gating_wave"],
            "release_wait_s": lease + definition["release_margin_s"],
            "scrape_timeout_s": definition["scrape_timeout_s"],
            "expected_decode_prompt_sources": expected_sources}, indent=1))
    resources, paths = definition["resources"], definition["image_paths"]
    config = {
        "description": definition["description"], "job_tag": job_tag, "source": source,
        "workspace": str(workspace), "script": str(stage / Path(WORKER).name),
        "harness_dir": str(stage / "tests/comparison/calibration"),
        "replay_script": str(stage / "tests/integration/step5_pd/run_waves.py"),
        "evidence_dir": str(stage / "evidence"), "output_dir": str(output_dir), "mode": "clean",
        "model_dir": str(model_dir),
        "model_hashes": {path.name: sha256(path) for path in model_dir.iterdir()},
        "installed_package": paths["installed_package"],
        "expected_source_hashes": installed_source_hashes(image_source_hashes, paths["installed_package"]),
        "cuda_compat_path": paths["cuda_compat_path"], "image": engine["native_reference"]["image"],
        "engine": engine, "data_parallel_size_local": definition["data_parallel_size_local"],
        **{name: definition[name] for name in (
            "http_ports", "dp_rpc_ports", "proxy_port", "peer_wait_seconds", "heartbeat_interval_s",
            "peer_heartbeat_timeout_s", "startup_timeout_s",
            "replay_timeout_s", "drain_seconds", "stop_timeout_s", "cache_environment",
            "weight_suffixes")},
        **resources,
    }
    if "role_profiler_config" in definition:
        config["role_profiler_config"] = definition["role_profiler_config"]
    if "pd_state_observation" in definition:
        from tests.integration.step5_pd.r2_stage import stage_observation
        stage_observation(config, definition, stage, model_dir)
    if "lifecycles" in definition:
        config["lifecycles"] = [{"name": lifecycle["name"], "settings": lifecycle["settings"]}
                                for lifecycle in definition["lifecycles"]]
    if "canonical_replay" in definition:
        stage_canonical(definition, stage, config)
        config["replay_script"] = str(stage / "tests/integration/step5_pd/canonical_replay.py")
        if "case_id" in definition:
            config["case_id"] = definition["case_id"]
            config["canonical_replay"] = dict(definition["canonical_replay"])
    if "diagnostics" in definition:
        config["diagnostics"] = diagnostics.settings(definition["diagnostics"])
    if any(settings.get("host_step_probe") for _, settings, _ in lifecycle_runs(config)):
        shutil.copytree(REPO / HOST_PROBE, stage / Path(HOST_PROBE).name,
                        ignore=shutil.ignore_patterns("__pycache__"))
    (stage / "preflight.json").write_text(json.dumps(staged_preflight(config, model_dir), indent=1))
    config["tool_hashes"] = {str(path.relative_to(stage)): sha256(path)
                             for path in sorted(stage.rglob("*")) if path.is_file()}
    (stage / "config.json").write_text(json.dumps(config, indent=1))
    return config


def committed_source() -> dict:
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True)
    if status.strip():
        raise ValueError("Commit the harness before staging; the stage records the source commit")
    return {"repository": str(REPO),
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--run-definition", type=Path, required=True)
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--image-source-hashes", type=Path, required=True)
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--job-tag", required=True)
    args = parser.parse_args()
    staged = build(json.loads(args.run_definition.read_text()), stage=args.stage_dir.resolve(),
                   workspace=args.workspace, output_dir=args.output_dir,
                   model_dir=args.model_dir.resolve(), image_source_hashes=args.image_source_hashes,
                   probe_dir=args.probe_dir, job_tag=args.job_tag, source=committed_source())
    print("STAGED", args.stage_dir, staged["source"]["commit"], flush=True)
