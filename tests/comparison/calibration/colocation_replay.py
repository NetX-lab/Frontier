#!/usr/bin/env python3
"""Replay a canonical vLLM 0.28.0 trace across independent co-location servers."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import importlib.metadata
import json
import math
from multiprocessing import Pipe
from multiprocessing.connection import Connection
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit

HARNESS_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(HARNESS_DIR), str(HARNESS_DIR.parent / "dp_placement_pp")]
from vllm_replay import (  # noqa: E402
    adapter_record,
    local_model_config,
    replay, replay_session,
    request_records,
    runtime_version,
    server_command,
    server_env,
    stop_server,
    wait_until_ready,
)
from pd_replay import (  # noqa: E402
    canonical_trace_warmup, canonical_workload, drain_servers, formal_metrics, observe_idle, warmup_class_coverage,
)

SUPPORTED_ARCHITECTURES = ("LlamaForCausalLM", "Qwen3MoeForCausalLM")


def deployment_instances(config: dict, engine: dict, inherited_env: dict) -> list[dict]:
    """Resolve attached server records, or local ports with contiguous TP device slices."""
    if set(config) == {"endpoints", "launch_records"}:
        endpoints, launch_records = config["endpoints"], config["launch_records"]
        if len(endpoints) != len(launch_records):
            raise ValueError("Attached endpoints and launch records must have the same length")
        instances = []
        for index, (value, launch_record) in enumerate(zip(endpoints, launch_records)):
            parsed = urlsplit(value)
            if parsed.scheme != "http" or not parsed.hostname or parsed.port is None or parsed.path not in ("", "/"):
                raise ValueError(f"Native server endpoint must be an http://host:port origin: {value!r}")
            instances.append({"index": index, "endpoint": f"http://{parsed.hostname}:{parsed.port}",
                              "host": parsed.hostname, "port": parsed.port, "devices": None,
                              "launch_record_source": Path(launch_record), "lifecycle_owner": "external"})
    elif set(config) == {"ports", "device_ids"}:
        ports, device_ids = config["ports"], config["device_ids"]
        tensor_parallel = engine["tensor_parallel_size"]
        if (len(set(ports)) != len(ports) or len(device_ids) != len(ports) * tensor_parallel
                or len(set(device_ids)) != len(device_ids)):
            raise ValueError("Local deployment requires unique ports and exactly TP * N unique GPU IDs")
        visible = inherited_env.get("CUDA_VISIBLE_DEVICES")
        if visible and not set(device_ids) <= set(visible.split(",")):
            raise ValueError("Local deployment GPU IDs must be included in CUDA_VISIBLE_DEVICES")
        host = engine.get("host", "127.0.0.1")
        instances = [{"index": index, "endpoint": f"http://{host}:{port}", "host": host, "port": port,
                      "devices": device_ids[index * tensor_parallel:(index + 1) * tensor_parallel],
                      "lifecycle_owner": "local"}
                     for index, port in enumerate(ports)]
    else:
        raise ValueError("Deployment configuration must contain endpoints, or ports and device_ids")
    if not instances or len({instance["endpoint"] for instance in instances}) != len(instances):
        raise ValueError("Deployment requires one or more distinct native server endpoints")
    return instances



def server_launch_record(index: int, endpoint: str, host: str, node: str, devices: list[str],
                         command: list[str], env_set: dict, engine_config_sha256: str) -> dict:
    """Capture the native identity and exact launch inputs for one local server."""
    versions = {
        "vllm": importlib.metadata.version("vllm"),
        "torch": importlib.metadata.version("torch"),
        "triton": importlib.metadata.version("triton"),
        "flashinfer": importlib.metadata.version("flashinfer-python"),
    }
    return {
        "schema": "frontier.native_colocation_server_launch.v1",
        "index": index,
        "endpoint": endpoint,
        "host": host,
        "node": node,
        "devices": devices,
        "server_command": command,
        "server_env_set": env_set,
        "engine_config_sha256": engine_config_sha256,
        "versions": versions,
        "nvidia_smi": subprocess.check_output(["nvidia-smi", "-L"], text=True),
    }


def validate_server_launch(
    launch: dict,
    engine: dict,
    model_dir: Path,
    server_dir: Path,
    *,
    expected_index: int | None = None,
    expected_endpoint: str | None = None,
    expected_engine_config_sha256: str | None = None,
) -> None:
    """Validate one launch record against its deployment and pinned engine inputs."""
    endpoint = urlsplit(launch["endpoint"])
    if expected_index is not None and launch.get("index") != expected_index:
        raise ValueError(f"Native server launch index differs from deployment: {launch.get('index')!r}")
    if expected_endpoint is not None and launch.get("endpoint") != expected_endpoint:
        raise ValueError("Native server launch endpoint differs from deployment")
    if (expected_engine_config_sha256 is not None
            and launch.get("engine_config_sha256") != expected_engine_config_sha256):
        raise ValueError("Native server launch engine configuration hash differs from deployment")
    if (launch["schema"] != "frontier.native_colocation_server_launch.v1"
            or endpoint.scheme != "http" or not endpoint.hostname or endpoint.port is None
            or endpoint.path not in ("", "/") or endpoint.hostname != launch["host"]
            or not isinstance(launch.get("node"), str) or not launch["node"]):
        raise ValueError("Invalid native server launch endpoint or node identity")
    bind_host = engine.get("host", "127.0.0.1")
    if bind_host not in ("0.0.0.0", endpoint.hostname):
        raise ValueError("Native server bind host does not serve its recorded endpoint")
    command = server_command(engine, model_dir, endpoint.port)
    _, env_set = server_env("clean", engine, server_dir, {})
    expected_env = env_set | {"CUDA_VISIBLE_DEVICES": ",".join(launch["devices"])}
    if launch["server_command"][1:] != command[1:] or launch["server_env_set"] != expected_env:
        raise ValueError("Native server launch command/environment differs from the pinned engine")


def validate_engine(engine: dict, model_dir: Path) -> tuple[str, dict]:
    version = runtime_version(engine)
    if version != "0.28.0":
        raise ValueError("Co-location replay requires the native vLLM 0.28.0 adapter")
    if (engine["pipeline_parallel_size"] != 1 or engine["data_parallel_size"] != 1
            or engine.get("kv_transfer") is not None):
        raise ValueError("Each co-location server requires PP1, DP1 and no KV transfer configuration")
    model = local_model_config(model_dir, version)
    [architecture] = model["architectures"]
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError("Co-location replay supports only " + " and ".join(SUPPORTED_ARCHITECTURES))
    if engine["enable_expert_parallel"] != (architecture == "Qwen3MoeForCausalLM"):
        raise ValueError(f"{architecture} has an incompatible expert-parallel setting")
    return version, model


def drain_sample(boundary, services, expected_counts):
    """Check the final scrape rather than trusting the observation's verdict."""
    samples = boundary["observations"]
    if not boundary["verified"] or boundary.get("error") or not samples:
        raise ValueError("Missing verified drain observation")
    sample = samples[-1]
    stamps = [item["monotonic"] for item in samples]
    if (any(item["errors"] for item in samples) or any(not math.isfinite(t) for t in stamps)
            or any(b <= a for a, b in zip(stamps, stamps[1:])) or set(sample["roles"]) != set(services)
            or not math.isfinite(boundary["observed_until"])
            or sample["monotonic"] > boundary["observed_until"]):
        raise ValueError("Incomplete native drain scrape")
    counts = {}
    for service, observed in sample["roles"].items():
        lanes = observed["lanes"]
        counters = observed["completion_counters"]
        if (not observed["idle"] or lanes != {"0": {"num_requests_running": 0,
                "num_requests_waiting": 0, "kv_cache_usage_perc": 0}}
                or set(counters) != {"0"} or not counters["0"]
                or any(not math.isfinite(n) or n < 0 or int(n) != n for n in counters["0"].values())
                or sum(counters["0"].values()) != observed["completed_requests"]):
            raise ValueError(f"Invalid native idle gauges or counters: {service}")
        counts[service] = observed["completed_requests"]
    if expected_counts is not None and (counts != expected_counts or boundary["completed_after"] != counts):
        raise ValueError("Native completion delta differs from phase population")
    return counts


async def _endpoint_client(pipe: Connection) -> None:
    vocab_size, keepalive = pipe.recv()

    async def phase_origin():
        pipe.send_bytes(b"")  # Request bodies are ready; wait for the shared clocks.
        return pipe.recv()

    async with replay_session(client_keepalive_timeout_s=keepalive) as session:
        while (batch := pipe.recv()) is not None:
            clock, rows = await replay(
                batch, None, vocab_size, 0, records=batch, session=session,
                vllm_version="0.28.0", phase_clock=True, phase_origin=phase_origin)
            pipe.send((clock, rows))


@contextlib.contextmanager
def second_client(vocab_size, keepalive):
    # Run this exact checkout even when the launcher imported it by its frozen path.
    parent, child = Pipe()
    with parent, child, subprocess.Popen(
        [sys.executable, __file__, "--client-fd", str(child.fileno())], pass_fds=(child.fileno(),),
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    ) as worker:
        child.close()
        try:
            parent.send((vocab_size, keepalive))
            yield parent
            parent.send(None)
        except BaseException:
            worker.kill()
            raise
        if worker.wait() != 0:
            raise RuntimeError(f"Native replay client exited with code {worker.returncode}")


async def replay_phase(batch, vocab_size, lead, drain, session, peer):
    options = dict(vllm_version="0.28.0", phase_clock=bool(drain), session=session)
    if peer is None:
        clock, _ = await replay(batch, None, vocab_size, lead, records=batch, **options)
        return clock

    even = [row for row in batch if row["server_index"] % 2 == 0]
    odd = [row for row in batch if row["server_index"] % 2 == 1]
    peer.send(odd)

    async def phase_origin():
        await asyncio.to_thread(peer.recv_bytes)
        origin = time.monotonic() + lead, time.time() + lead
        peer.send(origin)
        return origin

    clock, _ = await replay(even, None, vocab_size, lead, records=even, phase_origin=phase_origin, **options)
    peer_clock, received = await asyncio.to_thread(peer.recv)
    if peer_clock != clock:
        raise RuntimeError("Replay clients used different phase origins")
    for row, observed in zip(odd, received, strict=True):
        row.update(observed)
    return clock


async def replay_repetitions(workload: tuple, request_ids: dict, endpoints: list[str], vocab_size: int,
                             origin_lead_s: float, idle_timeout_s: float, idle_poll_s: float,
                             *, client_keepalive_timeout_s: float | None = None, checkpoint=None,
                             soft_checks=False, client_processes=1) -> tuple[dict, list[dict]]:
    """Replay each prepared phase schedule, routing global ordinal k to server k mod N."""
    manifest, _, warmup_rows = workload
    if len(warmup_rows) < len(endpoints):
        raise ValueError(f"Canonical trace needs at least {len(endpoints)} warm-up requests for "
                         f"{len(endpoints)} servers; found {len(warmup_rows)} warm-up rows")
    drain = drain_servers(manifest)
    if client_processes == 2 and not drain:
        raise ValueError("Two replay clients require a D27 phase schedule")
    if drain is not None and drain != len(endpoints):
        raise ValueError("Deployment differs from prepared drain server count")
    warmup_config = canonical_trace_warmup(manifest["generator"])
    if warmup_config is not None and warmup_config[1] % len(endpoints):
        raise ValueError("Server count must divide the declared warm-up server stride")
    services = [f"server{index:02d}" for index in range(len(endpoints))]
    trace_rows = request_ids["rows"]
    repeats = manifest["repetitions"]["repeat_indices"]
    request_rule = manifest["repetitions"]["runtime_request_id_rule"]
    warmup_lengths = [[row["num_prefill_tokens"] for row in trace_rows
                       if row["role"] == "warmup" and row["frontier_request_id"] % len(endpoints) == index]
                      for index in range(len(endpoints))]
    result = {"repetitions": [], "idle_boundaries": [], "observation_errors": [],
              "client_workload_verified": False, "reference_admission": "UNVERIFIED",
              "servers": [{"index": index, "endpoint": endpoint, "warmup_count": len(lengths),
                           "warmup_prompt_length_range": {"min": min(lengths), "max": max(lengths)}}
                          for index, (endpoint, lengths) in enumerate(zip(endpoints, warmup_lengths))]}
    records: list[dict] = []

    def persist() -> None:
        if checkpoint is not None:
            try:
                checkpoint(result, records)
            except Exception as error:
                result["observation_errors"].append(f"checkpoint: {type(error).__name__}: {error}")
                print("NATIVE_COLOCATION_AUXILIARY_UNVERIFIED", result["observation_errors"][-1], flush=True)

    async def boundary(name: str, completed_after: dict | None = None, *, first: bool = False) -> dict:
        observed = {"observations": []}
        try:
            observed = await observe_idle(dict(zip(services, endpoints)), 1, idle_timeout_s, idle_poll_s,
                                          completed_after=completed_after)
            if not first:
                observed["completed_after"] = completed_after
                if completed_after is None:
                    observed.update(verified=False, error="Initial native completion baseline is unverified")
            if drain and observed["verified"]:
                observed["observed_until"] = time.monotonic()
                drain_sample(observed, services, completed_after)
        except Exception as error:
            observed.update(verified=False, error=f"{type(error).__name__}: {error}")
        observed["boundary"] = name
        if not observed["verified"]:
            result["observation_errors"].append(f"{name}: {observed.get('error', 'idle not verified')}")
            print("NATIVE_COLOCATION_AUXILIARY_UNVERIFIED", name, observed.get("error"), flush=True)
        result["idle_boundaries"].append(observed)
        persist()
        return observed

    idle = await boundary("before_repeat01_warmup", first=True)
    completed = ({service: idle["observations"][-1]["roles"][service]["completed_requests"]
                  for service in services} if idle["verified"] else None)
    for repeat in repeats:
        planned_rows = []
        for template in trace_rows:
            server_index = template["frontier_request_id"] % len(endpoints)
            planned_rows.append(template | {
                "template_request_id": template["request_id"],
                "request_id": request_rule.format(request_id=template["request_id"], repeat=repeat),
                "repeat": repeat,
                "segment": template["role"],
                "arrived_at": template["phase_arrived_at"],
                "trace_arrived_at": template["arrived_at"],
                "server_index": server_index,
                "server_endpoint": endpoints[server_index],
                "completion_url": endpoints[server_index] + "/v1/completions",
            })
        repeat_records = request_records(planned_rows)
        records.extend(repeat_records)
        by_phase = {phase: [record for record in repeat_records if record["segment"] == phase]
                    for phase in ("warmup", "formal")}
        phases = {}
        warmup_verified = True
        async with contextlib.AsyncExitStack() as clients:
            session = await clients.enter_async_context(
                replay_session(client_keepalive_timeout_s=client_keepalive_timeout_s))
            peer = (clients.enter_context(second_client(vocab_size, client_keepalive_timeout_s))
                    if client_processes == 2 else None)
            for segment, batch in (by_phase.items() if drain else [("repeat", repeat_records)]):
                clock = await replay_phase(batch, vocab_size, origin_lead_s if segment != "formal" else 0,
                                           drain, session, peer)
                phases[segment] = {key: clock[key] for key in ("origin_monotonic", "origin_wall")}
                if completed is not None:
                    completed = {service: completed[service] + sum(row["server_index"] == index for row in batch)
                                 for index, service in enumerate(services)}
                if segment == "warmup":
                    warm_idle = await boundary(f"after_repeat{repeat:02d}_warmup", completed)
                    warmup_verified = warm_idle["verified"]
                    if not soft_checks and (not warmup_verified or any(
                            row["status"] != "completed" for row in batch)):
                        result["status"] = "REFERENCE_UNSTABLE"
                        result["formal_dispatch_withheld_after_warmup_repeat"] = repeat
                        persist()
                        return result, records
        current = {
            "repeat": repeat,
            **phases.get("repeat", {}),
            "phases": {phase: {**phases.get(phase, {}),
                               "planned_requests": len(phase_records),
                               "failed_request_ids": [record["request_id"] for record in phase_records
                                                      if record["status"] != "completed"]}
                       for phase, phase_records in by_phase.items()},
        }
        try:
            current["metrics"] = formal_metrics(by_phase["formal"])
            if warmup_config is not None:
                current["warmup_class_coverage"] = warmup_class_coverage(
                    repeat_records, warmup_config[0], len(endpoints))
        except Exception as error:
            if not soft_checks:
                raise
            result["observation_errors"].append(f"repeat {repeat} metrics: {error!r}")
            print("NATIVE_COLOCATION_AUXILIARY_UNVERIFIED", result["observation_errors"][-1], flush=True)
        current["client_workload_verified"] = warmup_verified and not any(
            phase["failed_request_ids"] for phase in current["phases"].values())
        result["repetitions"].append(current)
        persist()
        idle = await boundary(f"after_repeat{repeat:02d}_formal", completed)
        current["client_workload_verified"] &= idle["verified"]
        persist()
    result["client_workload_verified"] = (all(row["client_workload_verified"] for row in result["repetitions"])
                                          and not result["observation_errors"])
    result["status"] = ("CLIENT_WORKLOAD_VERIFIED" if result["client_workload_verified"]
                        else "REFERENCE_UNSTABLE")
    persist()
    return result, records


def check_vllm_runtime(version: str) -> None:
    from frontier.profiling.common.vllm_compat import check_vllm_version

    check_vllm_version(adapter_record(version)["version_label"])


def _write_run_artifacts(run_dir: Path, summary: dict, repetitions: dict, records: list[dict]) -> None:
    (run_dir / "client_requests.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    (run_dir / "canonical_repetitions.json").write_text(
        json.dumps(repetitions, indent=1) + "\n", encoding="utf-8")
    summary["canonical_repetitions"] = repetitions
    (run_dir / "replay_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None, *, soft_checks: bool = False) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine-config", type=Path, required=True)
    parser.add_argument("--deployment-config", type=Path, required=True,
                        help="ordered endpoints, or local ports and ordered device_ids JSON")
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="run parent directory with a fresh run/ child")
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="absolute local model metadata and tokenizer directory")
    parser.add_argument("--startup-timeout-s", type=float, default=900.0)
    parser.add_argument("--origin-lead-s", type=float, default=1.0)
    parser.add_argument("--stop-timeout-s", type=float, default=60.0)
    parser.add_argument("--idle-timeout-s", type=float, default=180.0)
    parser.add_argument("--idle-poll-s", type=float, default=1.0)
    parser.add_argument("--client-processes", type=int, choices=(1, 2), default=1,
                        help="Client processes sharing each D27 phase origin (default: 1)")
    parser.add_argument("--client-keepalive-timeout-s", type=float,
                        help="Maximum idle time for pooled client connections, in seconds (aiohttp default if omitted)")
    args = parser.parse_args(argv)
    if args.client_keepalive_timeout_s is not None and not (
            math.isfinite(args.client_keepalive_timeout_s) and args.client_keepalive_timeout_s > 0):
        parser.error("--client-keepalive-timeout-s must be a positive finite number")

    engine = json.loads(args.engine_config.read_text(encoding="utf-8"))
    version, model = validate_engine(engine, args.model_dir)
    deployment = json.loads(args.deployment_config.read_text(encoding="utf-8"))
    instances = deployment_instances(deployment, engine, dict(os.environ))
    workload = canonical_workload(args.trace_dir)
    if workload is None or workload[0]["schema"] != "frontier.canonical_trace_workload.v1":
        raise ValueError("Co-location replay requires a frontier.canonical_trace_workload.v1 trace")
    request_ids = json.loads((args.trace_dir / "request_ids.json").read_text(encoding="utf-8"))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.output_dir / "run"
    run_dir.mkdir(exist_ok=False)
    summary = {
        "mode": "clean",
        "vllm_version": version,
        "engine_config": engine,
        "engine_config_sha256": hashlib.sha256(args.engine_config.read_bytes()).hexdigest(),
        "trace_dir": str(args.trace_dir.resolve()),
        "deployment_config": deployment,
        "model_config_sha256": hashlib.sha256((args.model_dir / "config.json").read_bytes()).hexdigest(),
        "architecture": model["architectures"][0],
        "replica_count": len(instances),
        "instances": {},
        "status": 4,
    }
    if args.client_processes == 2:
        summary["client_processes"] = args.client_processes
    if args.client_keepalive_timeout_s is not None:
        summary["client_keepalive_timeout_s"] = args.client_keepalive_timeout_s
    processes: dict[int, subprocess.Popen] = {}
    records: list[dict] = []
    engine_config_sha256 = hashlib.sha256(args.engine_config.read_bytes()).hexdigest()
    repetitions = {"repetitions": [], "idle_boundaries": [], "observation_errors": [],
                   "client_workload_verified": False, "reference_admission": "UNVERIFIED", "servers": []}
    try:
        check_vllm_runtime(version)
        with contextlib.ExitStack() as logs:
            for instance in instances:
                index = instance["index"]
                server_dir = run_dir / f"server_{index:02d}"
                server_dir.mkdir()
                server_record = {
                    "index": index,
                    "endpoint": instance["endpoint"],
                    "lifecycle_owner": instance["lifecycle_owner"],
                    "launch_record": str(server_dir.relative_to(args.output_dir) / "launch.json"),
                }
                if instance["lifecycle_owner"] == "local":
                    log = logs.enter_context((server_dir / "server.log").open("w", encoding="utf-8"))
                    env, env_set = server_env("clean", engine, server_dir, dict(os.environ))
                    env["CUDA_VISIBLE_DEVICES"] = ",".join(instance["devices"])
                    command = server_command(engine, args.model_dir, instance["port"])
                    launch_record = server_launch_record(
                        index, instance["endpoint"], instance["host"], socket.gethostname(),
                        instance["devices"], command,
                        env_set | {"CUDA_VISIBLE_DEVICES": env["CUDA_VISIBLE_DEVICES"]},
                        engine_config_sha256)
                    (server_dir / "launch.json").write_text(
                        json.dumps(launch_record, indent=1) + "\n", encoding="utf-8")
                    processes[index] = subprocess.Popen(command, env=env, stdout=log,
                                                        stderr=subprocess.STDOUT)
                else:
                    try:
                        shutil.copyfile(instance["launch_record_source"], server_dir / "launch.json")
                        content = (server_dir / "launch.json").read_text(encoding="utf-8")
                    except OSError as error:
                        raise ValueError(f"server {index}: {type(error).__name__}: {error}") from error
                    try:
                        launch_record = json.loads(content)
                        validate_server_launch(
                            launch_record, engine, args.model_dir, server_dir,
                            expected_index=index, expected_endpoint=instance["endpoint"],
                            expected_engine_config_sha256=engine_config_sha256,
                        )
                    except (Exception, SystemExit) as error:
                        detail = f"server {index}: {type(error).__name__}: {error}"
                        if not soft_checks:
                            raise ValueError(detail) from error
                        summary.setdefault("launch_observation_errors", []).append(detail)
                        print("NATIVE_COLOCATION_AUXILIARY_UNVERIFIED", detail, flush=True)
                summary["instances"][str(index)] = server_record
            started = time.monotonic()
            for instance in instances:
                summary["instances"][str(instance["index"])]["ready_after_launch_s"] = wait_until_ready(
                    processes.get(instance["index"]), instance["port"], args.startup_timeout_s,
                    host=instance["host"])
            summary["startup_s"] = time.monotonic() - started
            repetitions, records = asyncio.run(replay_repetitions(
                workload, request_ids, [instance["endpoint"] for instance in instances],
                int(model["vocab_size"]), args.origin_lead_s, args.idle_timeout_s, args.idle_poll_s,
                client_keepalive_timeout_s=args.client_keepalive_timeout_s, client_processes=args.client_processes,
                soft_checks=soft_checks, checkpoint=lambda state, rows: _write_run_artifacts(run_dir, summary, state, rows)))
            if summary.get("launch_observation_errors"):
                repetitions["observation_errors"].extend(summary["launch_observation_errors"])
                repetitions.update(client_workload_verified=False, status="REFERENCE_UNSTABLE")
            summary["num_requests"] = len(records)
            summary["failed_request_ids"] = [record["request_id"] for record in records
                                             if record["status"] != "completed"]
            summary["status"] = 0 if repetitions["client_workload_verified"] else 4
    except BaseException as error:
        summary["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        summary["process_stop"] = {
            str(index): stop_server(process, args.stop_timeout_s)
            for index, process in reversed(list(processes.items()))
        }
        _write_run_artifacts(run_dir, summary, repetitions, records)
    return summary["status"]


if __name__ == "__main__":
    if sys.argv[1:2] == ["--client-fd"]:
        with Connection(int(sys.argv[2])) as pipe:
            asyncio.run(_endpoint_client(pipe))
    else:
        raise SystemExit(main())
