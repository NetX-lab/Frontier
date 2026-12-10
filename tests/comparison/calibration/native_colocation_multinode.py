#!/usr/bin/env python3
"""Own one replica's native servers; replay each frozen workload on node zero."""
import argparse
import asyncio
from contextlib import ExitStack
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time

from tests.comparison.calibration import native_colocation_launcher as native
from tests.integration.v028_h800 import submit_t08


def node_identity(env, replicas):
    rank = int(env["NODE_RANK"])
    if (not 0 <= rank < replicas or int(env["NODE_COUNT"]) != replicas
            or int(env["PROC_PER_NODE"]) != 8):
        raise ValueError("Platform rank/count/GPUs differ from the prepared allocation")
    node = env["NODE_NAME"]
    host = IPv4Address(socket.gethostbyname(socket.gethostname()))
    if not node or host.is_loopback or host.is_unspecified:
        raise ValueError("A routable host IP and platform NODE_NAME are required")
    return rank, node, str(host)


def attached_deployment(nodes, per_node):
    endpoints, launches = [], []
    identities = [json.loads((node / "servers.json").read_text()) for node in nodes]
    for key in ("node", "host"):
        if len({row[key] for row in identities}) != len(nodes):
            raise ValueError(f"Multiple ranks advertised the same {key}")
    for rank, (directory, row) in enumerate(zip(nodes, identities)):
        if row["rank"] != rank or len(row["ports"]) != per_node:
            raise ValueError("Rank or local server count differs from the deployment")
        for offset, port in enumerate(row["ports"]):
            index = rank * per_node + offset
            endpoints.append(f"http://{row['host']}:{port}")
            launches.append(str(directory / f"server_{index:02d}.json"))
    return {"endpoints": endpoints, "launch_records": launches}


# Five sequential rounds across eight endpoints allow at most 20 s of HTTP waits.
RTT_ROUNDS = 5
RTT_REQUEST_TIMEOUT_S = 0.5


async def sample_http_rtt(targets):
    import aiohttp

    trace = aiohttp.TraceConfig()

    async def connected(session, context, params):
        context.trace_request_ctx["connections"].append("new")

    async def reused(session, context, params):
        context.trace_request_ctx["connections"].append("reused")

    trace.on_connection_create_end.append(connected)
    trace.on_connection_reuseconn.append(reused)
    async with aiohttp.ClientSession(trace_configs=[trace],
                                     timeout=aiohttp.ClientTimeout(total=RTT_REQUEST_TIMEOUT_S)) as client:
        for sequence in range(RTT_ROUNDS):
            for target in targets:
                sample = {"round": sequence, "connections": [], "start_ns": time.monotonic_ns()}
                try:
                    async with client.get(target["url"], allow_redirects=False, trace_request_ctx=sample) as response:
                        body = await response.read()
                        end = time.monotonic_ns()
                        if response.status != 200 or not json.loads(body).get("version"):
                            raise ValueError(f"Invalid /version response (HTTP {response.status})")
                        sample.update(end_ns=end, rtt_ns=end - sample["start_ns"])
                        target["sample_count"] += 1
                except Exception as error:
                    sample["error"] = repr(error)
                target["samples"].append(sample)


def record_http_rtt(run, identity, nodes, endpoints, per_node):
    rank, node, host = identity
    try:
        names = [json.loads((directory / "servers.json").read_text())["node"] for directory in nodes]
        targets = []
        for index, endpoint in enumerate(endpoints):
            server_rank = index // per_node
            targets.append(dict(rank=server_rank, node=names[server_rank], url=endpoint + "/version",
                                locality="same_node" if server_rank == rank else "cross_node",
                                sample_count=0, samples=[]))
        asyncio.run(sample_http_rtt(targets))
        incomplete = [target["url"] for target in targets if target["sample_count"] != RTT_ROUNDS]
        status = "UNVERIFIED" if incomplete else "COMPLETE"
        native.write_json(run / "http_rtt.json", dict(
            status=status, client=dict(rank=rank, node=node, host=host), targets=targets,
            expected_samples_per_endpoint=RTT_ROUNDS, request_timeout_s=RTT_REQUEST_TIMEOUT_S,
            boundary="Client monotonic_ns before GET /version to full HTTP response body; "
                     "includes API handling and connection setup only for new connections; excludes model inference and JSON decoding."))
        if incomplete:
            print("NATIVE_COLOCATION_AUXILIARY_UNVERIFIED http_rtt", incomplete, flush=True)
        return status
    except Exception as error:
        print("NATIVE_COLOCATION_AUXILIARY_UNVERIFIED http_rtt", repr(error), flush=True)
        return "UNVERIFIED"


def check_servers(servers):
    for index, process in servers.items():
        if process.poll() is not None:
            raise RuntimeError(f"Native server {index} exited unexpectedly: {process.returncode}")


def await_nodes(nodes, marker, expected, servers, deadline):
    while True:
        check_servers(servers)
        for node in nodes:
            if (node / "failed").exists():
                raise RuntimeError(f"Native worker failed: {node.name}")
        if all((node / marker).exists() for node in expected):
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for {marker}: {expected}")
        time.sleep(0.25)


def run_node(config, identity):
    contexts = json.loads((Path(config["run_root"]) / "prepared_runs.json").read_text())["runs"]
    if [row["run_tag"] for row in contexts] != [tag for tag, _ in native.run_tags(config)]:
        raise ValueError("Prepared run index differs from the submission")
    for context in contexts:
        run_case(config, identity, context)


def run_case(config, identity, context):
    replicas = config["resources"]["replica"]
    soft = config["resources"]["gpus"] >= 32
    rank, node, host = identity
    tag = context["run_tag"]
    case = Path(config["run_root"]) / tag
    run = case / "runs/groundtruth_clean" / tag
    if (Path(context["case_dir"]), Path(context["run_dir"]), Path(context["manifest_path"])) != (
            case, run, run / "run_manifest.json"):
        raise ValueError("Prepared run paths differ from the submission")
    nodes = [run / f"node_{r:02d}" for r in range(replicas)]
    local = nodes[rank]
    local.mkdir()
    servers = {}
    deadline = time.monotonic() + config["coordination_timeout_s"]
    try:
        manifest = native._verify_frozen_inputs(case, run / "run_manifest.json", config)
        engine_path = case / manifest["engine_config"]
        engine = json.loads(engine_path.read_text())
        replay = native._load_replay(Path(config["harness_worktree"]))
        tp = engine["tensor_parallel_size"]
        ids = native.device_ids(config)
        per_node = len(ids) // tp
        start = rank * per_node
        ports = (config["ports"][start:start + per_node] if "ports" in config else native.reserve_ports(per_node))
        instances = replay.deployment_instances({"ports": ports, "device_ids": ids}, engine, os.environ)
        with ExitStack() as stack:
            for instance in instances:
                index = start + instance["index"]
                port, devices = instance["port"], instance["devices"]
                command = replay.server_command(engine, case / "model", port)
                env, changes = replay.server_env("clean", engine, local, dict(os.environ))
                changes["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
                env.update(changes)
                log = stack.enter_context((local / f"server_{index:02d}.log").open("x"))
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
                servers[index] = process
                stack.callback(replay.stop_server, process, 60)
                try:
                    record = replay.server_launch_record(index, f"http://{host}:{port}", host, node, devices,
                                                         command, changes, manifest["inputs_sha256"][manifest["engine_config"]])
                except Exception as error:
                    if not soft:
                        raise
                    record = {"status": "UNVERIFIED", "error": repr(error)}
                    print("NATIVE_COLOCATION_AUXILIARY_UNVERIFIED", index, record, flush=True)
                native.write_json(local / f"server_{index:02d}.json", record)
            native.write_json(local / "servers.json", dict(rank=rank, host=host, node=node, ports=ports))
            (local / "started").touch(exist_ok=False)
            if rank == 0:
                await_nodes(nodes, "started", nodes, servers, deadline)
                deployment = run / "deployment.json"
                attached = attached_deployment(nodes, per_node)
                native.write_json(deployment, attached)
                args = ["--engine-config", str(engine_path), "--model-dir", str(case / "model"),
                        "--trace-dir", str(case / manifest["trace_dir"]), "--output-dir", str(run),
                        "--deployment-config", str(deployment)]
                if "client_processes" in config:
                    args.extend(["--client-processes", str(config["client_processes"])])
                if "client_keepalive_timeout_s" in manifest:
                    args.extend(["--client-keepalive-timeout-s", str(manifest["client_keepalive_timeout_s"])])
                try:
                    rc = replay.main(args, soft_checks=soft)
                except BaseException as error:
                    native.write_json(run / "replay_finished.json", {"returncode": 1, "error": repr(error)})
                    raise
                finished = {"returncode": rc}
                try:
                    if rc:
                        summary = json.loads((run / "run/replay_summary.json").read_text())
                        if not (soft and rc == 4 and not summary["failed_request_ids"]
                                and summary["canonical_repetitions"]["observation_errors"]):
                            raise RuntimeError(f"Native replay returned {rc}")
                    finished["http_rtt"] = record_http_rtt(run, identity, nodes, attached["endpoints"], per_node)
                finally:
                    native.write_json(run / "replay_finished.json", finished)
                (local / "replayed").touch(exist_ok=False)
            # Preserve the original coordination budget for the replay and shutdown.
            deadline += replicas * per_node * RTT_ROUNDS * RTT_REQUEST_TIMEOUT_S
            await_nodes(nodes, "replayed", nodes[:1], servers, deadline)
        (local / "stopped").touch(exist_ok=False)
        if rank == 0:
            await_nodes(nodes, "stopped", nodes, {}, deadline)
            shutil.copytree(case, Path(config["cloud_output_path"]) / tag)
    except BaseException:
        (local / "failed").touch()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args(argv)
    config = submit_t08.load_config(args.config, args.device)
    run_node(config, node_identity(os.environ, config["resources"]["replica"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
