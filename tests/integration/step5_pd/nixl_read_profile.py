"""Write the Step NIXL READ cost profile from the KV transfer metrics of a native P/D run.

vLLM's NIXL connector logs, once per logging interval, the number of per-rank READs that
finished in the interval, their mean NIXL transfer duration and their mean payload. The
profile time is the mean duration over every READ of the run, weighted by the READ count of
each interval, so it includes the contention the native workload had. Every logged payload
must equal the per-rank payload Frontier reserves for the transferred prompt prefix.

Usage: nixl_read_profile.py --case h200_32 --server-logs <dir>/nodes --output <json>
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Sequence

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from frontier.attention.memory import AttentionKVCacheSelection, get_attention_kv_transfer_payload
from frontier.attention.step5_memory import resolve_step5_kv_cache_capacity
from frontier.config import ReplicaConfig
from frontier.entities.kv_cache_transfer_info import ReplicaTopology
from frontier.profiling.common.offline_provenance import (
    RawInputSpec,
    quarantine_or_raise,
    sidecar_path_for,
    validate_offline_lineage,
    write_offline_provenance_sidecar,
)
from frontier.provenance import StagedGenerationPublisher
from frontier.profiling.common.version_args import add_vllm_version_argument
from frontier.profiling.common.worker_attestation import ensure_unverified_runtime_output_allowed
from tests.integration.step5_pd.frontier_workload import CASES, DEVICES, MODEL

ENGINE = json.loads((Path(__file__).with_name("canonical_run_h200.json")).read_text())["engine"]
METRICS_LINE = re.compile(r"\[metrics\.py:\d+\] KV Transfer metrics: (.*)$")


def find_server_logs(server_logs: Path, *, expected_nodes: int | None = None) -> list[Path]:
    logs = sorted(server_logs.glob("*/server.log"))
    if not logs:
        raise ValueError(f"No NIXL KV transfer metrics under {server_logs}")
    if expected_nodes is not None and len(logs) != expected_nodes:
        raise ValueError(
            f"Expected {expected_nodes} node server.log files under {server_logs}, found {len(logs)}"
        )
    return logs


def _load_json_evidence(path: Path, label: str) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} file does not exist: {path}")
    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{label} file must contain a JSON object: {path}")
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


def read_intervals(server_logs: Path) -> list[dict[str, float]]:
    intervals = []
    for log in find_server_logs(server_logs):
        for line in log.read_text(errors="replace").splitlines():
            match = METRICS_LINE.search(line)
            if match:
                fields = dict(field.split("=", 1) for field in match.group(1).split(", "))
                intervals.append({name: float(value) for name, value in fields.items()})
    if not intervals:
        raise ValueError(f"No NIXL KV transfer metrics under {server_logs}")
    return intervals


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_vllm_version_argument(parser)
    parser.add_argument("--case", choices=sorted(CASES), required=True)
    parser.add_argument("--server-logs", type=Path, required=True,
                        help="Directory with one <node>/server.log per native node")
    parser.add_argument("--prompt-tokens", type=int, required=True)
    parser.add_argument("--profile-identity", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--parent-evidence", "--parent_evidence",
        dest="parent_evidence",
        type=Path,
        nargs="+",
        default=None,
        help="Optional parent worker/runtime provenance JSON file(s) from the native run.",
    )
    parser.add_argument(
        "--expected-nodes", "--expected_nodes",
        dest="expected_nodes",
        type=int,
        default=None,
        help="Expected count of <node>/server.log files under --server-logs.",
    )
    parser.add_argument(
        "--deployment-record", "--deployment_record",
        dest="deployment_record",
        type=Path,
        default=None,
        help="Optional deployment engine.json record from the native run.",
    )
    parser.add_argument(
        "--expected-node-ids", "--expected_node_ids",
        dest="expected_node_ids",
        nargs="+",
        default=None,
        help="Optional explicit node IDs expected in --server-logs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.expected_nodes is not None and args.expected_nodes <= 0:
        parser.error("--expected-nodes must be positive")

    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    suppressed = (args.output, sidecar_path_for(args.output))
    ensure_unverified_runtime_output_allowed(suppressed, allow_unverified_runtime=allow_unverified)

    case_cfg = CASES[args.case]
    device, network_device = DEVICES[case_cfg["gpu_type"]]
    tp, dp, block = ENGINE["tensor_parallel_size"], case_cfg["data_parallel_size"], ENGINE["block_size"]
    replica = ReplicaConfig(model_name=MODEL, device=device, network_device=network_device,
                            attn_tensor_parallel_size=tp, attn_dp=dp, moe_tensor_parallel_size=1,
                            moe_expert_parallel_size=tp * dp, attention_backend="STEP5_DSA",
                            kv_cache_dtype="auto")
    capacity = resolve_step5_kv_cache_capacity(
        replica.model_config, block, AttentionKVCacheSelection.from_replica(replica, block_size=block))
    # P computes every full block before the last prompt token; D recomputes the rest.
    prefix = (args.prompt_tokens - 1) // block * block
    payload = get_attention_kv_transfer_payload(
        replica.model_config, capacity, prompt_tokens=prefix, tensor_parallel_size=tp,
        target_reserved_blocks=len(capacity.groups) * (prefix // block))

    try:
        log_paths = find_server_logs(args.server_logs, expected_nodes=args.expected_nodes)
        intervals = read_intervals(args.server_logs)
        if any(row["Num failed transfers"] for row in intervals):
            raise ValueError("The native run logged failed NIXL transfers")
        logged_mib = {row["Avg MB per transfer"] for row in intervals}
        # vLLM reports the payload in MiB, rounded to three decimals.
        if logged_mib != {round(payload.transfer_bytes_per_rank / 2**20, 3)}:
            raise ValueError(f"Logged payloads {sorted(logged_mib)} MiB differ from the reserved "
                             f"{payload.transfer_bytes_per_rank} B per rank")

        raw_specs = [
            RawInputSpec(role="server_log", path=log, node_id=log.parent.name, cell_id=log.parent.name)
            for log in log_paths
        ]
        if args.deployment_record is not None:
            raw_specs.append(
                RawInputSpec(
                    role="deployment_record",
                    path=args.deployment_record,
                    requires_parent_binding=False,
                )
            )
        deployment_evidence = (
            _load_json_evidence(args.deployment_record, "Deployment record")
            if args.deployment_record is not None
            else None
        )
        parent_records = [
            _load_json_evidence(path, "Parent evidence")
            for path in (args.parent_evidence or ())
        ]
        inline_records: list[dict] = []
        if args.deployment_record is not None:
            dep_payload = json.loads(args.deployment_record.read_text(encoding="utf-8"))
            if isinstance(dep_payload, dict):
                inline_records.append(dict(dep_payload, _source_path=str(args.deployment_record)))

        lineage = validate_offline_lineage(
            vllm_version_label=args.vllm_version,
            op_family="nixl_kv_read",
            producer_family="nixl_kv_read",
            executed_provider="nixl_read_profile_log_reduction",
            raw_inputs=raw_specs,
            device_sku=device,
            explicit_parent_evidence=args.parent_evidence,
            inline_engine_records=inline_records,
            expected_nodes=args.expected_node_ids or (),
            observed_nodes=[log.parent.name for log in log_paths],
            tp_size=tp,
            dp_size=dp,
            ep_size=tp * dp,
        )
    except (ValueError, FileNotFoundError) as exc:
        quarantine_or_raise(
            allow_unverified_runtime=allow_unverified,
            error=exc,
            target_path=args.output,
            default_stem=args.output.stem,
            vllm_version_label=args.vllm_version,
            producer_family="nixl_kv_read",
            op_family="nixl_kv_read",
            executed_provider="nixl_read_profile_log_reduction",
            suppressed_production_paths=suppressed,
        )
        return 0

    reads = sum(row["Num successful transfers"] for row in intervals)
    time_ms = sum(row["Num successful transfers"] * row["Avg xfer time (ms)"] for row in intervals) / reads
    # The native P and D instances share one layout.
    topology = asdict(ReplicaTopology.of_replica(replica))
    entry = dict(
        model_architecture_profile="step5", profile_identity=args.profile_identity,
        source_device=device, target_device=device,
        source_topology=topology, target_topology=topology, duration_scope="read_to_gpu_ready",
        cache_capacity=asdict(capacity),
        measurements=[dict(num_prefill_tokens=args.prompt_tokens, num_computed_tokens=prefix,
                           transfer_bytes_per_rank=payload.transfer_bytes_per_rank, time_ms=time_ms)],
    )
    document = dict(schema="nixl_read_cost.v2", entries=[entry])
    document["parent_provenance"] = {
        "vllm_version": args.vllm_version,
        "expected_nodes": args.expected_nodes,
        "observed_nodes": len(log_paths),
        "verification_status": lineage.verification_status,
        "server_logs": [
            {"node": log.parent.name, "sha256": hashlib.sha256(log.read_bytes()).hexdigest()}
            for log in log_paths
        ],
        "parent_evidence": parent_records,
        "deployment_record": deployment_evidence,
    }
    publisher = StagedGenerationPublisher(args.output.parent, "nixl_kv_read")
    staged_output = publisher.stage_text(
        args.output.name,
        json.dumps(document, indent=2) + "\n",
        logical_name=args.output.name,
        measurement_family="NIXL_KV_READ",
        flat_path=args.output,
    )
    flat_sidecar = sidecar_path_for(args.output)
    staged_sidecar = publisher.staged_path(flat_sidecar.name)
    provenance_env, written_sidecar = write_offline_provenance_sidecar(
        primary_artifact_path=staged_output,
        artifact_paths=(staged_output,),
        lineage=lineage,
        producer_family="nixl_kv_read",
        op_family="nixl_kv_read",
        executed_provider="nixl_read_profile_log_reduction",
        measurement_family="NIXL_KV_READ",
        model_name=MODEL,
        v1_sidecar={
            "case": args.case,
            "profile_identity": args.profile_identity,
            "expected_nodes": args.expected_nodes,
            "observed_nodes": len(log_paths),
        },
        sidecar_output_path=staged_sidecar,
    )
    publisher.register_mirror(written_sidecar.name, flat_sidecar)
    publisher.commit(
        provenance=provenance_env,
        expected_cases=(f"{args.case}:{args.profile_identity or 'nixl_kv_read'}",),
    )
    print(json.dumps(dict(intervals=len(intervals), reads=int(reads), time_ms=time_ms,
                          transfer_bytes_per_rank=payload.transfer_bytes_per_rank,
                          num_computed_tokens=prefix)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
