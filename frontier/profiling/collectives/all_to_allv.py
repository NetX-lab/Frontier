"""Eager NCCL EP exchanges and the matrix manifest accompanying their timings."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

from frontier.moe_ep_workload import (
    build_all_to_allv_matrix, build_contiguous_expert_ownership,
    generate_moe_routing_ratios, materialize_layer_ep_workload,
)
from frontier.profiling.collectives.vllm_forward_collectives import (
    AllToAllvCall, DTYPE_BYTES, ForwardScenario, ServingParallelism,
)


def payload_sizes(table: Path, ranks: int) -> list[int]:
    """Distinct historical largest-rank input sizes, used only as nominal budgets."""
    with table.open(newline="") as stream:
        sizes = {int(row["max_input_bytes"]) for row in csv.DictReader(stream)
                 if row["group"] == "ep" and int(row["group_size"]) == ranks and row["cuda_graph"] == "False"}
    if not sizes:
        raise ValueError(f"No eager EP{ranks} payloads in {table}")
    return sorted(sizes)


def routing_matrix(model, ranks, budget, width, seed):
    experts, topk = model["n_routed_experts"], model["num_experts_per_tok"]
    ownership = build_contiguous_expert_ownership(experts, ranks)
    # Budget whole top-k tokens across the group before omitting self traffic.
    base, extra = divmod(ranks * budget // (topk * width), ranks)
    tokens = [base + (src < extra) for src in range(ranks)]
    sources = [materialize_layer_ep_workload(
        target_replica_id=0, global_layer_id=0, routing_token_count=count, router_topk=topk,
        total_expert_num=experts, moe_expert_parallel_size=ranks, expert_to_ep=ownership,
        routing_ratios=generate_moe_routing_ratios(total_expert_num=experts, distribution_type="random",
                                                   seed=seed + src, layer_id=0),
    ) for src, count in enumerate(tokens)]
    return build_all_to_allv_matrix(sources, width), tokens


def all_to_allv_plan(model, parallel: ServingParallelism, config):
    parallel.validate_sequence_parallel_moe()
    if model["architectures"][0] != "DeepseekV4ForCausalLM":
        raise ValueError("The routing cases require the DeepSeek-V4 model config")
    n, tp = parallel.world_size, parallel.tensor_parallel_size
    grid = config["grid"]["all_to_allv"]
    first_remote = config["gpus_per_node"]
    if not 0 < first_remote < n:
        raise ValueError("The heavy pair needs two servers")
    seed = grid["routing_seed"]
    width = model["hidden_size"] * DTYPE_BYTES[parallel.activation_dtype]
    plan = []
    for budget in payload_sizes(Path(grid["payload_table"]), n):
        entry = budget // (n - 1)
        uniform = tuple(tuple(0 if i == j else entry for j in range(n)) for i in range(n))
        heavy = tuple(tuple(n * (n - 1) * entry if (i, j) == (0, first_remote) else 0
                            for j in range(n)) for i in range(n))
        routed, tokens = routing_matrix(model, n, budget, width, seed)
        for family, matrix in (("uniform", uniform), ("heavy_pair", heavy), ("routing", routed)):
            lane_tokens = tuple(sum(tokens[i:i + tp]) for i in range(0, n, tp)) if family == "routing" else ()
            scenario = ForwardScenario(f"{family}_b{budget}", lane_tokens, (), False)
            call = AllToAllvCall("ep_all_to_allv", "all_to_allv", "ep", 0, (1,), ("uint8",),
                                 tuple(map(sum, matrix)), 1, "torch.distributed.all_to_all_single",
                                 matrix=matrix, family=family, nominal_bytes=budget,
                                 routing_seed=seed if family == "routing" else None,
                                 bytes_per_token=width if family == "routing" else None)
            plan.append((scenario, call))
    return plan


def prepare_exchange(torch, group, call, device, calls_per_repeat):
    if call.captured or calls_per_repeat != 1:
        raise ValueError("All-to-Allv requires one eager call per repeat")
    backend = torch.distributed.get_backend(group.device_group)
    if backend != "nccl" and "cuda:nccl" not in backend.split(","):
        raise ValueError(f"All-to-Allv requires the NCCL device group, got {backend}")
    rank = group.rank_in_group
    sends = list(call.matrix[rank])
    receives = [row[rank] for row in call.matrix]
    source = torch.empty((sum(sends),), dtype=torch.uint8, device=device)
    dest = torch.empty((sum(receives),), dtype=torch.uint8, device=device)
    return lambda: torch.distributed.all_to_all_single(dest, source, output_split_sizes=receives,
                                                       input_split_sizes=sends, group=group.device_group)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()


def case_manifest(config, plan, participants):
    cases = []
    for scenario, call in plan:
        case = dict(scenario=scenario.name, call=call.name, family=call.family,
                    nominal_bytes=call.nominal_bytes, participants=list(participants),
                    matrix=[list(row) for row in call.matrix], row_bytes=list(call.shard_rows),
                    column_bytes=list(map(sum, zip(*call.matrix))), group_bytes=sum(call.shard_rows),
                    native_call=dict(dtypes=list(call.dtypes), columns=list(call.columns), source=call.source,
                                     op=call.op, group=call.group, cuda_graph=call.captured, calls_per_repeat=1))
        if call.family == "routing":
            case.update(routing_seed=call.routing_seed, bytes_per_token=call.bytes_per_token)
        cases.append(case)
    return dict(run_id=config["run_id"], timing_regime=config["timing_regime"],
                prices=config["prices"], gpus_per_node=config["gpus_per_node"], cases=cases)


def index_cases(cases):
    index = {}
    for case in cases:
        key = case["scenario"], case["call"]
        if key in index:
            raise ValueError(f"Duplicate matrix mapping for {key}")
        index[key] = case
    return index


def validate_placement(hosts, ranks, gpus_per_node):
    if not isinstance(hosts, list) or len(hosts) != len(ranks):
        raise ValueError("EP placement requires one hostname per group rank")
    observed = [hosts[r] for r in ranks]
    for rank, host in zip(ranks, observed):
        if not isinstance(host, str) or not host or host != host.strip():
            raise ValueError(f"EP placement requires a nonempty hostname for rank {rank}, got {host!r}")
    servers = list(dict.fromkeys(observed))
    if observed != [host for host in servers for _ in range(gpus_per_node)]:
        raise ValueError(f"EP placement differs from contiguous {gpus_per_node}-GPU servers: {observed}")


def _valid_timing(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def validated_measurements(records, manifest, config):
    cases = index_cases(manifest["cases"])
    seen = set()
    for record in records:
        key = record["scenario"], record["call"]
        identity = (*key, record["pass"])
        if type(record["pass"]) is not int or key not in cases or identity in seen:
            raise ValueError(f"Unmapped or duplicate All-to-Allv measurement {identity}")
        seen.add(identity)
        case = cases[key]
        ranks = case["participants"]
        planned = dict(case["native_call"], run_id=manifest["run_id"], matrix_sha256=fingerprint(case["matrix"]),
                       participating_ranks=ranks, group_ranks=[ranks], group_size=len(ranks),
                       shard_rows=case["row_bytes"], max_input_bytes=max(case["row_bytes"]),
                       max_output_bytes=max(case["column_bytes"]))
        if fingerprint({k: record.get(k) for k in planned}) != fingerprint(planned):
            raise ValueError(f"Native call differs from the planned All-to-Allv signature for {identity}")
        for column in ("per_rank_call_us", "per_rank_launch_call_us", "per_rank_queue_held"):
            samples = record[column]
            if not isinstance(samples, list) or len(samples) != len(ranks):
                raise ValueError(f"Incomplete {column} for {identity}")
            for rank, values in zip(ranks, samples):
                where = f"{key}, sweep {record['pass']}, rank {rank}"
                if not isinstance(values, list) or len(values) != config["repeats"]:
                    raise ValueError(f"Incomplete {column} for {where}")
                if column == "per_rank_queue_held":
                    valid = all(type(v) is bool for v in values)
                else:
                    valid = all(_valid_timing(v) for v in values)
                if not valid:
                    raise ValueError(f"Invalid {column} for {where}")
        if manifest["timing_regime"] == manifest["prices"]["regime"] and "tuning_log_span" in record:
            raise ValueError(f"Tuning record in clean sweep {identity}")
        yield record
    expected = {(*key, sweep) for key in cases for sweep in range(config["passes"])}
    if seen != expected:
        raise ValueError(f"Missing or unexpected All-to-Allv measurements: {sorted(expected ^ seen)}")
