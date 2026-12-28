"""Price every measured collective row through the htsim backend and report its error.

Step gathers and scatters use per-rank tensors. EP calls use the same physical
sequence-parallel shards as the runtime. Every table row is accounted for;
only cross-server device rows enter the D120 gate. Raw errors remain visible
for the two predeclared physical calls evaluated against a repeated median.

Run from the repository root with the collective-sim submodule built:

    python tests/comparison/calibration/htsim_collective_error.py \
        --table data/profiling/vllm/v0.28.0/network/h200_dgx/summary.csv h200 \
        --error-target 0.10 --output-dir <new directory>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, fields
from functools import cached_property
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from typing import Optional, Tuple

from frontier.cc_backend.backends.collective_sim_cc_backend import CollectiveSimCCBackend
from frontier.cc_backend.backends.measured_cc_backend import _ROW_CURVES
from frontier.cc_backend.cc_backend_config import COLLECTIVE_SIM_HARDWARE_FIELDS, CollectiveSimCCBackendConfig
from frontier.config.node_sku_config import BaseNodeSKUConfig
from frontier.config.parallel_semantics import sequence_parallel_moe_token_widths
from frontier.entities.cluster import Cluster
from frontier.operators.sequence_parallel_moe import rank_tensor_bytes
from frontier.profiling.collectives.vllm_forward_collectives import DTYPE_BYTES
from frontier.types import ClusterType

# Collective-sim settings recorded with each run.
MODEL_FIELDS = ("allreduce_model", "allgather_model", "reducescatter_model", "alltoall_model",
                "nchannels", "alltoall_channels")

# Measured curve -> collective alias and communication domain that the runtime
# operator passes to the backend (`frontier/operators/families.py` for TP and
# DeepSeek-V4 EP collectives, `moe_operator_times.py` for DP-group rows).
CALL_SITE = {
    ("all_reduce", "tp"): ("allreduce", "ATTN_TP"),
    ("all_gather", "tp"): ("allgather", "ATTN_TP"),
    ("reduce_scatter", "tp"): ("reduce_scatter", "ATTN_TP"),
    ("sp_all_gather", "tp"): ("allgather", "ATTN_TP"),
    ("sp_reduce_scatter", "tp"): ("reduce_scatter", "ATTN_TP"),
    ("logits_all_gather", "tp"): ("allgather", "ATTN_TP"),
    ("all_gatherv", "ep"): ("allgather", "MOE_EP"),
    ("reduce_scatterv", "ep"): ("reduce_scatter", "MOE_EP"),
    ("all_gatherv", "dp"): ("allgather", "ATTN_DP"),
    ("reduce_scatterv", "dp"): ("reduce_scatter", "ATTN_DP"),
}
UNIFORM_METHODS = {
    "allreduce": "predict_allreduce",
    "allgather": "predict_allgather",
    "reduce_scatter": "predict_reduce_scatter",
}

CPU_ROW = "CPU synchronization, not device time"
FEWER_RAILS_ROW = "measured on fewer DP rails than serving runs; the measured backend skips it"
INTRA_SERVER_ROW = "collective inside one server; excluded from the cross-server gate"
SINGLE_ACTIVE_ROW = "single active prompt; the measured backend holds this row out"


@dataclass(frozen=True)
class RowCall:
    """One table row and the backend call the predictor makes for it."""

    line: int
    scenario: str
    curve: Tuple[str, str]
    group_size: int
    cuda_graph: bool
    tokens_per_dp_rank: Tuple[int, ...]
    max_input_bytes: int
    measured_us: float
    # Attention TP and DP of the serving pod; None for rows that are not priced.
    pod: Optional[Tuple[int, int]]
    method: Optional[str]
    placement: str
    gate_slice: str
    groups: tuple = ()
    arguments: dict = field(default_factory=dict)
    note: str = ""


def serving_rails(rows) -> dict:
    """Most concurrent DP rails per group, as the measured backend reads them."""
    rails = defaultdict(int)
    for row in rows:
        if row.get("concurrent_dp_rails"):
            rails[row["group"]] = max(rails[row["group"]], int(row["concurrent_dp_rails"]))
    return rails


@dataclass(frozen=True)
class DispatchShapeSource:
    path: Path
    table_sha256: str

    @cached_property
    def provenance(self):
        path = self.path.with_name("summary_provenance.json")
        if not path.is_file():
            raise ValueError("dispatch needs columns/dtypes or a digest-bound dispatch_call in summary_provenance.json")
        provenance = json.loads(path.read_bytes())
        if provenance["sha256"] != self.table_sha256:
            raise ValueError("summary_provenance.json sha256 does not match the table")
        return provenance["dispatch_call"]

    @cached_property
    def gpus_per_server(self):
        return BaseNodeSKUConfig.create_from_type_string(self.path.parent.name).num_devices_per_node

    def ep_tensor_row_bytes(self, row):
        shape = row
        if "columns" not in row and "dtypes" not in row:
            shape = self.provenance
            if shape["call"] != row["call"]:
                raise ValueError("dispatch_call does not match the CSV call")
        columns = tuple(map(int, shape["columns"].split("/")))
        dtypes = shape["dtypes"].split(";")
        if (len(columns) != 3 or len(dtypes) != 3 or min(columns) <= 0 or columns[1] != columns[2]
                or dtypes[1] != "float32" or dtypes[2] not in ("int32", "int64")):
            raise ValueError("expected three positive columns and ordered hidden, top-k weights and IDs dtypes")
        return tuple(c * DTYPE_BYTES[d] for c, d in zip(columns, dtypes))


def _dp_operand(row, rows, size, group_size, alias):
    columns = tuple(map(int, row["columns"].split("/")))
    dtypes = row["dtypes"].split(";")
    if len(rows) != group_size or len(columns) != len(dtypes) or min(columns) <= 0 or min(rows) < 0:
        raise ValueError("inconsistent DP rows or tensor layout")
    widths = tuple(c * DTYPE_BYTES[d] for c, d in zip(columns, dtypes))
    gather = alias == "allgather"
    if (size != sum(widths) * (max(rows) if gather else sum(rows)) or
            int(row["max_output_bytes"]) != sum(widths) * (sum(rows) if gather else max(rows))):
        raise ValueError("DP tensor layout disagrees with max_input_bytes or max_output_bytes")
    return widths


def _ep_operand(row, source, rows, tp, size, alias):
    if alias == "allgather":
        widths = source.ep_tensor_row_bytes(row)
        if max(rows) * sum(widths) != size:
            raise ValueError(f"max_input_bytes={size} disagrees with dispatch tensors at shard rows {rows}")
    else:
        width, remainder = divmod(size, tp * sum(rows))
        if remainder or (row.get("max_output_bytes") and int(row["max_output_bytes"]) != width * max(rows)):
            raise ValueError("reduce_scatterv input/output sizes disagree with SP shards")
        widths = (width,)
    return rank_tensor_bytes(rows, widths, tp)


def _parse_participating_ranks(row: dict, group: str) -> Tuple[int, ...]:
    raw = row.get("participating_ranks")
    if raw is None or raw == "":
        if group == "dp":
            raise ValueError("DP row requires non-empty participating_ranks")
        return ()
    if not raw.strip():
        raise ValueError("participating_ranks must not be blank whitespace")
    parts = raw.split("/")
    ranks = []
    for part in parts:
        if not part.strip() or part.strip() != part:
            raise ValueError(f"invalid participating_ranks token {part!r}")
        rank = int(part)
        if rank < 0:
            raise ValueError(f"participating_ranks must be non-negative, got {rank}")
        ranks.append(rank)
    if len(set(ranks)) != len(ranks):
        raise ValueError(f"participating_ranks contains duplicate ranks: {raw!r}")
    return tuple(ranks)


def _parse_row_groups(
    row: dict,
    group: str,
    group_size: int,
    gpus_per_server: int,
    participants: Tuple[int, ...],
) -> Tuple[Tuple[int, ...], ...]:
    raw_groups = row.get("group_ranks")
    if raw_groups is None or raw_groups == "":
        if group == "dp":
            raise ValueError("DP row requires explicit non-empty group_ranks")
        if group == "ep" and group_size <= gpus_per_server:
            raise ValueError(
                f"EP row with group_size={group_size} <= gpus_per_server={gpus_per_server} "
                "requires explicit non-empty group_ranks"
            )
        if group == "tp" and gpus_per_server % group_size != 0 and group_size <= gpus_per_server:
            raise ValueError(
                f"TP row without group_ranks requires group_size={group_size} to divide or "
                f"exceed gpus_per_server={gpus_per_server}"
            )
        groups = (tuple(range(group_size)),)
        if participants and not set(participants) <= set(groups[0]):
            raise ValueError(
                f"participating_ranks {participants} exceed inferred group_ranks {groups}"
            )
        return groups
    if not isinstance(raw_groups, str) or not raw_groups.strip():
        raise ValueError(f"group_ranks must be a non-empty JSON list, got {raw_groups!r}")
    try:
        parsed = json.loads(raw_groups)
    except ValueError as error:
        raise ValueError(f"unreadable group_ranks {raw_groups!r}") from error
    listed = (
        isinstance(parsed, list)
        and len(parsed) > 0
        and all(isinstance(entry, list) and len(entry) == group_size for entry in parsed)
    )
    ranks = [rank for entry in parsed for rank in entry] if listed else []
    rails = row.get("concurrent_dp_rails")
    if (
        not listed
        or any(type(rank) is not int or rank < 0 for rank in ranks)
        or len(set(ranks)) != len(ranks)
        or (participants and not set(participants) <= set(ranks))
        or (rails and int(rails) != len(parsed))
    ):
        raise ValueError(
            f"group_ranks {raw_groups!r} do not list disjoint groups of {group_size} "
            "non-negative integer rank ids holding all participating_ranks"
        )
    return tuple(tuple(entry) for entry in parsed)


def map_row(line: int, row: dict, rails: dict, source: DispatchShapeSource, cross_server_only=False) -> RowCall:
    tokens = tuple(int(value) for value in row["tokens_per_dp_rank"].split("/"))
    group_size = int(row["group_size"])
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if row["cuda_graph"] not in ("True", "False"):
        raise ValueError(f"cuda_graph must be 'True' or 'False', got {row['cuda_graph']!r}")
    cuda_graph = row["cuda_graph"] == "True"
    measured_us = float(row["last_entry_median_us"])
    if not math.isfinite(measured_us) or measured_us <= 0.0:
        raise ValueError(f"last_entry_median_us must be finite and positive, got {measured_us!r}")
    size = int(row["max_input_bytes"])
    curve = (row["op"], row["group"])
    common = dict(line=line, scenario=row["scenario"], curve=curve, group_size=group_size, cuda_graph=cuda_graph,
                  tokens_per_dp_rank=tokens, max_input_bytes=size, measured_us=measured_us)
    if row["op"] == "cpu_all_reduce":
        return RowCall(**common, placement="host", gate_slice="host", pod=None, method=None, note=CPU_ROW)
    group = row["group"]
    participants = _parse_participating_ranks(row, group)
    if group == "dp":
        tp, remainder = divmod(len(participants), group_size)
        if remainder or not tp:
            raise ValueError("DP group size disagrees with participating_ranks")
    elif group == "ep":
        tp, remainder = divmod(group_size, len(tokens))
        if remainder or not tp:
            raise ValueError("EP group size does not match TP times the number of lanes")
    else:
        tp = group_size
    groups = _parse_row_groups(row, group, group_size, source.gpus_per_server, participants)
    local = all(len({r // source.gpus_per_server for r in g}) == 1 for g in groups)
    placement = "intra_server" if local else "cross_server"
    common.update(placement=placement, groups=groups, pod=(tp, len(tokens)))
    if row.get("concurrent_dp_rails") and int(row["concurrent_dp_rails"]) < rails[group]:
        common["pod"] = None
        return RowCall(**common, method=None, gate_slice="fewer_rails", note=FEWER_RAILS_ROW)
    curve = _ROW_CURVES.get((row["call"], None), _ROW_CURVES[curve])
    alias, domain = CALL_SITE[curve]
    gate = "t26" if group == "ep" and not cuda_graph and min(tokens) == max(tokens) else "t27"
    common.update(curve=curve, gate_slice="intra_server" if local else gate)
    if local and cross_server_only:
        return RowCall(**common, method=None, note=INTRA_SERVER_ROW)
    note = SINGLE_ACTIVE_ROW if "single_active" in row["scenario"] else ""
    params = dict(num_devices=group_size, comm_domain=domain)
    if group == "dp":
        widths = _dp_operand(row, tokens, size, group_size, alias)
        shards = rank_tensor_bytes(tokens, widths)
    elif group == "ep" and (row["call"] == "moe_dispatch_all_gatherv" or alias == "reduce_scatter"):
        rows = sequence_parallel_moe_token_widths(tokens, tp).local_tokens
        shards = _ep_operand(row, source, rows, tp, size, alias)
        if not cuda_graph and min(rows) == max(rows) > 0:
            if alias == "allgather":
                return RowCall(**common, method="predict_allgather_group", arguments=dict(**params, tensor_bytes=shards[0]), note=note)
            return RowCall(**common, method="predict_reduce_scatter", arguments=dict(**params, data_size_bytes=size), note=note)
    else:
        if alias == "allreduce":
            params["cuda_graph"] = cuda_graph
        return RowCall(**common, method=UNIFORM_METHODS[alias], arguments=dict(**params, data_size_bytes=size), note=note)
    return RowCall(**common, method="predict_ranked_collective", arguments=dict(**params, operation=alias,
                   rank_tensor_bytes=shards, cuda_graph=cuda_graph), note=note)


def pod_config(config: CollectiveSimCCBackendConfig, pod, network_device: str):
    """Materialize the runtime layout of one serving pod through the Cluster code."""
    tensor_parallel, data_parallel = pod
    replica = SimpleNamespace(
        attn_tensor_parallel_size=tensor_parallel, attn_dp=data_parallel,
        moe_tensor_parallel_size=1, moe_expert_parallel_size=tensor_parallel * data_parallel,
        num_pipeline_stages=1,
        node_config=BaseNodeSKUConfig.create_from_type_string(network_device),
    )
    # The materializer reads only the cluster type and the replica count.
    cluster = Cluster.__new__(Cluster)
    cluster._config = SimpleNamespace(num_replicas=1)
    cluster._cluster_type = ClusterType.MONOLITHIC
    return cluster._materialize_collective_sim_cc_config(
        config, replica, tensor_parallel * data_parallel)


def table_identity(path: Path) -> Tuple[str, str]:
    """Return the vLLM version and network device of `.../<version>/network/<device>/summary.csv`."""
    if path.parts[-3] != "network":
        raise ValueError(f"{path}: expected <version>/network/<network device>/summary.csv")
    return path.parts[-4], path.parts[-2]


def parse_settings(assignments) -> dict:
    """Read `FIELD=VALUE` overrides of `CollectiveSimCCBackendConfig`.

    A value is typed by the field's default; a hardware field, whose default is unset, by its
    value without a scenario profile.
    """
    defaults = CollectiveSimCCBackendConfig()
    names = {item.name for item in fields(CollectiveSimCCBackendConfig)}
    settings = {}
    for assignment in assignments:
        name, separator, text = assignment.partition("=")
        if not separator or name not in names:
            raise ValueError(f"--set {assignment!r}: expected FIELD=VALUE with a field of CollectiveSimCCBackendConfig")
        default = getattr(defaults, name)
        if name in COLLECTIVE_SIM_HARDWARE_FIELDS:
            default = COLLECTIVE_SIM_HARDWARE_FIELDS[name][2]
        if isinstance(default, bool):
            if text not in ("true", "false"):
                raise ValueError(f"--set {assignment!r}: expected true or false")
            settings[name] = text == "true"
        elif isinstance(default, (int, float)):
            settings[name] = type(default)(text)
        else:
            settings[name] = text
    return settings


# D120 B: identify the two exceptions by physical ports and ordered output shards.
MEDIAN_CALLS = {
    ("v0.28.0", "h200_dgx", "reduce_scatterv", "ep", 16, True, (tuple(range(16)),), ((32768,),) * 16),
    ("step-5-preview", "h200_dgx", "reduce_scatterv", "dp", 4, True,
     tuple(tuple(range(rail, 32, 8)) for rail in range(8)), ((524288,),) * 4),
}


def scenario_call(version, device, call):
    """Htsim scenario identity without cuda_graph, preventing fit/held-out leakage."""
    shards = call.arguments.get("rank_tensor_bytes")
    if shards is None:
        size = call.max_input_bytes // call.group_size if call.curve[0] == "reduce_scatterv" else call.max_input_bytes
        shards = (call.arguments.get("tensor_bytes", (size,)),) * call.group_size
    return (version, device, *call.curve, call.group_size, call.groups, shards)


def physical_call(version, device, call):
    scenario = scenario_call(version, device, call)
    return (*scenario[:5], call.cuda_graph, *scenario[5:])


def gate_references(version, device, calls):
    """Declare splits by ascending payload before pricing, including rows outside --lines."""
    families, repeats = defaultdict(list), defaultdict(list)
    for row, call in calls:
        if call.gate_slice not in ("t26", "t27"):
            continue
        key = physical_call(version, device, call)
        scenario = scenario_call(version, device, call)
        family = (call.gate_slice, row["call"], call.group_size)
        families[family].append((call.max_input_bytes, scenario, key))
        if key in MEDIAN_CALLS:
            repeats[key].append(call.measured_us)
    scenario_splits, splits = {}, {}
    # Preserve T26's alternating-size split when SP collapses a T27 row to the same scenario.
    for family in sorted(families):
        samples = families[family]
        fit = set(sorted({size for size, _, _ in samples})[::2])
        for size, scenario, key in samples:
            split = scenario_splits.setdefault(scenario, "fit" if size in fit else "held-out")
            splits[key] = split
    return splits, {key: median(values) for key, values in repeats.items()}


def _check_cross_server_placement(call, backend):
    from collective_sim_core.layout import domain_groups

    domain, dims, ranks = backend._resolve_participants(call.arguments["comm_domain"], call.group_size)
    groups = (tuple(domain_groups(placement_order=backend._placement_order, domain_dims=(domain,), dim_sizes=dims))
              if domain == "DP" else (ranks,))
    if groups != call.groups or backend._in_one_server(ranks):
        raise ValueError(f"simulated groups {groups} do not match measured cross-server placement {call.groups}")


def price_table(path: str, device: str, early_stop: bool,
                runner_dir: str, lines: Optional[Tuple[int, ...]], settings: dict, cross_server_only=False):
    path = Path(path)
    version, network_device = table_identity(path)
    raw = path.read_bytes()
    source = DispatchShapeSource(path, hashlib.sha256(raw).hexdigest())
    reader = csv.DictReader(io.StringIO(raw.decode(), newline=""))
    rows = [(reader.line_num, row) for row in reader]
    rails = serving_rails(row for _, row in rows)
    config = CollectiveSimCCBackendConfig(runner_stop_on_finished=early_stop, runner_out_dir=runner_dir,
        **{"summary_csv_path": str(path), **settings})
    calls = []
    for line, row in rows:
        try:
            calls.append((row, map_row(line, row, rails, source, cross_server_only)))
        except (ValueError, KeyError, AttributeError, TypeError) as error:
            raise ValueError(f"{path}: line {line}: {error}") from error
    splits, medians = gate_references(version, network_device, calls)
    backends, results = {}, []
    for row, call in calls:
        if lines is not None and call.line not in lines:
            continue
        diagnostics = {}
        predicted_us, wall_s, note = None, 0.0, call.note
        if call.method is not None:
            if call.pod not in backends:
                backends[call.pod] = CollectiveSimCCBackend(
                    pod_config(config, call.pod, network_device), ClusterType.MONOLITHIC,
                    device, network_device, call.pod[0] * call.pod[1])
            backend = backends[call.pod]
            start = time.perf_counter()
            try:
                if call.placement == "cross_server":
                    _check_cross_server_placement(call, backend)
                predicted_us = 1000.0 * getattr(backend, call.method)(**call.arguments)
                if not math.isfinite(predicted_us) or predicted_us < 0.0:
                    raise ValueError(f"non-finite or negative predicted_us={predicted_us!r}")
            except (NotImplementedError, ValueError, RuntimeError) as error:
                predicted_us = None
                note = f"the backend refuses it: {error}"
            wall_s = time.perf_counter() - start
            if predicted_us is not None:
                if call.method == "predict_allgather_group":
                    diagnostics = backend.allgather_group_diagnostics(**call.arguments)
                elif call.method == "predict_ranked_collective":
                    diagnostics = backend.ranked_collective_diagnostics(**call.arguments)
            if call.method == "predict_allreduce" and call.cuda_graph:
                strip_ms = backend.estimate_intra_server_allreduce_launch_overhead_ms(
                    num_devices=call.group_size, comm_domain=call.arguments["comm_domain"])
                if strip_ms:
                    raise ValueError(
                        f"line {call.line}: the graph all-reduce launch-overhead strip is {strip_ms} ms; "
                        "the runtime applies it per operator, which a table row does not name")
        key = physical_call(version, network_device, call) if call.gate_slice in ("t26", "t27") else None
        reference = medians.get(key, call.measured_us)
        results.append(dict(
            version=version, network_device=network_device, line=call.line,
            placement=call.placement, gate_slice=call.gate_slice, split=splits.get(key, ""),
            scenario=call.scenario, op=call.curve[0], group=call.curve[1],
            group_size=call.group_size, cuda_graph=call.cuda_graph, group_ranks=json.dumps(call.groups),
            lanes="equal" if min(call.tokens_per_dp_rank) == max(call.tokens_per_dp_rank) else "unequal",
            tokens_per_dp_rank="/".join(map(str, call.tokens_per_dp_rank)),
            max_input_bytes=call.max_input_bytes, method=call.method or "", call=row["call"],
            **{field: json.dumps(call.arguments[field]) if field in call.arguments else ""
               for field in ("tensor_bytes", "rank_tensor_bytes")},
            ranked_mode=diagnostics.get("mode", ""), protocol_source=diagnostics.get("protocol_source", ""),
            overridden_hardware_fields=",".join(diagnostics.get("overridden_hardware_fields", ())),
            measured_us=call.measured_us, predicted_us="" if predicted_us is None else predicted_us,
            relative_error="" if predicted_us is None else (predicted_us - call.measured_us) / call.measured_us,
            gate_reference="repeated_median" if key in medians else "row", gate_measured_us=reference,
            gate_relative_error="" if predicted_us is None else (predicted_us - reference) / reference,
            wall_s=wall_s, priced=predicted_us is not None, note=note,
        ))
    return dict(path=str(path), sha256=source.table_sha256, rows=len(rows), results=results,
                backends=[dict(role=backend.cluster_type.name, pod=pod, cache=backend.get_prediction_cache_stats(),
                               runtime=backend.get_runtime_stats()) for pod, backend in backends.items()])


OPERATION_KEY = ("version", "network_device", "gate_slice", "split", "op", "group", "group_size", "cuda_graph", "lanes")


def _require_finite_number(value, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}")
    return float(value)


def summarize(results, error_target: float):
    groups = defaultdict(list)
    for result in results:
        if result["method"]:
            groups[tuple(result[name] for name in OPERATION_KEY)].append(result)
    operations = []
    for key, rows in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        signed = []
        raw_signed = []
        for row in rows:
            if not row["priced"]:
                continue
            if "measured_us" in row:
                measured_us = _require_finite_number(row["measured_us"], "measured_us")
                if measured_us <= 0.0:
                    raise ValueError(f"measured_us must be positive, got {measured_us!r}")
            if "predicted_us" in row:
                predicted_us = _require_finite_number(row["predicted_us"], "predicted_us")
                if predicted_us < 0.0:
                    raise ValueError(f"predicted_us must be non-negative, got {predicted_us!r}")
            signed.append(_require_finite_number(row["gate_relative_error"], "gate_relative_error"))
            raw_signed.append(_require_finite_number(row["relative_error"], "relative_error"))
        errors = [abs(error) for error in signed]
        raw_errors = [abs(error) for error in raw_signed]
        within = sum(error <= error_target for error in errors)
        raw_within = sum(error <= error_target for error in raw_errors)
        operations.append(dict(
            zip(OPERATION_KEY, key), rows=len(rows), priced=len(signed), unpriced=len(rows)-len(signed),
            median_relative_error=median(signed) if signed else "", median_abs_relative_error=median(errors) if errors else "",
            max_abs_relative_error=max(errors, default=""), rows_within_target=within, share_within_target=within / len(rows),
            raw_rows_within_target=raw_within, raw_share_within_target=raw_within / len(rows),
            median_within_target=len(errors) == len(rows) and median(errors) <= error_target,
            every_row_within_target=within == len(rows),
            every_raw_row_within_target=raw_within == len(rows),
        ))
    return operations


def git_head(path: Path) -> Tuple[str, bool]:
    head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                          check=True, capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "-C", str(path), "status", "--porcelain"],
                            check=True, capture_output=True, text=True).stdout
    return head, status == ""


def write_csv(path: Path, records):
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", nargs=2, action="append", required=True,
                        metavar=("SUMMARY_CSV", "DEVICE"))
    parser.add_argument("--no-early-stop", action="store_true",
                        help="simulate the full runner_end_us instead of stopping when the collective finishes")
    parser.add_argument("--cross-server-only", action="store_true", help="list intra-server rows without pricing them")
    parser.add_argument("--lines", type=int, nargs="+",
                        help="price only these CSV line numbers; needs exactly one --table")
    parser.add_argument("--error-target", type=float, required=True,
                        help="largest relative error counted as within target")
    parser.add_argument("--jobs", type=int, default=1, help="tables priced in parallel")
    parser.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                        help="override one CollectiveSimCCBackendConfig field; repeatable")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.lines and len(args.table) != 1:
        parser.error("--lines needs exactly one --table")
    settings = parse_settings(args.set)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    repo = Path.cwd()
    collective_sim = repo / "frontier/cc_backend/backends/collective-sim"
    binary = collective_sim / "sim/datacenter/htsim_ndp"
    if not binary.is_file():
        raise FileNotFoundError(f"{binary}: build the collective-sim submodule first")
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        tables = list(pool.map(
            price_table, *zip(*(
                (path, device, not args.no_early_stop,
                 str(output / "runner" / str(index)), tuple(args.lines) if args.lines else None,
                 settings, args.cross_server_only)
                for index, (path, device) in enumerate(args.table)
            )),
        ))
    results = [result for table in tables for result in table["results"]]
    write_csv(output / "rows.csv", results)
    operations = summarize(results, args.error_target)
    if operations:
        write_csv(output / "operations.csv", operations)
    tree_head, tree_clean = git_head(repo)
    htsim_head, htsim_clean = git_head(collective_sim)
    run = dict(
        settings={name: getattr(CollectiveSimCCBackendConfig(**settings), name)
                  for name in (*MODEL_FIELDS, *(name for name in settings if name not in MODEL_FIELDS))},
        cross_server_only=args.cross_server_only, early_stop=not args.no_early_stop, error_target=args.error_target,
        tree_head=tree_head, tree_clean=tree_clean,
        htsim_head=htsim_head, htsim_clean=htsim_clean,
        htsim_binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        wall_s=time.perf_counter() - start,
        tables=[dict(
            path=table["path"], sha256=table["sha256"], rows=table["rows"],
            read=len(table["results"]), backends=table["backends"],
            gate_slices=dict(Counter(r["gate_slice"] for r in table["results"])),
            priced=sum(result["priced"] for result in table["results"]),
            not_priced=dict(Counter(result["note"] for result in table["results"]
                                    if not result["priced"])),
        ) for table in tables],
        rows_within_target=sum(operation["rows_within_target"] for operation in operations),
        raw_rows_within_target=sum(operation["raw_rows_within_target"] for operation in operations),
        rows_priced=sum(operation["priced"] for operation in operations),
        cross_server_rows=sum(r["gate_slice"] in ("t26", "t27") for r in results),
        cross_server_unpriced=sum(r["gate_slice"] in ("t26", "t27") and not r["priced"] for r in results),
        predeclared_median_calls=[dict(version=v, network_device=d, op=op, group=group, group_size=n,
                                       cuda_graph=cg, group_ranks=groups, rank_tensor_bytes=shards)
                                  for v, d, op, group, n, cg, groups, shards in sorted(MEDIAN_CALLS)],
        repeated_median_rows=[dict(version=r["version"], network_device=r["network_device"], line=r["line"],
                                   measured_us=r["measured_us"], median_us=r["gate_measured_us"])
                              for r in results if r["gate_reference"] == "repeated_median"],
        cross_server_gate=[dict(gate_slice=gate, split=split, rows=sum(op["rows"] for op in ops),
                                within_target=sum(op["rows_within_target"] for op in ops),
                                raw_within_target=sum(op["raw_rows_within_target"] for op in ops),
                                unpriced=sum(op["unpriced"] for op in ops),
                                every_row_within_target=all(op["every_row_within_target"] for op in ops),
                                every_raw_row_within_target=all(op["every_raw_row_within_target"] for op in ops))
                           for gate in ("t26", "t27") for split in ("fit", "held-out")
                           if (ops := [op for op in operations if (op["gate_slice"], op["split"]) == (gate, split)])],
        operations=len(operations),
        operations_median_within_target=sum(operation["median_within_target"]
                                            for operation in operations),
    )
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps({name: run[name] for name in (
        "settings", "early_stop", "tree_clean", "rows_priced", "rows_within_target",
        "operations", "operations_median_within_target", "wall_s")}))


if __name__ == "__main__":
    main()
