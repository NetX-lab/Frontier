"""Price every measured collective row through the htsim backend and report its error.

Each row of a measured network summary is priced the way the predictor prices
that collective with the `collective_sim` backend. Equal positive EP dispatch
shards carry the three per-rank tensor sizes; scalar calls carry the largest
rank input (`max_input_bytes`). The group and domain match the runtime call.
DP-group rows go through `predict_dp_rows`, as `moe_operator_times.py` calls
it. The measured value is `last_entry_median_us`, the column the measured
backend prices from. Rows the measured backend never reads (CPU
synchronization, DP rows measured on fewer rails than serving runs) and rows
the htsim backend refuses are listed with their reason; no row is dropped.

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
UNEQUAL_EP_ROW = "scalar approximation: unequal lanes priced as uniform at the largest input; the measured backend prices exact rows"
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

    def tensor_bytes(self, row, tokens, tensor_parallel, group_size, size):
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
        if group_size != len(tokens) * tensor_parallel:
            raise ValueError("EP group size does not match TP times the number of lanes")
        rows = sequence_parallel_moe_token_widths(tokens, tensor_parallel).local_tokens
        sizes = tuple(max(rows) * width * DTYPE_BYTES[dtype] for width, dtype in zip(columns, dtypes))
        if size != sum(sizes):
            raise ValueError(f"max_input_bytes={size} disagrees with dispatch tensors {sizes} at shard rows {rows}")
        return sizes if rows[0] > 0 and min(rows) == max(rows) else None


def map_row(line: int, row: dict, rails: dict, source: DispatchShapeSource) -> RowCall:
    tokens = tuple(int(value) for value in row["tokens_per_dp_rank"].split("/"))
    group_size, cuda_graph = int(row["group_size"]), row["cuda_graph"] == "True"
    size = int(row["max_input_bytes"])
    common = dict(
        line=line, scenario=row["scenario"], group_size=group_size, cuda_graph=cuda_graph,
        tokens_per_dp_rank=tokens, max_input_bytes=size,
        measured_us=float(row["last_entry_median_us"]),
    )
    if row["op"] == "cpu_all_reduce":
        return RowCall(curve=(row["op"], row["group"]), pod=None, method=None, note=CPU_ROW, **common)
    if row.get("concurrent_dp_rails") and int(row["concurrent_dp_rails"]) < rails[row["group"]]:
        return RowCall(curve=(row["op"], row["group"]), pod=None, method=None,
                       note=FEWER_RAILS_ROW, **common)
    curve = _ROW_CURVES.get((row["call"], None), _ROW_CURVES.get((row["op"], row["group"])))
    alias, domain = CALL_SITE[curve]
    if curve[1] == "dp":
        row_bytes, remainder = divmod(size, max(tokens) if alias == "allgather" else sum(tokens))
        tensor_parallel, ranks_left = divmod(len(row["participating_ranks"].split("/")), group_size)
        if remainder or ranks_left:
            raise ValueError(f"line {line}: inconsistent DP rows or ranks")
        return RowCall(
            curve=curve, pod=(tensor_parallel, group_size), method="predict_dp_rows",
            arguments=dict(operation=alias, rows=tokens, row_bytes=row_bytes,
                           cuda_graph=cuda_graph, comm_domain=domain),
            **common,
        )
    tensor_parallel = group_size if curve[1] == "tp" else group_size // len(tokens)
    arguments = dict(data_size_bytes=size, num_devices=group_size, comm_domain=domain)
    if alias == "allreduce":
        arguments["cuda_graph"] = cuda_graph
    note = ""
    if "single_active" in row["scenario"]:
        note = SINGLE_ACTIVE_ROW
    elif curve[1] == "ep" and min(tokens) != max(tokens):
        note = UNEQUAL_EP_ROW
    method = UNIFORM_METHODS[alias]
    if row["call"] == "moe_dispatch_all_gatherv" and curve[1] == "ep" and alias == "allgather":
        sizes = source.tensor_bytes(row, tokens, tensor_parallel, group_size, size)
        if sizes is not None:
            arguments = dict(tensor_bytes=sizes, num_devices=group_size, comm_domain=domain)
            method = "predict_allgather_group"
            note = SINGLE_ACTIVE_ROW if "single_active" in row["scenario"] else ""
        elif min(tokens) != max(tokens):
            note = "; ".join(filter(None, (note if note == SINGLE_ACTIVE_ROW else "", UNEQUAL_EP_ROW)))
    return RowCall(curve=curve, pod=(tensor_parallel, len(tokens)),
                   method=method, arguments=arguments, note=note, **common)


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


def price_table(path: str, device: str, early_stop: bool,
                runner_dir: str, lines: Optional[Tuple[int, ...]], settings: dict):
    path = Path(path)
    version, network_device = table_identity(path)
    raw = path.read_bytes()
    source = DispatchShapeSource(path, hashlib.sha256(raw).hexdigest())
    reader = csv.DictReader(io.StringIO(raw.decode(), newline=""))
    rows = [(reader.line_num, row) for row in reader]
    rails = serving_rails(row for _, row in rows)
    config = CollectiveSimCCBackendConfig(
        runner_stop_on_finished=early_stop, runner_out_dir=runner_dir, **settings)
    backends, results = {}, []
    for line, row in rows:
        if lines is not None and line not in lines:
            continue
        try:
            call = map_row(line, row, rails, source)
        except (ValueError, KeyError, AttributeError, TypeError) as error:
            raise ValueError(f"{path}: line {line}: {error}") from error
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
                predicted_us = 1000.0 * getattr(backend, call.method)(**call.arguments)
            except NotImplementedError as error:
                note = f"the backend refuses it: {error}"
            wall_s = time.perf_counter() - start
            if predicted_us is not None and call.method == "predict_allgather_group":
                diagnostics = backend.allgather_group_diagnostics(**call.arguments)
            if call.method == "predict_allreduce" and call.cuda_graph:
                strip_ms = backend.estimate_intra_server_allreduce_launch_overhead_ms(
                    num_devices=call.group_size, comm_domain=call.arguments["comm_domain"])
                if strip_ms:
                    raise ValueError(
                        f"line {line}: the graph all-reduce launch-overhead strip is {strip_ms} ms; "
                        "the runtime applies it per operator, which a table row does not name")
        results.append(dict(
            version=version, network_device=network_device, line=call.line,
            scenario=call.scenario, op=call.curve[0], group=call.curve[1],
            group_size=call.group_size, cuda_graph=call.cuda_graph,
            lanes="equal" if min(call.tokens_per_dp_rank) == max(call.tokens_per_dp_rank) else "unequal",
            tokens_per_dp_rank="/".join(map(str, call.tokens_per_dp_rank)),
            max_input_bytes=call.max_input_bytes, method=call.method or "",
            call=row["call"], tensor_bytes=json.dumps(call.arguments["tensor_bytes"]) if "tensor_bytes" in call.arguments else "",
            protocol_source=diagnostics.get("protocol_source", ""),
            overridden_hardware_fields=",".join(diagnostics.get("overridden_hardware_fields", ())),
            measured_us=call.measured_us,
            predicted_us="" if predicted_us is None else predicted_us,
            relative_error="" if predicted_us is None else predicted_us / call.measured_us - 1.0,
            wall_s=wall_s, priced=predicted_us is not None, note=note,
        ))
    return dict(path=str(path), sha256=source.table_sha256,
                rows=len(rows), results=results)


OPERATION_KEY = ("version", "network_device", "op", "group", "group_size", "cuda_graph", "lanes")


def summarize(results, error_target: float):
    groups = defaultdict(list)
    for result in results:
        if result["priced"]:
            groups[tuple(result[name] for name in OPERATION_KEY)].append(result["relative_error"])
    operations = []
    for key, signed in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        errors = [abs(error) for error in signed]
        within = sum(error <= error_target for error in errors)
        operations.append(dict(
            zip(OPERATION_KEY, key), rows=len(errors), median_relative_error=median(signed),
            median_abs_relative_error=median(errors), max_abs_relative_error=max(errors),
            rows_within_target=within, share_within_target=within / len(errors),
            median_within_target=median(errors) <= error_target,
            every_row_within_target=within == len(errors),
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
                 settings)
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
        early_stop=not args.no_early_stop, error_target=args.error_target,
        tree_head=tree_head, tree_clean=tree_clean,
        htsim_head=htsim_head, htsim_clean=htsim_clean,
        htsim_binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        wall_s=time.perf_counter() - start,
        tables=[dict(
            path=table["path"], sha256=table["sha256"], rows=table["rows"],
            read=len(table["results"]),
            priced=sum(result["priced"] for result in table["results"]),
            not_priced=dict(Counter(result["note"] for result in table["results"]
                                    if not result["priced"])),
        ) for table in tables],
        rows_within_target=sum(operation["rows_within_target"] for operation in operations),
        rows_priced=sum(operation["rows"] for operation in operations),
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
