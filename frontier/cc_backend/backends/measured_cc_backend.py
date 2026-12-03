"""Collective device-time curves from vLLM serving process groups.

Payloads are the largest rank's input bytes, not wire traffic. Callers own
payload geometry and kernel selection: unequal EP dispatch and combine rows
use exact AllGatherV and per-root Reduce measurements, never uniform curves.

Curves price from `last_entry_median_us`, the time of the last rank to enter
the collective, which excludes how long earlier ranks waited for it, so a
collective of a given payload costs the same on every rank. A row measured
with one call per repeat holds the slowest rank's time in that column. A TP
group lies inside one DP rank, so TP rows of uneven DP ranks are samples at
their own group payload. Unequal EP rows and rows of a single active prompt
stay out of the uniform curves: unequal EP dispatch and combine rows are
retained as exact ordered measurements, and the remaining held-out rows are
reported by
`describe_holdouts`. All-reduce curves are split by CUDA-graph mode; the other
non-DP curves pool graph with eager rows. DP-group gathers and scatters are
priced from each rank's row count, per row layout and graph mode, because the
measured FP8 and BF16 dispatch layouts and graph replays differ at equal
bytes. Equal rows run one native kernel; unequal rows run one rooted kernel per
rank in a group (AllGatherV, per-root Reduce), whose measured time does not
follow the payload bytes alone. Unequal curves are therefore kept per row
family, and `_unequal_rows_bytes` only orders the points inside one family.
"""

import csv
import json
import math
import os
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any, Optional, Tuple

import numpy as np

from frontier.cc_backend.base_cc_backend import BaseCCBackend
from frontier.cc_backend.cc_backend_config import MeasuredCCBackendConfig
from frontier.cc_backend.cc_backend_factory import CCBackendFactory
from frontier.config.node_sku_config import BaseNodeSKUConfig
from frontier.config.parallel_semantics import sequence_parallel_moe_token_widths
from frontier.config.precision_type import PrecisionType
from frontier.operators.spec import CollectiveImplementation
from frontier.logger import init_logger
from frontier.provenance.admission import has_admitted_or_present_input, open_admitted_text
from frontier.provenance.uniformity import validate_role_input_binding
from frontier.types import CCBackendType, ClusterType

logger = init_logger(__name__)
# (op, group, group_size, cuda_graph) for non-DP curves; DP curves append
# (row_bytes, cuda_graph, unequal_rows, row_family) to (op, group, group_size) instead.
CurveKey = Tuple[Any, ...]

# Only all-reduce prediction receives the caller's CUDA-graph mode; the other
# non-DP collectives pool graph and eager rows under cuda_graph=None.
_GRAPH_KEYED_OPS = {"all_reduce"}

# One measured sample. Rows that share a curve point are pooled; two rows with
# the same sample identity are one sample recorded twice. A summary without the
# job column comes from one measurement job.
_SAMPLE_IDENTITY = (
    "job", "pass", "scenario", "call", "op", "group", "group_size",
    "cuda_graph", "tokens_per_dp_rank", "max_input_bytes",
)
_REQUIRED_COLUMNS = {
    "scenario", "call", "op", "group", "group_size", "tokens_per_dp_rank",
    "cuda_graph", "max_input_bytes", "max_output_bytes", "last_entry_median_us",
}

# Alias, domain and native implementation select the measured curve, never an operator name.
_COLLECTIVE_CURVES = {
    ("allreduce", "ATTN_TP", CollectiveImplementation.GROUP_COORDINATOR_DIM0): ("all_reduce", "tp"),
    ("allgather", "ATTN_TP", CollectiveImplementation.GROUP_COORDINATOR_DIM0): ("all_gather", "tp"),
    ("reduce_scatter", "ATTN_TP", CollectiveImplementation.GROUP_COORDINATOR_DIM0): ("reduce_scatter", "tp"),
    **{(alias, domain, CollectiveImplementation.GROUP_COORDINATOR_DIM0): (op, "ep")
       for domain in ("EP", "MOE_EP")
       for alias, op in (("allgather", "all_gatherv"), ("reduce_scatter", "reduce_scatterv"))},
    **{(alias, "ATTN_DP", CollectiveImplementation.GROUP_COORDINATOR_DIM0): (op, "dp")
       for alias, op in (("allgather", "all_gatherv"), ("reduce_scatter", "reduce_scatterv"))},
    ("allgather", "ATTN_TP", CollectiveImplementation.VLLM_SEQUENCE_PARALLEL): ("sp_all_gather", "tp"),
    ("reduce_scatter", "ATTN_TP", CollectiveImplementation.VLLM_SEQUENCE_PARALLEL): ("sp_reduce_scatter", "tp"),
    ("allgather", "ATTN_TP", CollectiveImplementation.GROUP_COORDINATOR_LAST_DIM): ("logits_all_gather", "tp"),
}
_ROW_CURVES = {
    ("all_reduce", "tp"): ("all_reduce", "tp"),
    ("all_gather", "tp"): ("all_gather", "tp"),
    ("reduce_scatter", "tp"): ("reduce_scatter", "tp"),
    ("all_gatherv", "ep"): ("all_gatherv", "ep"),
    ("reduce_scatterv", "ep"): ("reduce_scatterv", "ep"),
    ("all_gatherv", "dp"): ("all_gatherv", "dp"),
    ("reduce_scatterv", "dp"): ("reduce_scatterv", "dp"),
    ("sp_all_gather", "tp"): ("sp_all_gather", "tp"),
    ("sp_reduce_scatter", "tp"): ("sp_reduce_scatter", "tp"),
    # Only this call needs an override: op cannot distinguish the dim -1
    # all-gather plus layout copy from GroupCoordinator's dim 0 all-gather.
    ("logits_all_gather", None): ("logits_all_gather", "tp"),
}


@dataclass(frozen=True)
class _ExactSPCall:
    kernel_prefix: str
    input_is_gathered: bool
    row_byte_multiple: int


# ep_workload supplies dispatch's largest-local input and combine's gathered
# input. Their outputs use the opposite geometry; only combine is all BF16.
_EXACT_SP_CALLS = {
    ("reduce_scatterv", "ep"): _ExactSPCall(
        "ncclDevKernel_Reduce_Sum_bf16_", True, int(PrecisionType.BF16.bytes_per_element)),
    ("all_gatherv", "ep"): _ExactSPCall("ncclDevKernel_AllGatherV_", False, 1),
}


class MeasuredCCOutOfRangeError(ValueError):
    """A collective request has no measured coverage; never extrapolate."""

    def __init__(
        self,
        curve_key: CurveKey,
        requested_bytes: int,
        covered_range: Optional[Tuple[int, int]],
        reason: str = "no measured coverage",
    ):
        self.curve_key = curve_key
        self.requested_bytes = requested_bytes
        self.covered_range = covered_range
        self.reason = reason
        super().__init__(
            f"{reason}: key={curve_key}, requested_bytes={requested_bytes}, "
            f"covered_range={covered_range}"
        )


def _row_family(rows: Tuple[int, ...]) -> Tuple[int, Tuple[int, ...]]:
    """The ranks holding the most rows, and the sorted rows of the other ranks.

    One rooted kernel runs per rank, so the measured time depends on how the
    rows are spread over the ranks, not only on their total. Shapes of one
    family differ only in the largest row count, and the family is order-free:
    the same multiset of rows is priced the same whichever rank holds which.
    """
    most = max(rows)
    return sum(count == most for count in rows), tuple(sorted(c for c in rows if c != most))


def _unequal_rows_bytes(op: str, rows: Tuple[int, ...], row_bytes: int) -> int:
    """Bytes that order the measured points inside one unequal row family.

    AllGatherV moves every rank's rows to every rank. Per-root Reduce leaves
    out the smallest rank's rows, which its own root reduces in place. Across
    families these bytes do not predict the time; the family keys the curve.
    """
    if op == "all_gatherv":
        return sum(rows) * row_bytes
    return (sum(rows) - min(rows)) * row_bytes


def _interpolate(size: int, lower: int, upper: int, low_us: float, high_us: float):
    weight = math.log(size / lower) / math.log(upper / lower)
    return math.exp(math.log(low_us) + weight * math.log(high_us / low_us))


@dataclass(frozen=True)
class _Curve:
    sizes: Tuple[int, ...]
    times_us: Tuple[float, ...]
    calls: Tuple[str, ...]

    def predict_us(self, size: int) -> float:
        index = bisect_left(self.sizes, size)
        if self.sizes[index] == size:
            return self.times_us[index]
        return _interpolate(
            size, self.sizes[index - 1], self.sizes[index],
            self.times_us[index - 1], self.times_us[index],
        )

    def describe(self):
        errors = [
            abs(_interpolate(
                self.sizes[i], self.sizes[i - 1], self.sizes[i + 1],
                self.times_us[i - 1], self.times_us[i + 1],
            ) / self.times_us[i] - 1)
            for i in range(1, len(self.sizes) - 1)
        ]
        return {
            "point_count": len(self.sizes),
            "byte_range": (self.sizes[0], self.sizes[-1]),
            "time_range_us": (min(self.times_us), max(self.times_us)),
            "calls": self.calls,
            "loo_absolute_relative_error": {
                "point_count": len(errors),
                "median": median(errors) if errors else None,
                "p90": float(np.percentile(errors, 90)) if errors else None,
                "max": max(errors) if errors else None,
            },
        }


class MeasuredCCBackend(BaseCCBackend):
    """Interpolate measured device medians only inside their measured range."""

    def __init__(
        self, config: MeasuredCCBackendConfig, cluster_type: ClusterType,
        device_type: str, network_device: str, num_devices: int,
        single_server_rows_only: bool = False,
        *,
        vllm_spec=None,
        admission_policy=None,
        admission_snapshot=None,
    ) -> None:
        super().__init__(
            config,
            cluster_type,
            device_type,
            network_device,
            num_devices,
            vllm_spec=vllm_spec,
            admission_policy=admission_policy,
            admission_snapshot=admission_snapshot,
        )
        # Set when only the rows measured inside one server may price. A server is a node
        # of this run's network device, which also names the default table directory.
        self._source_gpus_per_server = (
            BaseNodeSKUConfig.create_from_type_string(network_device).num_devices_per_node
            if single_server_rows_only else None
        )
        self._source_path = os.path.abspath(self._resolve_path(config.summary_csv_path))
        self._holdouts = []
        self._exact_sp_times = {}
        self._curves, self._dp_curves = self._load_curves()
        logger.info("Measured collective coverage: %s; holdout rows: %s",
                    self.describe_curves(), len(self._holdouts))

    def _load_curves(self):
        policy = getattr(self, "_admission_policy", None)
        snapshot = getattr(self, "_admission_snapshot", None)
        present, admitted = has_admitted_or_present_input(
            self._source_path,
            policy=policy,
            snapshot=snapshot,
            producer_family=("collectives", "step5_decode_sequence"),
        )
        if not present:
            raise FileNotFoundError(self._source_path)
        if admitted is not None:
            expected_vllm_version = (
                policy.expected_vllm_version
                if policy is not None and policy.expected_vllm_version is not None
                else (self._vllm_spec.label if getattr(self, "_vllm_spec", None) is not None else None)
            )
            validate_role_input_binding(
                admitted,
                cluster_type=self._cluster_type,
                domain="network",
                expected_sku=self._network_device or self._device_type,
                expected_vllm_version=expected_vllm_version,
            )
            self._source_admitted_input = admitted
        with open_admitted_text(
            self._source_path,
            newline="",
            policy=policy,
            snapshot=snapshot,
            producer_family=("collectives", "step5_decode_sequence"),
        ) as stream:
            reader = csv.DictReader(stream)
            missing = _REQUIRED_COLUMNS.difference(reader.fieldnames or ())
            rows = [(reader.line_num, row) for row in reader]
        if missing:
            raise ValueError(f"{self._source_path}: missing columns {sorted(missing)}")
        sample_lines = {}
        for line, row in rows:
            sample = tuple(row.get(column) for column in _SAMPLE_IDENTITY)
            if sample in sample_lines:
                raise ValueError(
                    f"{self._source_path}: lines {sample_lines[sample]} and {line} repeat the measured "
                    f"sample {dict(zip(_SAMPLE_IDENTITY, sample))}"
                )
            sample_lines[sample] = line
        samples = defaultdict(lambda: defaultdict(list))
        dp_samples = defaultdict(lambda: defaultdict(list))
        exact_sp_samples = defaultdict(list)
        calls = defaultdict(set)
        meanings = {}
        # Serving runs every DP rail at once; fewer rails share less bandwidth.
        serving_rails = defaultdict(int)
        for _, row in rows:
            if row.get("concurrent_dp_rails"):
                rails = int(row["concurrent_dp_rails"])
                serving_rails[row["group"]] = max(serving_rails[row["group"]], rails)
        # Valid rows measured across servers: they price nothing here but leave the table valid.
        excluded = 0
        for line, row in rows:
            # CPU synchronization is not device time.
            if (row["op"] == "cpu_all_reduce"
                    or (row.get("concurrent_dp_rails")
                        and int(row["concurrent_dp_rails"]) < serving_rails[row["group"]])):
                continue
            measured = _ROW_CURVES.get((row["call"], None),
                                      _ROW_CURVES.get((row["op"], row["group"])))
            key = (*(measured or (row["op"], row["group"])), int(row["group_size"]))
            if measured is None:
                raise ValueError(f"{self._source_path}:{line}: unsupported curve {key}")
            size, time_us = int(row["max_input_bytes"]), float(row["last_entry_median_us"])
            if (key[2] < 2 or size <= 0 or not math.isfinite(time_us) or time_us <= 0
                    or row["cuda_graph"] not in ("True", "False")):
                raise ValueError(f"{self._source_path}:{line}: invalid measured row {key}")
            call = row["call"]
            meaning = key[:2]
            if call in meanings and meanings[call] != meaning:
                raise ValueError(
                    f"{self._source_path}:{line}: ambiguous call {call!r}: "
                    f"{meanings[call]} vs {meaning}"
                )
            meanings[call] = meaning
            local = (self._source_gpus_per_server is None
                     or self._measured_in_one_server(row, line))
            cuda_graph = row["cuda_graph"] == "True"
            tokens = tuple(int(value) for value in row["tokens_per_dp_rank"].split("/"))
            unequal = min(tokens) != max(tokens)
            if key[1] == "dp":
                row_bytes = self._dp_row_bytes(row, key, tokens, size, line)
                key = (*key, row_bytes, cuda_graph, unequal, _row_family(tokens))
                if unequal:
                    size = _unequal_rows_bytes(key[0], tokens, row_bytes)
                if not local:
                    excluded += 1
                    continue
                dp_samples[key][size].append(time_us)
                calls[key].add(call)
                continue
            key = (*key, cuda_graph if key[0] in _GRAPH_KEYED_OPS else None)
            # A single active prompt leaves ranks of the group idle.
            if "single_active" in row["scenario"] or (unequal and key[:2] in _EXACT_SP_CALLS):
                sp_rows = (self._retained_sp_rows(row, key, size, line)
                           if key[:2] in _EXACT_SP_CALLS else None)
                if not local:
                    continue
                if sp_rows is None:
                    self._holdouts.append((key, dict(row)))
                else:
                    exact_sp_samples[(key, sp_rows, size)].append(time_us)
                continue
            if not local:
                excluded += 1
                continue
            samples[key][size].append(time_us)
            calls[key].add(call)
        if not samples and not dp_samples and not excluded:
            raise ValueError(f"{self._source_path}: no device collective curves")
        self._exact_sp_times = {key: median(times) for key, times in exact_sp_samples.items()}
        return self._fit(samples, calls), self._fit(dp_samples, calls)

    def _measured_in_one_server(self, row, line) -> bool:
        """Whether every group of the row ran inside one server of the network device.

        A row without recorded ranks is placed by vLLM's rank order, in which a
        TP group is consecutive ranks, so only a TP group that divides a server
        is known to sit in one.
        """
        size, width = int(row["group_size"]), self._source_gpus_per_server
        if not row.get("group_ranks"):
            return row["group"] == "tp" and width % size == 0
        try:
            groups = json.loads(row["group_ranks"])
            participants = ({int(rank) for rank in row["participating_ranks"].split("/")}
                            if row.get("participating_ranks") else set())
        except ValueError as error:
            raise ValueError(
                f"{self._source_path}:{line}: unreadable group_ranks {row['group_ranks']!r} "
                f"or participating_ranks {row.get('participating_ranks')!r}"
            ) from error
        listed = (isinstance(groups, list) and groups
                  and all(isinstance(group, list) and len(group) == size for group in groups))
        ranks = [rank for group in groups for rank in group] if listed else []
        rails = row.get("concurrent_dp_rails")
        if (not listed or any(type(rank) is not int or rank < 0 for rank in ranks)
                or len(set(ranks)) != len(ranks) or not participants <= set(ranks)
                or (rails and int(rails) != len(groups))):
            raise ValueError(
                f"{self._source_path}:{line}: group_ranks {row['group_ranks']} do not list disjoint "
                f"groups of {size} rank ids, one per recorded DP rail, that hold the participating ranks"
            )
        return all(len({rank // width for rank in group}) == 1 for group in groups)

    @staticmethod
    def _fit(samples, calls):
        curves = {}
        for key, points in sorted(samples.items()):
            sizes = tuple(sorted(points))
            times = tuple(median(points[size]) for size in sizes)
            curves[key] = _Curve(sizes, times, tuple(sorted(calls[key])))
            for i in range(1, len(sizes)):
                if times[i] < times[i - 1]:
                    logger.warning(
                        "Non-monotone measured collective %s: bytes=%s, us=%s",
                        key, sizes[i - 1:i + 1], times[i - 1:i + 1],
                    )
        return curves

    def _retained_sp_rows(self, row, key, size, line):
        """Recover the measured SP vector using the shared padding semantics."""
        location = f"{self._source_path}:{line}: invalid retained SP collective"
        required = {"tokens_per_dp_rank", "max_output_bytes", "kernels"}
        if any(not row.get(field) for field in required):
            raise ValueError(f"{location}: missing shape or kernel evidence")
        tokens = tuple(int(value) for value in row["tokens_per_dp_rank"].split("/"))
        tp, remainder = divmod(key[2], len(tokens))
        if len(tokens) < 2 or remainder or tp <= 1 or min(tokens) <= 0:
            raise ValueError(f"{location}: inconsistent DP/TP shape")
        widths = sequence_parallel_moe_token_widths(tokens, tp)
        if max(widths.local_tokens) == min(widths.local_tokens):
            return None
        evidence = _EXACT_SP_CALLS[key[:2]]
        kernels = [name for name in row["kernels"].split(";") if name.startswith("ncclDevKernel_")]
        if not kernels or any(not name.startswith(evidence.kernel_prefix) for name in kernels):
            raise ValueError(f"{location}: kernels do not prove {evidence.kernel_prefix}")
        local_rows = max(widths.local_tokens)
        input_rows, output_rows = ((widths.gathered_tokens, local_rows)
                                   if evidence.input_is_gathered
                                   else (local_rows, widths.gathered_tokens))
        row_bytes, remainder = divmod(size, input_rows)
        if (remainder or row_bytes % evidence.row_byte_multiple
                or int(row["max_output_bytes"]) != output_rows * row_bytes):
            raise ValueError(f"{location}: inconsistent SP rows and input/output bytes")
        return widths.local_tokens

    def _dp_row_bytes(self, row, key, tokens, size, line):
        """Recover the bytes per row from a DP row's input and output sizes."""
        gather = key[0] == "all_gatherv"
        row_bytes, remainder = divmod(size, max(tokens) if gather else sum(tokens))
        output_rows = sum(tokens) if gather else max(tokens)
        if (len(tokens) != key[2] or min(tokens) <= 0 or remainder
                or int(row["max_output_bytes"]) != output_rows * row_bytes):
            raise ValueError(
                f"{self._source_path}:{line}: inconsistent DP rows {tokens} "
                f"or input/output bytes for {key}"
            )
        return row_bytes

    def describe_curves(self):
        """Return loaded coverage and LOO diagnostics, not an accuracy guarantee."""
        return [
            dict(curve.describe(), key=key, source_files=(self._source_path,))
            for curves in (self._curves, self._dp_curves)
            for key, curve in sorted(curves.items())
        ]

    def describe_holdouts(self):
        """Compare held-out device rows with uniform curves, without fitting them."""
        result = []
        for key, row in self._holdouts:
            size, measured = int(row["max_input_bytes"]), float(row["last_entry_median_us"])
            curve = self._curves.get(key)
            predicted = (curve.predict_us(size) if curve is not None
                         and curve.sizes[0] <= size <= curve.sizes[-1] else None)
            result.append(dict(
                key=key, call=row["call"], group_size=key[2],
                scenario=row["scenario"], tokens=row["tokens_per_dp_rank"],
                bytes=size, measured_us=measured, curve_us=predicted,
                relative_error=predicted / measured - 1 if predicted is not None else None,
            ))
        return result

    def measured_backend_for(self, comm_domain, num_devices):
        return self

    def _curve_key(self, alias, implementation, num_devices, comm_domain, cuda_graph=None):
        measured = _COLLECTIVE_CURVES.get((alias, comm_domain, implementation))
        if measured is None:
            if alias == "alltoall":
                alias = "all_to_all"
            measured = (alias, comm_domain)
        return (*measured, num_devices, cuda_graph if measured[0] in _GRAPH_KEYED_OPS else None)

    @staticmethod
    def uses_exact_sp_rows(key, sp_rows):
        """Whether this curve and ordered SP vector require an exact measurement."""
        return (key[:2] in _EXACT_SP_CALLS and sp_rows is not None
                and max(sp_rows) != min(sp_rows))

    def predict_operator_collective(
        self, alias, implementation, data_size_bytes, num_devices, comm_domain,
        sp_rows=None, cuda_graph=None,
    ):
        """Price one communication operator, scaled by its role, domain and operation."""
        return self._scaled(
            "all_to_all" if alias == "alltoall" else alias, comm_domain,
            self._predict_operator_collective(
                alias, implementation, data_size_bytes, num_devices, comm_domain,
                sp_rows, cuda_graph,
            ),
        )

    def _predict_operator_collective(
        self, alias, implementation, data_size_bytes, num_devices, comm_domain,
        sp_rows=None, cuda_graph=None,
    ):
        """Resolve implementation and price uniform or exact ordered SP work."""
        key = self._curve_key(alias, implementation, num_devices, comm_domain, cuda_graph)
        if self.uses_exact_sp_rows(key, sp_rows):
            return self._predict_exact_sp(key, data_size_bytes, tuple(sp_rows))
        return self._lookup(self._curves, key, data_size_bytes)

    @staticmethod
    def _lookup(curves, key, data_size_bytes):
        curve = curves.get(key)
        coverage = (curve.sizes[0], curve.sizes[-1]) if curve else None
        if curve is None or not coverage[0] <= data_size_bytes <= coverage[1]:
            raise MeasuredCCOutOfRangeError(key, data_size_bytes, coverage)
        return curve.predict_us(data_size_bytes) / 1000.0

    def _predict(self, operation, data_size_bytes, num_devices, comm_domain, cuda_graph=None):
        return self._predict_operator_collective(
            operation, CollectiveImplementation.GROUP_COORDINATOR_DIM0,
            data_size_bytes, num_devices, comm_domain, cuda_graph=cuda_graph,
        )

    def _predict_exact_sp(self, key, data_size_bytes, rows):
        time_us = self._exact_sp_times.get((key, rows, data_size_bytes))
        if time_us is None:
            curve = self._curves.get(key)
            coverage = (curve.sizes[0], curve.sizes[-1]) if curve else None
            raise MeasuredCCOutOfRangeError(
                key, data_size_bytes, coverage,
                reason=f"unequal SP rows {rows} have no exact collective measurement",
            )
        return time_us / 1000.0

    def _predict_dp_rows(self, operation, rows, row_bytes, cuda_graph, comm_domain):
        """Price a DP-group gather or scatter from each rank's row count.

        Equal rows use the largest rank's input bytes: its own rows for a
        gather, every rank's rows for a scatter. Unequal rows are priced only
        from their own measured row family; an unmeasured spread of rows over
        the ranks raises instead of borrowing another family's curve.
        """
        rows = tuple(rows)
        measured = _COLLECTIVE_CURVES.get(
            (operation, comm_domain, CollectiveImplementation.GROUP_COORDINATOR_DIM0),
            (operation, comm_domain),
        )
        unequal = min(rows) != max(rows)
        if unequal:
            size = _unequal_rows_bytes(measured[0], rows, row_bytes)
        else:
            size = (rows[0] if measured[0] == "all_gatherv" else sum(rows)) * row_bytes
        key = (*measured, len(rows), row_bytes, cuda_graph, unequal, _row_family(rows))
        return self._lookup(self._dp_curves, key, size)

    def _predict_allreduce(
        self, data_size_bytes, num_devices, cluster_type=None, comm_domain=None, *, cuda_graph,
    ):
        return self._predict("allreduce", data_size_bytes, num_devices, comm_domain, cuda_graph)

    def _predict_allgather(self, data_size_bytes, num_devices, cluster_type=None, comm_domain=None):
        return self._predict("allgather", data_size_bytes, num_devices, comm_domain)

    def _predict_reduce_scatter(self, data_size_bytes, num_devices, cluster_type=None, comm_domain=None):
        return self._predict("reduce_scatter", data_size_bytes, num_devices, comm_domain)

    def _predict_all_to_all(self, data_size_bytes, num_devices, cluster_type=None, comm_domain=None):
        return self._predict("all_to_all", data_size_bytes, num_devices, comm_domain)

    def predict_all_to_allv(self, matrix, *, comm_domain):
        # Existing measured curves have no per-pair byte dimension; a scalar
        # curve cannot distinguish matrices with the same largest input.
        raise MeasuredCCOutOfRangeError(
            ("all_to_allv", comm_domain, len(matrix), None), max(map(sum, matrix)), None,
            reason=f"no all-to-allv matrix measurement in {self._source_path}",
        )

    def _predict_broadcast(self, data_size_bytes, num_devices, cluster_type=None, comm_domain=None):
        return self._predict("broadcast", data_size_bytes, num_devices, comm_domain)

    def _predict_send_recv(self, data_size_bytes, cluster_type=None, comm_domain=None, *, source_stage):
        return self._predict("send_recv", data_size_bytes, 2, comm_domain)


CCBackendFactory.register(CCBackendType.MEASURED, MeasuredCCBackend)
