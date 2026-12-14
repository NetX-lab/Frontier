"""Compare roofline operator times with the measured times of profiling tables.

For every linear-operator, attention, Step5 attention and MoE table under a
compute root, each measured operator call that has a roofline work model is priced with
``frontier.operator_work.roofline`` on the table's device and set beside the
measured median time. Operators take their precision from the model config.
A routed expert product takes its recorded precision when the row specifies one.

Two checks are reported per operator, TP size, EP size and row group:

- The gate: error = roofline / measured - 1 on the median over the group's
  calls. The group passes when the error is not below ``--gate-lowest-error``.
- The roofline is an ideal estimate from vendor peak rates, so the ratio
  roofline / measured is expected to stay at or below 1. A ratio above 1 means
  the work model counts more work than the kernel does, or the measurement does
  not cover the whole operator.

Where a table records the number of launched kernels, it is set beside the
number the work model assumes.

The result says how optimistic the ideal estimate is. It is not calibration evidence.
The three user-set roofline terms default to their neutral values; passing
them shows what a chosen kernel launch time or efficiency does to the ratios.

Run from the repository root:

    PYTHONPATH=$PWD python tests/comparison/calibration/roofline_against_measured.py \
        --compute-root data/profiling/vllm/v0.10.2/compute --output-dir <directory>
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import sys
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from frontier.attention.dsv4_features import (
    PHASE_DUMMY,
    build_dsv4_dummy_features,
    build_dsv4_features,
)
from frontier.attention.step5 import describe_step5_layer
from frontier.config.device_sku_config import BaseDeviceSKUConfig
from frontier.config.model_config import BaseModelConfig
from frontier.config.precision_type import PrecisionType
from frontier.config.quantization_manager import QuantizationManager
from frontier.execution_time_predictor.step5 import step5_workload_of_row
from frontier.operator_work.attention import (
    KVCacheSaveWork,
    attention_layouts_of_profiling_rows,
    attention_work,
)
from frontier.operator_work.grouped_gemm import LaneRoutedRows, lane_routed_rows_of_profiling_rows
from frontier.operator_work.roofline.deepseek_v4_attention import DeepSeekV4AttentionWork
from frontier.operator_work.roofline.operators import ROOFLINE_OPERATORS, roofline_work
from frontier.operator_work.roofline.precisions import OperatorPrecisions
from frontier.operator_work.roofline.step5_attention import Step5AttentionWork
from frontier.operator_work.roofline.work import RooflineSettings, roofline_time_ms
from frontier.operators import resolve_operator_query_tp_mode
from frontier.operators.families import get_operator_family
from frontier.operators.spec import TensorParallelMode
from frontier.spec_decode.mtp_registry import get_target_embedded_mtp_linear_ops

# A table name is its kind, then the measurement type and the version of the
# measurement when it is not the first one.
TABLE_NAME = re.compile(
    r"(?P<kind>linear_op|attention_graph_replay|step5_attention|attention|moe)"
    r"(_kernel_only)?(_v\d+\w*)?\.csv"
)
TP_COLUMN = "num_tensor_parallel_workers"
EP_COLUMN = "expert_parallel_size"
SKIP_COLUMNS = ("device", "model", "table", "operator", "reason")
GROUP_COLUMNS = ("operator", "tensor_parallel_size", "expert_parallel_size", "row_group", "precision")

SUMMARY_COLUMNS = (
    "device",
    "model",
    "table",
    *GROUP_COLUMNS,
    "rows",
    "error_median",
    "within_gate",
    "ratio_p10",
    "ratio_median",
    "ratio_p90",
    "ratio_max",
    "rows_above_measured",
    "not_above_measured",
    "share_of_rows_bound_by_arithmetic",
    "small_roofline_ms",
    "small_measured_ms",
    "small_ratio",
    "large_roofline_ms",
    "large_measured_ms",
    "large_ratio",
    "launched_kernels_in_work_model",
    "launched_kernels_measured",
)


@dataclass(frozen=True)
class PricedCall:
    """One measured operator call with its roofline time."""

    operator: str
    tensor_parallel_size: int
    expert_parallel_size: int
    row_group: str
    precision: str
    roofline_ms: float
    measured_ms: float
    bound_by_arithmetic: bool
    launched_kernels: int
    measured_kernels: float


def _measured_operators(frame: pd.DataFrame) -> list[str]:
    return sorted(
        {
            column.split(".")[1]
            for column in frame.columns
            if column.startswith("time_stats.") and column.endswith(".median")
        }
    )


def operator_precisions(model: BaseModelConfig) -> OperatorPrecisions:
    """The roofline predictor's precisions of a model's operators, without a cluster role."""
    QuantizationManager.reset()
    quantization = QuantizationManager()
    quantization.configure_from_model_config(model)
    return OperatorPrecisions(model, quantization)


class TablePricer:
    """Prices the measured calls of one table on one device."""

    def __init__(
        self,
        frame: pd.DataFrame,
        model: BaseModelConfig,
        precisions: OperatorPrecisions,
        device: BaseDeviceSKUConfig,
        settings: RooflineSettings,
    ) -> None:
        self._frame = frame
        self._model = model
        self._precisions = precisions
        self._device = device
        self._settings = settings
        # Operators the device has no peak rate for, with the reason.
        self.operators_without_device_rate: dict[str, str] = {}

    def _calls(
        self,
        operator: str,
        rows: pd.DataFrame,
        counts: list,
        replicated: bool = False,
        row_groups: list[str] | None = None,
        *,
        expert_precision: PrecisionType | None = None,
    ) -> Iterator[PricedCall]:
        measured = rows[f"time_stats.{operator}.median"].to_numpy(dtype=float)
        kernel_column = f"time_stats.{operator}.kernel_count"
        kernels = (
            rows[kernel_column].to_numpy(dtype=float)
            if kernel_column in rows.columns
            else np.full(len(rows), np.nan)
        )
        tp_sizes = rows[TP_COLUMN].to_numpy(dtype=int)
        ep_sizes = (
            rows[EP_COLUMN].to_numpy(dtype=int)
            if EP_COLUMN in rows.columns
            else np.ones(len(rows), dtype=int)
        )
        dimensions = {
            tp: self._precisions.dimensions(operator, tp) for tp in {1, *map(int, tp_sizes)}
        }
        if expert_precision is not None:
            dimensions = {tp: replace(shape, precision=expert_precision) for tp, shape in dimensions.items()}
        memory_bandwidth = self._device.memory_bandwidth() * self._settings.memory_efficiency
        for index, call_counts in enumerate(counts):
            if not measured[index] > 0:
                continue
            own_tp = 1 if replicated else int(tp_sizes[index])
            work = roofline_work(operator, dimensions[own_tp], call_counts)
            if work.arithmetic_precision not in self._device.peak_arithmetic_tflops:
                self.operators_without_device_rate[operator] = (
                    f"device {self._device.get_type().name} has no "
                    f"{work.arithmetic_precision.name} rate in the device registry"
                )
                return
            arithmetic_rate = (
                self._device.peak_arithmetic_rate(work.arithmetic_precision)
                * self._settings.compute_efficiency
            )
            yield PricedCall(
                operator=operator,
                tensor_parallel_size=int(tp_sizes[index]),
                expert_parallel_size=int(ep_sizes[index]),
                row_group="" if row_groups is None else row_groups[index],
                precision=dimensions[own_tp].precision.name,
                roofline_ms=roofline_time_ms(work, self._device, self._settings),
                measured_ms=float(measured[index]),
                bound_by_arithmetic=(
                    work.arithmetic_operations / arithmetic_rate
                    > work.bytes_moved / memory_bandwidth
                ),
                launched_kernels=work.launched_kernels,
                measured_kernels=float(kernels[index]),
            )

    def _is_replicated(self, operator: str) -> bool:
        """Whether every rank holds the operator's full weights, whatever the row's TP size."""
        # The predictor prices the linear operators of an embedded
        # multi-token-prediction head at the attention TP size.
        if operator in get_target_embedded_mtp_linear_ops():
            return False
        tp_mode = resolve_operator_query_tp_mode(
            operator, architecture_profile=self._model.get_model_architecture_profile()
        )
        return tp_mode is TensorParallelMode.REPLICATED

    def _operators_with_roofline_work(self) -> list[str]:
        return [
            operator
            for operator in _measured_operators(self._frame)
            if operator in ROOFLINE_OPERATORS
        ]

    def linear_operators_of_absent_layers(self) -> dict[str, str]:
        """Measured linear operators of a kind of FFN layer the model config does not have.

        A table of an older profiler can hold a dense MLP measured for a model
        whose layers are all MoE. The model config gives such an operator no
        width, so it has no roofline time. Maps each operator to its layer kind.
        """
        profile = self._model.get_model_architecture_profile()
        layer_kind_of = {
            operator.profiling_name(): contract.layer_kind.value
            for contract in profile.layer_contracts
            if not contract.is_active(profile, self._model)
            for family_id in contract.operator_family_ids
            for operator in get_operator_family(family_id).operators
        }
        return {
            operator: layer_kind_of[operator]
            for operator in self._operators_with_roofline_work()
            if operator in layer_kind_of
        }

    def linear_calls(self) -> Iterator[PricedCall]:
        tokens = [int(value) for value in self._frame["num_tokens"]]
        absent_layers = self.linear_operators_of_absent_layers()
        for operator in self._operators_with_roofline_work():
            if operator not in absent_layers:
                yield from self._calls(operator, self._frame, tokens, self._is_replicated(operator))

    def attention_calls(self) -> Iterator[PricedCall]:
        layouts = list(attention_layouts_of_profiling_rows(self._frame))
        work = [
            attention_work(
                prefill_query_tokens=queries,
                prefill_cached_tokens=cached,
                decode_context_tokens=contexts,
            )
            for queries, cached, contexts in layouts
        ]
        # Each prefill request writes its new tokens, each decode request one token.
        cache_writes = [
            KVCacheSaveWork(
                tokens_written=sum(queries) + len(contexts),
                request_count=len(queries) + len(contexts),
                mean_decode_context=int(np.mean(contexts)) if contexts else 0,
            )
            for queries, _, contexts in layouts
        ]
        has_prefill = np.array([call.prefill_requests > 0 for call in work])
        has_decode = np.array([call.decode_requests > 0 for call in work])
        for operator, selected, counts in (
            ("attn_prefill", has_prefill, work),
            ("attn_decode", has_decode, work),
            ("attn_kv_cache_save", has_prefill | has_decode, cache_writes),
        ):
            yield from self._calls(
                operator,
                self._frame[selected],
                [call for call, keep in zip(counts, selected) if keep],
            )
        yield from self._kv_cache_extract_calls(work)

    def _kv_cache_extract_calls(self, work: list) -> Iterator[PricedCall]:
        """The gather of each prefill request's KV blocks, on rows with one prefill request.

        The profiler times one gather per prefill request, so only a row with a
        single prefill request has a measured time of one known gather. The
        gather copies whole blocks: the request's key tokens rounded up to the
        block size.
        """
        operator = "attn_kv_cache_extract"
        if f"time_stats.{operator}.median" not in self._frame.columns:
            return
        single_prefill = np.array([call.prefill_requests == 1 for call in work])
        block_size = self._frame["block_size"].to_numpy(dtype=int)[single_prefill]
        key_tokens = np.array([call.key_tokens for call in work], dtype=int)[single_prefill]
        gathered_tokens = -(-key_tokens // block_size) * block_size
        yield from self._calls(
            operator, self._frame[single_prefill], [int(tokens) for tokens in gathered_tokens]
        )

    def deepseek_v4_attention_calls(self) -> Iterator[PricedCall]:
        """The scopes of the DeepSeek-V4 attention replay, grouped by layer variant and phase.

        The batch features of a row are built from its request lists as the
        trained DeepSeek-V4 attention predictor builds them.
        """
        work, row_groups = [], []
        for row in self._frame.to_dict("records"):
            if row["phase"] == PHASE_DUMMY:
                features = build_dsv4_dummy_features(int(row["padded_rows"]))
            else:
                queries = json.loads(row["prefill_seq_lens"])
                cached = json.loads(row["prefill_kv_cache_sizes"])
                contexts = json.loads(row["decode_kv_cache_sizes"])
                features = build_dsv4_features(
                    queries + [1] * len(contexts),
                    cached + contexts,
                    [False] * len(queries) + [True] * len(contexts),
                    variant=row["attention_variant"],
                    compress_ratio=int(row["compress_ratio"]),
                    sliding_window=self._model.sliding_window,
                    index_topk=self._model.index_topk,
                    padded_rows=int(row["padded_rows"]),
                )
            # An uncompressed layer has ratio 0 in the model config and 1 in the work model.
            work.append(DeepSeekV4AttentionWork(features, max(1, int(row["compress_ratio"]))))
            row_groups.append(f"{row['attention_variant']}/{row['phase']}")
        for operator in self._operators_with_roofline_work():
            yield from self._calls(
                operator, self._frame, work, self._is_replicated(operator), row_groups
            )

    def step5_attention_calls(self) -> Iterator[PricedCall]:
        """The scopes of each Step5 attention call, grouped by layer kind, phase, graph mode and workload.

        A row's scopes and their steps come from the layer metadata, as the
        roofline predictor takes them. A scope the row's call does not run has
        no measured time.
        """
        metadata_of_layer = {}
        rows_of_scope: dict[str, list[int]] = {}
        work_of_scope: dict[str, list[Step5AttentionWork]] = {}
        row_groups = []
        for index, row in enumerate(self._frame.to_dict("records")):
            layer = (int(row["global_layer_id"]), int(row[TP_COLUMN]))
            if layer not in metadata_of_layer:
                metadata_of_layer[layer] = describe_step5_layer(
                    self._model,
                    layer[0],
                    attention_tp_size=layer[1],
                    moe_tp_size=1,
                    expert_parallel_size=1,
                )
            metadata = metadata_of_layer[layer]
            workload = step5_workload_of_row(row)
            row_groups.append(
                "/".join(
                    row[name]
                    for name in ("attention_variant", "phase", "graph_mode", "native_workload")
                )
            )
            for scope, steps in metadata.attention_scopes(workload):
                rows_of_scope.setdefault(scope, []).append(index)
                work_of_scope.setdefault(scope, []).append(
                    Step5AttentionWork(metadata, workload, scope, steps)
                )
        for scope, rows in rows_of_scope.items():
            yield from self._calls(
                scope,
                self._frame.iloc[rows],
                work_of_scope[scope],
                row_groups=[row_groups[index] for index in rows],
            )

    def moe_calls(self) -> Iterator[PricedCall]:
        gate_rows = self._frame["num_tokens"]
        # A row of a balanced rank class holds the tokens its routing was drawn
        # for in ``num_tokens`` and the rows its gate ran on beside them.
        if "gating_num_tokens" in self._frame.columns:
            gate_rows = self._frame["gating_num_tokens"].fillna(gate_rows)
        tokens = [int(value) for value in gate_rows]
        routed_rows = [
            LaneRoutedRows(**row)
            for row in lane_routed_rows_of_profiling_rows(self._frame).to_dict("records")
        ]
        for operator, counts in (
            ("moe_gating_linear", tokens),
            ("moe_gating_routing_topk", tokens),
            ("moe_shuffling", routed_rows),
            ("moe_grouped_gemm", routed_rows),
        ):
            if f"time_stats.{operator}.median" not in self._frame.columns:
                continue
            if operator == "moe_grouped_gemm" and "moe_routed_precision" in self._frame:
                for label, positions in self._frame.groupby("moe_routed_precision", dropna=False).indices.items():
                    yield from self._calls(
                        operator, self._frame.iloc[positions], [counts[i] for i in positions],
                        expert_precision=PrecisionType.from_string(label),
                    )
            else:
                yield from self._calls(operator, self._frame, counts)

    def calls(self, table_kind: str) -> Iterator[PricedCall]:
        return {
            "linear_op": self.linear_calls,
            "attention": self.attention_calls,
            "attention_graph_replay": self.deepseek_v4_attention_calls,
            "step5_attention": self.step5_attention_calls,
            "moe": self.moe_calls,
        }[table_kind]()


def _half(calls: pd.DataFrame) -> dict[str, float]:
    return {
        "roofline_ms": calls["roofline_ms"].median(),
        "measured_ms": calls["measured_ms"].median(),
        "ratio": calls["ratio"].median(),
    }


def summarize(calls: pd.DataFrame, gate_lowest_error: float) -> dict[str, object]:
    """Gate verdict and ratio statistics of one group of calls of one operator.

    The small and the large half are split at the median roofline time, which
    does not depend on the measured time.
    """
    calls = calls.assign(ratio=calls["roofline_ms"] / calls["measured_ms"])
    at_or_below_median = calls["roofline_ms"] <= calls["roofline_ms"].median()
    small = _half(calls[at_or_below_median])
    large = _half(calls[~at_or_below_median]) if (~at_or_below_median).any() else small
    measured_kernels = sorted(calls["measured_kernels"].dropna().unique())
    error_median = calls["ratio"].median() - 1
    return {
        "rows": len(calls),
        "error_median": error_median,
        "within_gate": "PASS" if error_median >= gate_lowest_error else "FAIL",
        "ratio_p10": calls["ratio"].quantile(0.1),
        "ratio_median": calls["ratio"].median(),
        "ratio_p90": calls["ratio"].quantile(0.9),
        "ratio_max": calls["ratio"].max(),
        "rows_above_measured": int((calls["ratio"] > 1).sum()),
        "not_above_measured": "FAIL" if (calls["ratio"] > 1).any() else "PASS",
        "share_of_rows_bound_by_arithmetic": calls["bound_by_arithmetic"].mean(),
        **{f"small_{name}": value for name, value in small.items()},
        **{f"large_{name}": value for name, value in large.items()},
        "launched_kernels_in_work_model": " ".join(
            str(int(value)) for value in sorted(calls["launched_kernels"].unique())
        ),
        "launched_kernels_measured": " ".join(str(int(value)) for value in measured_kernels),
    }


def _reason_to_skip(
    frame: pd.DataFrame, device: BaseDeviceSKUConfig, model: BaseModelConfig
) -> str | None:
    if frame["profiling_precision"].nunique() != 1:
        return "the table mixes profiling precisions"
    precision = PrecisionType.from_string(frame["profiling_precision"].iloc[0])
    if precision is not model.get_default_precision():
        return (
            f"the table's profiling precision {precision.name} differs from the model config's "
            f"default precision {model.get_default_precision().name}"
        )
    quant_signatures = (
        set(frame["quant_signature"]) if "quant_signature" in frame.columns else {"none"}
    )
    if quant_signatures != {model.get_quant_signature()}:
        return (
            f"the table's quantization {sorted(quant_signatures)} differs from the model "
            f"config's {model.get_quant_signature()!r}"
        )
    if device.memory_bandwidth_gb_per_s is None:
        return f"device {device.get_type().name} has no memory bandwidth in the device registry"
    for column in ("n_embd", "hidden_dim"):
        if column in frame.columns and (frame[column] != model.embedding_dim).any():
            return f"the table's {column} differs from the model config's hidden size"
    return None


def compare(
    compute_root: Path, settings: RooflineSettings, gate_lowest_error: float
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    summaries: list[dict[str, object]] = []
    skipped: list[dict[str, object]] = []
    # A model directory is one level below its device, or two below it when the
    # model name has an organization.
    tables_of_model: dict[tuple[str, str], list[tuple[str, Path]]] = {}
    for table_path in sorted(compute_root.rglob("*.csv")):
        name = TABLE_NAME.fullmatch(table_path.name)
        if name is None:
            continue
        device_name, *model_parts = table_path.relative_to(compute_root).parts[:-1]
        tables_of_model.setdefault((device_name, "/".join(model_parts)), []).append(
            (name["kind"], table_path)
        )
    for (device_name, model_name), tables in tables_of_model.items():
        identity = {"device": device_name, "model": model_name}
        device = BaseDeviceSKUConfig.create_from_type_string(device_name)
        # A device without any peak rate is decided before a table is read.
        if not device.peak_arithmetic_tflops:
            reason = f"device {device.get_type().name} has no peak rates in the device registry"
            skipped.extend({**identity, "table": path.name, "reason": reason} for _, path in tables)
            continue
        model = BaseModelConfig.create_from_name(model_name)
        precisions = operator_precisions(model)
        for table_kind, table_path in tables:
            table = {**identity, "table": table_path.name}
            frame = pd.read_csv(table_path, low_memory=False)
            reason = _reason_to_skip(frame, device, model)
            if reason is not None:
                skipped.append({**table, "reason": reason})
                continue
            pricer = TablePricer(frame, model, precisions, device, settings)
            if table_kind == "linear_op":
                skipped.extend(
                    {
                        **table,
                        "operator": operator,
                        "reason": f"the model config has no {layer_kind} FFN layer",
                    }
                    for operator, layer_kind in pricer.linear_operators_of_absent_layers().items()
                )
            calls = pd.DataFrame(
                pricer.calls(table_kind), columns=[field.name for field in fields(PricedCall)]
            )
            skipped.extend(
                {**table, "operator": operator, "reason": reason}
                for operator, reason in pricer.operators_without_device_rate.items()
            )
            for group_key, group in calls.groupby(list(GROUP_COLUMNS)):
                summaries.append(
                    {
                        **table,
                        **dict(zip(GROUP_COLUMNS, group_key)),
                        **summarize(group, gate_lowest_error),
                    }
                )
            print(f"{device_name}/{model_name}/{table_path.name}: {len(calls)} calls", flush=True)
    return summaries, skipped


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--compute-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--gate-lowest-error",
        type=float,
        required=True,
        help="lowest median error roofline / measured - 1 a group may have, such as -0.8",
    )
    neutral = RooflineSettings()
    parser.add_argument("--kernel-launch-time-ms", type=float, default=neutral.kernel_launch_time_ms)
    parser.add_argument("--compute-efficiency", type=float, default=neutral.compute_efficiency)
    parser.add_argument("--memory-efficiency", type=float, default=neutral.memory_efficiency)
    arguments = parser.parse_args(argv)
    if arguments.output_dir.exists():
        parser.error(f"--output-dir {arguments.output_dir} exists; the results need a new directory")
    settings = RooflineSettings(
        kernel_launch_time_ms=arguments.kernel_launch_time_ms,
        compute_efficiency=arguments.compute_efficiency,
        memory_efficiency=arguments.memory_efficiency,
    )

    summaries, skipped = compare(arguments.compute_root, settings, arguments.gate_lowest_error)
    arguments.output_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(arguments.output_dir / "summary.csv", SUMMARY_COLUMNS, summaries)
    _write_csv(arguments.output_dir / "skipped.csv", SKIP_COLUMNS, skipped)
    (arguments.output_dir / "run.json").write_text(
        json.dumps(
            {
                "compute_root": str(arguments.compute_root),
                "roofline_settings": asdict(settings),
                "gate_lowest_error": arguments.gate_lowest_error,
                "python": platform.python_version(),
                "pandas": pd.__version__,
                "summary_rows": len(summaries),
                "groups_within_gate": sum(row["within_gate"] == "PASS" for row in summaries),
                "groups_below_gate": sum(row["within_gate"] == "FAIL" for row in summaries),
                "rows_above_measured": sum(row["rows_above_measured"] for row in summaries),
                "skipped_tables": sum("operator" not in row for row in skipped),
                "skipped_operators": sum("operator" in row for row in skipped),
            },
            indent=2,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
