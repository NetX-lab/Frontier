"""Compare roofline operator times with the measured times of profiling tables.

For every linear-operator, dense attention and MoE table under a compute root,
each measured operator call that has a roofline work model is priced with
``frontier.operator_work.roofline`` on the table's device and set beside the
measured median time. The roofline is an ideal estimate from vendor peak rates,
so the ratio roofline / measured is expected to stay at or below 1; a ratio above
1 fails that check and means the work model counts more work than the kernel
does, or the measurement does not cover the whole operator. Where a table records the number of launched
kernels, it is set beside the number the work model assumes.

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
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from frontier.config.device_sku_config import BaseDeviceSKUConfig
from frontier.config.model_config import BaseModelConfig
from frontier.config.precision_type import PrecisionType
from frontier.operator_work.attention import AttentionWork, attention_work_of_profiling_rows
from frontier.operator_work.grouped_gemm import LaneRoutedRows, lane_routed_rows_of_profiling_rows
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.operators import ROOFLINE_OPERATORS, roofline_work
from frontier.operator_work.roofline.work import RooflineSettings, roofline_time_ms
from frontier.operators import resolve_operator_query_tp_mode
from frontier.operators.families import get_operator_family
from frontier.operators.spec import TensorParallelMode

TABLE_KINDS = ("linear_op", "attention", "moe")
TP_COLUMN = "num_tensor_parallel_workers"
EP_COLUMN = "expert_parallel_size"
# The operator registry does not hold the linear operators of an embedded
# multi-token-prediction head, so it cannot say which TP size their rows have.
OPERATORS_WITHOUT_REGISTERED_TP_MODE = ("mtp_fusion_proj", "lm_head_linear")
SKIP_COLUMNS = ("device", "model", "table", "operator", "reason")

SUMMARY_COLUMNS = (
    "device",
    "model",
    "table",
    "operator",
    "tensor_parallel_size",
    "expert_parallel_size",
    "rows",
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


class TablePricer:
    """Prices the measured calls of one table on one device."""

    def __init__(
        self,
        frame: pd.DataFrame,
        model: BaseModelConfig,
        device: BaseDeviceSKUConfig,
        settings: RooflineSettings,
    ) -> None:
        self._frame = frame
        self._model = model
        self._device = device
        self._settings = settings
        self._precision = PrecisionType.from_string(frame["profiling_precision"].iloc[0])
        self._dimensions: dict[int, OperatorDimensions] = {}

    def _dimensions_at(self, tensor_parallel_size: int) -> OperatorDimensions:
        if tensor_parallel_size not in self._dimensions:
            self._dimensions[tensor_parallel_size] = OperatorDimensions(
                self._model, tensor_parallel_size, self._precision
            )
        return self._dimensions[tensor_parallel_size]

    def _calls(
        self, operator: str, rows: pd.DataFrame, counts: list, replicated: bool = False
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
        arithmetic_rate = (
            self._device.peak_arithmetic_rate(self._precision) * self._settings.compute_efficiency
        )
        memory_bandwidth = self._device.memory_bandwidth() * self._settings.memory_efficiency
        for index, call_counts in enumerate(counts):
            if not measured[index] > 0:
                continue
            own_tp = 1 if replicated else int(tp_sizes[index])
            work = roofline_work(operator, self._dimensions_at(own_tp), call_counts)
            yield PricedCall(
                operator=operator,
                tensor_parallel_size=int(tp_sizes[index]),
                expert_parallel_size=int(ep_sizes[index]),
                roofline_ms=roofline_time_ms(work, self._device, self._settings),
                measured_ms=float(measured[index]),
                bound_by_arithmetic=(
                    work.arithmetic_operations / arithmetic_rate
                    > work.bytes_moved / memory_bandwidth
                ),
                launched_kernels=work.launched_kernels,
                measured_kernels=float(kernels[index]),
            )

    def _linear_operators(self) -> list[str]:
        return [
            operator
            for operator in _measured_operators(self._frame)
            if operator in ROOFLINE_OPERATORS
            and operator not in OPERATORS_WITHOUT_REGISTERED_TP_MODE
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
            for operator in self._linear_operators()
            if operator in layer_kind_of
        }

    def linear_calls(self) -> Iterator[PricedCall]:
        profile = self._model.get_model_architecture_profile()
        tokens = [int(value) for value in self._frame["num_tokens"]]
        absent_layers = self.linear_operators_of_absent_layers()
        for operator in self._linear_operators():
            if operator in absent_layers:
                continue
            tp_mode = resolve_operator_query_tp_mode(operator, architecture_profile=profile)
            yield from self._calls(
                operator,
                self._frame,
                tokens,
                replicated=tp_mode is TensorParallelMode.REPLICATED,
            )

    def attention_calls(self) -> Iterator[PricedCall]:
        work_counts = attention_work_of_profiling_rows(self._frame)
        work = [AttentionWork(**row) for row in work_counts.to_dict("records")]
        has_prefill = (work_counts["prefill_requests"] > 0).to_numpy()
        has_decode = (work_counts["decode_requests"] > 0).to_numpy()
        for operator, selected in (
            ("attn_prefill", has_prefill),
            ("attn_decode", has_decode),
            ("attn_kv_cache_save", has_prefill | has_decode),
        ):
            yield from self._calls(
                operator,
                self._frame[selected],
                [call for call, keep in zip(work, selected) if keep],
            )
        yield from self._kv_cache_extract_calls(work_counts)

    def _kv_cache_extract_calls(self, work_counts: pd.DataFrame) -> Iterator[PricedCall]:
        """The gather of each prefill request's KV blocks, on rows with one prefill request.

        The profiler times one gather per prefill request, so only a row with a
        single prefill request has a measured time of one known gather. The
        gather copies whole blocks: the request's key tokens rounded up to the
        block size.
        """
        operator = "attn_kv_cache_extract"
        if f"time_stats.{operator}.median" not in self._frame.columns:
            return
        single_prefill = (work_counts["prefill_requests"] == 1).to_numpy()
        block_size = self._frame["block_size"].to_numpy(dtype=int)[single_prefill]
        key_tokens = work_counts["key_tokens"].to_numpy(dtype=int)[single_prefill]
        gathered_tokens = -(-key_tokens // block_size) * block_size
        yield from self._calls(
            operator, self._frame[single_prefill], [int(tokens) for tokens in gathered_tokens]
        )

    def moe_calls(self) -> Iterator[PricedCall]:
        tokens = [int(value) for value in self._frame["num_tokens"]]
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
            if f"time_stats.{operator}.median" in self._frame.columns:
                yield from self._calls(operator, self._frame, counts)

    def calls(self, table_kind: str) -> Iterator[PricedCall]:
        return {
            "linear_op": self.linear_calls,
            "attention": self.attention_calls,
            "moe": self.moe_calls,
        }[table_kind]()


def _half(calls: pd.DataFrame) -> dict[str, float]:
    return {
        "roofline_ms": calls["roofline_ms"].median(),
        "measured_ms": calls["measured_ms"].median(),
        "ratio": calls["ratio"].median(),
    }


def summarize(calls: pd.DataFrame) -> dict[str, object]:
    """Ratio statistics of one operator at one TP and EP size.

    The small and the large half are split at the median roofline time, which
    does not depend on the measured time.
    """
    calls = calls.assign(ratio=calls["roofline_ms"] / calls["measured_ms"])
    at_or_below_median = calls["roofline_ms"] <= calls["roofline_ms"].median()
    small = _half(calls[at_or_below_median])
    large = _half(calls[~at_or_below_median]) if (~at_or_below_median).any() else small
    measured_kernels = sorted(calls["measured_kernels"].dropna().unique())
    return {
        "rows": len(calls),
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


def _table_kind(path: Path) -> str | None:
    for kind in TABLE_KINDS:
        if path.name == f"{kind}.csv" or path.name == f"{kind}_kernel_only.csv":
            return kind
    return None


def _reason_to_skip(
    frame: pd.DataFrame, device: BaseDeviceSKUConfig, model: BaseModelConfig
) -> str | None:
    precision = PrecisionType.from_string(frame["profiling_precision"].iloc[0])
    if frame["profiling_precision"].nunique() != 1:
        return "the table mixes profiling precisions"
    if "quant_signature" in frame.columns and (frame["quant_signature"] != "none").any():
        return "quantized table: each operator's precision comes from the quantization settings"
    if device.memory_bandwidth_gb_per_s is None:
        return f"device {device.get_type().name} has no memory bandwidth in the device registry"
    if precision not in device.peak_arithmetic_tflops:
        return f"device {device.get_type().name} has no {precision.name} rate in the device registry"
    for column in ("n_embd", "hidden_dim"):
        if column in frame.columns and (frame[column] != model.embedding_dim).any():
            return f"the table's {column} differs from the model config's hidden size"
    return None


def compare(
    compute_root: Path, settings: RooflineSettings
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    summaries: list[dict[str, object]] = []
    skipped: list[dict[str, object]] = []
    for table_path in sorted(compute_root.glob("*/*/*.csv")):
        table_kind = _table_kind(table_path)
        if table_kind is None:
            continue
        device_name, model_name = table_path.parts[-3], table_path.parts[-2]
        identity = {"device": device_name, "model": model_name, "table": table_path.name}
        device = BaseDeviceSKUConfig.create_from_type_string(device_name)
        # A device without any peak rate is decided before the table is read.
        if not device.peak_arithmetic_tflops:
            skipped.append(
                {**identity, "reason": f"device {device.get_type().name} has no peak rates in the device registry"}
            )
            continue
        model = BaseModelConfig.create_from_name(model_name)
        frame = pd.read_csv(table_path, low_memory=False)
        reason = _reason_to_skip(frame, device, model)
        if reason is not None:
            skipped.append({**identity, "reason": reason})
            continue
        pricer = TablePricer(frame, model, device, settings)
        if table_kind == "linear_op":
            for operator, layer_kind in pricer.linear_operators_of_absent_layers().items():
                skipped.append(
                    {
                        **identity,
                        "operator": operator,
                        "reason": f"the model config has no {layer_kind} FFN layer",
                    }
                )
        calls = pd.DataFrame(pricer.calls(table_kind))
        for (operator, tp_size, ep_size), group in calls.groupby(
            ["operator", "tensor_parallel_size", "expert_parallel_size"]
        ):
            summaries.append(
                {
                    **identity,
                    "operator": operator,
                    "tensor_parallel_size": tp_size,
                    "expert_parallel_size": ep_size,
                    **summarize(group),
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
    neutral = RooflineSettings()
    parser.add_argument("--kernel-launch-time-ms", type=float, default=neutral.kernel_launch_time_ms)
    parser.add_argument("--compute-efficiency", type=float, default=neutral.compute_efficiency)
    parser.add_argument("--memory-efficiency", type=float, default=neutral.memory_efficiency)
    arguments = parser.parse_args(argv)
    settings = RooflineSettings(
        kernel_launch_time_ms=arguments.kernel_launch_time_ms,
        compute_efficiency=arguments.compute_efficiency,
        memory_efficiency=arguments.memory_efficiency,
    )

    arguments.output_dir.mkdir(parents=True, exist_ok=False)
    summaries, skipped = compare(arguments.compute_root, settings)
    _write_csv(arguments.output_dir / "summary.csv", SUMMARY_COLUMNS, summaries)
    _write_csv(arguments.output_dir / "skipped.csv", SKIP_COLUMNS, skipped)
    (arguments.output_dir / "run.json").write_text(
        json.dumps(
            {
                "compute_root": str(arguments.compute_root),
                "roofline_settings": asdict(settings),
                "python": platform.python_version(),
                "pandas": pd.__version__,
                "summary_rows": len(summaries),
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
