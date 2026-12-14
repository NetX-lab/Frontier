"""Device idle time between the kernels of a kernel-only forward step.

A kernel-only operator table times each operator's kernels and nothing between
them. kernel_gap.csv (frontier.profiling.other_overhead.kernel_gap) holds, per execution mode
and attention TP size, the mean device idle time before a kernel; a step priced
from kernel-only tables pays it once per kernel it launches. Each kernel-only
operator table records the kernels an operator launches in
``time_stats.<op>.kernel_count``, and a kernel-count model trained beside the
operator's time model prices it.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Sequence

import pandas as pd

from frontier.config import global_vars
from frontier.logger import init_logger
from frontier.profiling.other_overhead.kernel_gap.schema import (
    DSV4_EXECUTION_MODES,
    EXECUTION_MODE_COLUMN,
    EXECUTION_MODES,
    KERNEL_GAP_US_COLUMN,
    TENSOR_PARALLEL_COLUMN,
)
from frontier.provenance.admission import (
    AdmissionPolicy,
    RunAdmissionSnapshot,
    has_admitted_or_present_input,
)
from frontier.types import MeasurementType
from frontier.utils.admitted_io import read_admitted_csv

logger = init_logger(__name__)

KERNEL_COUNT_STAT = "kernel_count"


def kernel_count_column(target_column: str) -> str | None:
    """The kernel-count column of an operator time column ``time_stats.<op>.<stat>``."""
    parts = target_column.split(".")
    if len(parts) != 3 or parts[0] != "time_stats" or parts[2] == KERNEL_COUNT_STAT:
        return None
    return f"time_stats.{parts[1]}.{KERNEL_COUNT_STAT}"


def read_kernel_gap_ms(
    path: str,
    tensor_parallel_size: int,
    *,
    admission_policy: AdmissionPolicy | None = None,
    admission_snapshot: RunAdmissionSnapshot | None = None,
) -> dict[str, float]:
    """Mean device gap before a kernel, in milliseconds, by execution mode, at one attention TP size."""
    return _read_gap_rows_ms(
        path,
        tensor_parallel_size,
        EXECUTION_MODES,
        admission_policy=admission_policy,
        admission_snapshot=admission_snapshot,
    )


def read_dsv4_kernel_gap_ms(
    path: str,
    tensor_parallel_size: int,
    *,
    admission_policy: AdmissionPolicy | None = None,
    admission_snapshot: RunAdmissionSnapshot | None = None,
) -> dict[str, float]:
    """Read all four V4 segment gaps at the target deployment's TP size."""
    return _read_gap_rows_ms(
        path,
        tensor_parallel_size,
        DSV4_EXECUTION_MODES,
        float_precision="round_trip",
        admission_policy=admission_policy,
        admission_snapshot=admission_snapshot,
    )


def _read_gap_rows_ms(
    path: str,
    tensor_parallel_size: int,
    modes: Sequence[str],
    *,
    float_precision: str | None = None,
    admission_policy: AdmissionPolicy | None = None,
    admission_snapshot: RunAdmissionSnapshot | None = None,
) -> dict[str, float]:
    table = read_admitted_csv(
        path,
        policy=admission_policy,
        snapshot=admission_snapshot,
        producer_family="kernel_gap",
        float_precision=float_precision,
    )
    if TENSOR_PARALLEL_COLUMN not in table.columns:
        raise ValueError(f"{path} has no {TENSOR_PARALLEL_COLUMN} column, the TP size each row was measured at")
    table = table[table[TENSOR_PARALLEL_COLUMN] == tensor_parallel_size]
    gaps_ms = {}
    for mode in modes:
        gaps_us = table.loc[table[EXECUTION_MODE_COLUMN] == mode, KERNEL_GAP_US_COLUMN]
        if len(gaps_us) != 1 or not math.isfinite(gaps_us.iloc[0]) or gaps_us.iloc[0] < 0:
            raise ValueError(
                f"{path} needs one finite, non-negative {KERNEL_GAP_US_COLUMN} row for "
                f"{EXECUTION_MODE_COLUMN}={mode} and {TENSOR_PARALLEL_COLUMN}={tensor_parallel_size}"
            )
        gaps_ms[mode] = float(gaps_us.iloc[0]) * 1e-3
    return gaps_ms


def _priced_outside_kernel_counting(replica_config: Any, sys_arch: str) -> str | None:
    """What makes a route price layers outside the per-layer kernel counting, or None."""
    if sys_arch == "pd-af-disaggregation":
        return "PD-AF"
    if replica_config.model_config.get_num_gdn_layers() > 0:
        return "GDN layers"
    if replica_config.speculative_decoding_config.enabled:
        return "speculative decoding"
    return None


def load_kernel_gap_ms(
    config: Any,
    kernel_gap_input_file: str,
    replica_config: Any,
    *,
    sys_arch: str,
    admission_policy: AdmissionPolicy | None = None,
    admission_snapshot: RunAdmissionSnapshot | None = None,
) -> dict[str, float] | None:
    """The kernel gap that prices kernel-only steps, or None when kernel_gap.csv is absent."""
    if config.enable_dummy_mode:
        return None
    policy = (
        admission_policy
        if admission_policy is not None
        else getattr(config, "_admission_policy", None) or getattr(replica_config, "_admission_policy", None)
    )
    snapshot = (
        admission_snapshot
        if admission_snapshot is not None
        else getattr(config, "_admission_snapshot", None) or getattr(replica_config, "_admission_snapshot", None)
    )
    present, _ = has_admitted_or_present_input(
        kernel_gap_input_file,
        policy=policy,
        snapshot=snapshot,
        producer_family="kernel_gap",
    )
    if not present:
        return None
    from frontier.execution_time_predictor.dsv4_measurement import dsv4_measurement_type

    if dsv4_measurement_type(replica_config.model_config) is not None:
        return read_dsv4_kernel_gap_ms(
            kernel_gap_input_file,
            replica_config.attn_tensor_parallel_size,
            admission_policy=policy,
            admission_snapshot=snapshot,
        )
    unsupported = _priced_outside_kernel_counting(replica_config, sys_arch)
    if unsupported is None:
        return read_kernel_gap_ms(
            kernel_gap_input_file,
            replica_config.attn_tensor_parallel_size,
            admission_policy=policy,
            admission_snapshot=snapshot,
        )
    raise ValueError(
        f"{kernel_gap_input_file} prices the gap before every kernel of a kernel-only step, "
        f"which {unsupported} does not support; remove the file to price steps without it."
    )


@dataclass
class LayerKernelCounts:
    """Kernels one layer launches: its attention operators' in total, the others' by operator."""

    attention: float = 0.0
    attention_measurement_type: MeasurementType | None = None
    operators: dict[str, float] = field(default_factory=dict)


class KernelCountTraining:
    """Trains each kernel-only operator time model with a model of the kernels it launches."""

    _kernel_gap_ms: dict[str, float] | None = None
    _kernel_gap_input_file: str = ""

    def _paired_with_kernel_count_model(
        self,
        model: Any,
        model_name: str,
        rows: pd.DataFrame,
        feature_columns: Sequence[str],
        target_column: str,
        train: Callable[[str, pd.DataFrame, list[str], str], Any],
    ) -> Any:
        """Attach the kernel-count model trained on the rows that trained ``model``.

        The count model is attached after ``model`` is cached, so cached time
        models stay the same with and without kernel_gap.csv.
        """
        count_column = kernel_count_column(target_column)
        if (
            self._kernel_gap_ms is None
            or self._active_measurement_type is not MeasurementType.KERNEL_ONLY
            or count_column is None
        ):
            return model
        measured = rows.dropna(subset=[*feature_columns, target_column])
        if count_column not in measured or measured[count_column].isna().any():
            raise ValueError(
                f"{self._kernel_gap_input_file} prices the gap before every kernel of a "
                f"kernel-only step, so every kernel-only row that trains {model_name} needs "
                f"{count_column}."
            )
        count_model = train(f"{model_name}_kernel_count", measured, list(feature_columns), count_column)
        count_model._frontier_operator_name = count_column.split(".")[1]
        model._frontier_kernel_count_model = count_model
        return model


class KernelGapPricing:
    """Adds the device gap before each kernel to the layers of kernel-only steps."""

    _kernel_count_scopes: tuple[LayerKernelCounts, ...] = ()
    _absent_kernel_gap_checked = False

    def _warn_once_without_kernel_gap(self) -> None:
        """Called where a kernel-only step is priced: warn once when kernel_gap.csv is absent.

        A route that cannot use the file gives no warning.
        """
        if self._kernel_gap_ms is not None or self._absent_kernel_gap_checked or self._enable_dummy_mode:
            return
        self._absent_kernel_gap_checked = True
        if _priced_outside_kernel_counting(self._replica_config, global_vars.get_sys_arch()) is None:
            logger.warning(
                "Kernel-gap input file does not exist: %s. Cluster %s prices its kernel-only steps "
                "without the device idle time that this file holds.",
                self._kernel_gap_input_file, self._cluster_type,
            )

    @contextmanager
    def _counting_kernels(self) -> Iterator[LayerKernelCounts]:
        counts = LayerKernelCounts()
        self._kernel_count_scopes = (*self._kernel_count_scopes, counts)
        try:
            yield counts
        finally:
            self._kernel_count_scopes = self._kernel_count_scopes[:-1]

    @contextmanager
    def _counting_launch(self) -> Iterator[None]:
        """Add the kernels of one more launch of the operators looked up in this block.

        Unlike a repeated lookup, such as one KV extract per request, each
        launch runs its kernels again.
        """
        with self._counting_kernels() as launch:
            yield
        if self._kernel_count_scopes:
            operators = self._kernel_count_scopes[-1].operators
            for name, count in launch.operators.items():
                operators[name] = operators.get(name, 0.0) + count

    def _record_kernel_count(
        self,
        model_name: str,
        model: Any,
        feature_key: tuple[float, ...],
        feature_names: Sequence[str],
    ) -> None:
        """Record the kernels of the operator that ``model`` prices at ``feature_key``.

        An operator looked up twice in one layer launches its kernels once, so
        a later lookup replaces the earlier count.
        """
        count_model = getattr(model, "_frontier_kernel_count_model", None)
        if not self._kernel_count_scopes or count_model is None:
            return
        count = self._operator_costs.kernel_count(model_name, count_model, feature_key, feature_names)
        self._kernel_count_scopes[-1].operators[count_model._frontier_operator_name] = count

    def _record_attention_kernels(
        self, kernel_count: float, measurement_type: MeasurementType | None = None,
    ) -> None:
        if self._kernel_count_scopes:
            self._kernel_count_scopes[-1].attention = kernel_count
            self._kernel_count_scopes[-1].attention_measurement_type = measurement_type

    def _predict_layer_with_kernel_gap(self, predict_layer: Callable[..., Any], *args, **kwargs) -> Any:
        """Predict one layer; on a kernel-only step, add the gap before each of its kernels."""
        if self._kernel_gap_ms is None:
            layer = predict_layer(*args, **kwargs)
            if self._active_measurement_type is MeasurementType.KERNEL_ONLY:
                self._warn_once_without_kernel_gap()
            return layer
        with self._counting_kernels() as counts:
            layer = predict_layer(*args, **kwargs)
        if layer.attention_family_id == "deepseek_v4_attention":
            from frontier.execution_time_predictor.dsv4_runtime import add_dsv4_operator_gaps

            add_dsv4_operator_gaps(self, layer, args[0])
            return layer
        attention_type = counts.attention_measurement_type
        attention_count = (
            0.0 if attention_type in (MeasurementType.CUDA_EVENT, MeasurementType.DEVICE_EVENT)
            else counts.attention
        )
        if self._active_measurement_type is MeasurementType.KERNEL_ONLY:
            # An eager step's device stream runs eager launches; a graph step replays a CUDA graph.
            execution_mode = (
                "eager" if self._is_event_measurement_type(self._step_measurement_type) else "cuda_graph"
            )
            layer.add_kernel_gap(self._kernel_gap_ms[execution_mode], attention_count, counts.operators)
        elif attention_type is MeasurementType.KERNEL_ONLY:
            layer.add_kernel_gap(self._kernel_gap_ms["eager"], attention_count, {})
        return layer
