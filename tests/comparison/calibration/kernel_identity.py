"""Compare attributed serving and profiler kernel observations.

The comparison core consumes a deliberately small, versioned JSON format rather
than raw Chrome traces.  A document has this shape::

    {
      "schema": "frontier.kernel_identity_observations.v1",
      "vllm_version": "v0.28.0",
      "collector": "serving" | "profiler",
      "observations": [
        {
          "model": "llama3.1-8b",
          "layout": {"tp": 1, "ep": 1},
          "rank": 0,
          "execution_form": "FULL_GRAPH_DECODE",
          "step_kind": "decode",
          "shape": {"bucket": "decode_b1_t1"},
          "family": "attention",
          "operator": "attention",
          "priced_scope": "attention_decode",
          "layer": 0,
          "kernel": {"name": "native_attention", "launch_count": 1},
          "ownership": {
            "status": "proven",
            "source": "capture_record",
            "capture_record_id": "capture-0",
            "clone_node_id": 1010
          },
          "evidence": {
            "trace_file": {"path": "serving.trace.json.gz", "sha256": "..."},
            "capture_record": {"path": "capture.json", "sha256": "..."},
            "event_ids": ["kernel-17"]
          }
        }
      ]
    }

``operator`` and ``priced_scope`` may be arrays for a fused scope.  A fused
scope is kept as one ownership record and is never silently assigned to one of
its component scopes.  ``layer`` may be null only for an unowned observation.
The explicit ``ownership.status=proven`` marker is required for a PASS.  Graph
observations additionally require capture-record and clone-node evidence;
eager observations require CPU annotation evidence.

The normalized JSON loader is final for this CPU gate.  A raw Chrome-trace
adapter is intentionally not frozen here: graph replay requires the capture
record and clone mapping that a trace alone does not contain.  Future adapters
should emit this format and preserve ``ownership`` and ``evidence`` rather than
inferring a layer from repeated kernel names.

Command-line usage::

    PYTHONPATH=$PWD python tests/comparison/calibration/kernel_identity.py \
        --serving-observations serving.json \
        --profiler-observations profiler.json \
        --output kernel_identity.json

The process exits 0 for PASS, 1 for FAIL, and 2 for UNVERIFIED.  A JSON result
is written for every valid comparison, including a failing or unverified one.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

OBSERVATION_SCHEMA = "frontier.kernel_identity_observations.v1"
RESULT_SCHEMA = "frontier.kernel_identity_comparison.v1"

PASS = "PASS"
FAIL = "FAIL"
UNVERIFIED = "UNVERIFIED"
STATUSES = (PASS, FAIL, UNVERIFIED)

FAMILIES = ("linear_op", "attention", "moe")
EXECUTION_FORMS = (
    "FULL_GRAPH_DECODE",
    "PIECEWISE_GRAPH_MIXED",
    "PIECEWISE_GRAPH_PREFILL",
    "EAGER",
)
STEP_KINDS = ("prefill", "mixed", "decode")
KERNEL_KINDS = ("compute", "elementwise", "copy", "collective", "other")
OWNERSHIP_STATUSES = ("proven", "missing", "ambiguous")

FAILURE_OPTIONS = (
    "profile through the same compiled path",
    "price those operators from serving-side measurements",
)

_EXECUTION_FORM_ALIASES = {
    "FULL": "FULL_GRAPH_DECODE",
    "FULL_DECODE": "FULL_GRAPH_DECODE",
    "FULL_GRAPH_DECODE": "FULL_GRAPH_DECODE",
    "full": "FULL_GRAPH_DECODE",
    "full_decode": "FULL_GRAPH_DECODE",
    "full_graph_decode": "FULL_GRAPH_DECODE",
    "PIECEWISE": "PIECEWISE_GRAPH_MIXED",
    "PIECEWISE_MIXED": "PIECEWISE_GRAPH_MIXED",
    "PIECEWISE_GRAPH_MIXED": "PIECEWISE_GRAPH_MIXED",
    "piecewise": "PIECEWISE_GRAPH_MIXED",
    "piecewise_mixed": "PIECEWISE_GRAPH_MIXED",
    "piecewise_graph_mixed": "PIECEWISE_GRAPH_MIXED",
    "PIECEWISE_PREFILL": "PIECEWISE_GRAPH_PREFILL",
    "PIECEWISE_GRAPH_PREFILL": "PIECEWISE_GRAPH_PREFILL",
    "piecewise_prefill": "PIECEWISE_GRAPH_PREFILL",
    "piecewise_graph_prefill": "PIECEWISE_GRAPH_PREFILL",
    "NONE": "EAGER",
    "EAGER": "EAGER",
    "eager": "EAGER",
}
_STEP_KIND_ALIASES = {
    "prefill": "prefill",
    "context": "prefill",
    "mixed": "mixed",
    "decode": "decode",
    "generation": "decode",
}
_FAMILY_ALIASES = {
    "linear": "linear_op",
    "linear_op": "linear_op",
    "linear-op": "linear_op",
    "attention": "attention",
    "moe": "moe",
}
_AUXILIARY_KIND_ALIASES = {
    "auxiliary": "elementwise",
    "elementwise": "elementwise",
    "pointwise": "elementwise",
    "copy": "copy",
    "memcpy": "copy",
    "memset": "copy",
}
_AUXILIARY_NAME_PATTERNS = (
    re.compile(r"(?:^|[_:])copy(?:_|$)", re.IGNORECASE),
    re.compile(r"(?:^|[_:])memcpy(?:_|$)", re.IGNORECASE),
    re.compile(r"(?:^|[_:])memset(?:_|$)", re.IGNORECASE),
    re.compile(r"(?:^|[_:])elementwise(?:_|$)", re.IGNORECASE),
    re.compile(r"(?:^|[_:])pointwise(?:_|$)", re.IGNORECASE),
    re.compile(r"(?:^|_)triton_poi_fused(?:_|$)", re.IGNORECASE),
)
_STANDALONE_NAMES = frozenset({"standalone", "standalone_flashinfer", "flashinfer_standalone"})


class ObservationError(ValueError):
    """Raised when an input is not a normalized observation document."""


@dataclass(frozen=True, order=True)
class ContextKey:
    """The dimensions shared by all observations in one comparison bucket."""

    model: str
    tp: int
    ep: int
    rank: int
    execution_form: str
    step_kind: str
    shape_bucket: str
    shape_signature: str
    family: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "layout": {"tp": self.tp, "ep": self.ep},
            "rank": self.rank,
            "execution_form": self.execution_form,
            "step_kind": self.step_kind,
            "shape": {"bucket": self.shape_bucket},
            "family": self.family,
        }


@dataclass(frozen=True)
class OwnerKey:
    """An explicitly attributed priced scope at one layer."""

    operator: tuple[str, ...]
    priced_scope: tuple[str, ...]
    layer: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "operator": _display_values(self.operator),
            "priced_scope": _display_values(self.priced_scope),
            "layer": self.layer,
        }


@dataclass(frozen=True)
class Observation:
    """One normalized kernel observation with its ownership and evidence."""

    model: str
    tp: int
    ep: int
    rank: int
    execution_form: str
    step_kind: str
    shape_bucket: str
    shape: Mapping[str, Any]
    family: str
    operator: tuple[str, ...] | None
    priced_scope: tuple[str, ...] | None
    layer: int | None
    kernel_name: str
    launch_count: int
    kernel_kind: str
    ownership_status: str
    ownership_source: str | None
    ownership: Mapping[str, Any]
    evidence: Mapping[str, Any]
    runner: str | None
    backend: str | None
    vllm_version: str
    ownership_reason: str | None = None
    inadmissible_reason: str | None = None

    @property
    def context(self) -> ContextKey:
        return ContextKey(
            self.model,
            self.tp,
            self.ep,
            self.rank,
            self.execution_form,
            self.step_kind,
            self.shape_bucket,
            _shape_signature(self.shape),
            self.family,
        )

    @property
    def owner_key(self) -> OwnerKey | None:
        if not self.owner_proven:
            return None
        assert self.operator is not None and self.priced_scope is not None and self.layer is not None
        return OwnerKey(self.operator, self.priced_scope, self.layer)

    @property
    def owner_proven(self) -> bool:
        return self.ownership_status == "proven"

    @property
    def auxiliary(self) -> bool:
        return self.kernel_kind in {"elementwise", "copy"}

    def index(self, owner_key: OwnerKey | None = None) -> dict[str, Any]:
        owner_key = self.owner_key if owner_key is None else owner_key
        index = self.context.as_dict()
        index["shape"] = dict(self.shape)
        if owner_key is None:
            index.update(operator=None, priced_scope=None, layer=None)
        else:
            index.update(owner_key.as_dict())
        return index

    def evidence_record(self) -> dict[str, Any]:
        return {
            "trace": dict(self.evidence),
            "ownership": dict(self.ownership),
        }

    @classmethod
    def from_mapping(
        cls,
        row: Mapping[str, Any],
        *,
        envelope_version: str = "v0.28.0",
    ) -> "Observation":
        if not isinstance(row, Mapping):
            raise ObservationError(f"Observation must be an object, got {type(row).__name__}")

        model = _required_string(row, "model")
        layout = row.get("layout", {})
        if not isinstance(layout, Mapping):
            raise ObservationError(f"{model}: layout must be an object")
        tp = _positive_int(layout.get("tp", row.get("tp")), "layout.tp", model)
        ep = _positive_int(layout.get("ep", row.get("ep", 1)), "layout.ep", model)
        rank = _nonnegative_int(row.get("rank"), "rank", model)

        execution_form = _canonical(
            row.get("execution_form"), _EXECUTION_FORM_ALIASES, "execution_form", model
        )
        step_kind = _canonical(row.get("step_kind"), _STEP_KIND_ALIASES, "step_kind", model)

        shape_value = row.get("shape")
        if shape_value is None:
            shape_bucket = _required_string(row, "shape_bucket")
            shape = {"bucket": shape_bucket}
        elif isinstance(shape_value, Mapping):
            shape = _copy_json(shape_value)
            shape_bucket = shape.get("bucket", row.get("shape_bucket"))
            shape_bucket = _required_string({"shape_bucket": shape_bucket}, "shape_bucket")
            shape["bucket"] = shape_bucket
        else:
            raise ObservationError(f"{model}: shape must be an object")

        family = _canonical(row.get("family", row.get("operator_family")), _FAMILY_ALIASES, "family", model)
        operator = _string_values(row.get("operator", row.get("owning_operator")), "operator", model)
        priced_scope = _string_values(row.get("priced_scope"), "priced_scope", model)
        layer_value = row.get("layer")
        if layer_value is not None:
            layer = _nonnegative_int(layer_value, "layer", model)
        else:
            layer = None

        kernel = row.get("kernel")
        if isinstance(kernel, Mapping):
            kernel_name = kernel.get("name", row.get("kernel_name"))
            launch_count = kernel.get("launch_count", row.get("launch_count"))
            kernel_kind = kernel.get("kind", row.get("kernel_kind"))
        else:
            if kernel is not None and not isinstance(kernel, str):
                raise ObservationError(f"{model}: kernel must be a string or object")
            kernel_name = row.get("kernel_name", kernel)
            launch_count = row.get("launch_count")
            kernel_kind = row.get("kernel_kind")
        kernel_name = _required_string({"kernel_name": kernel_name}, "kernel_name")
        launch_count = _positive_int(launch_count, "launch_count", model)
        kernel_kind = _canonical_kernel_kind(kernel_kind, kernel_name)

        ownership = row.get("ownership", row.get("owner_evidence", {}))
        if ownership is None:
            ownership = {}
        if not isinstance(ownership, Mapping):
            raise ObservationError(f"{model}: ownership must be an object")
        ownership = _copy_json(ownership)
        ownership_source = _optional_string(
            ownership.get("source", ownership.get("evidence_source")), "ownership.source", model
        )
        ownership_status = _ownership_status(ownership)
        ownership_reason = None
        if ownership_status == "proven":
            ownership_reason = _proven_ownership_problem(
                execution_form=execution_form,
                operator=operator,
                priced_scope=priced_scope,
                layer=layer,
                ownership=ownership,
            )
            if ownership_reason is not None:
                ownership_status = "missing"
        elif ownership_status == "ambiguous":
            ownership_reason = "ownership is explicitly ambiguous"
        else:
            ownership_reason = "ownership evidence is missing or is not marked proven"

        evidence = row.get("evidence", {})
        if evidence is None:
            evidence = {}
        if not isinstance(evidence, Mapping):
            raise ObservationError(f"{model}: evidence must be an object")
        evidence = _copy_json(evidence)
        if ownership_status == "proven":
            evidence_reason = _evidence_problem(execution_form, evidence)
            if evidence_reason is not None:
                ownership_status = "missing"
                ownership_reason = evidence_reason

        provenance = row.get("provenance", {})
        if provenance is None:
            provenance = {}
        if not isinstance(provenance, Mapping):
            raise ObservationError(f"{model}: provenance must be an object")
        runner = _optional_string(
            row.get("runner", row.get("execution_mode", provenance.get("runner", provenance.get("execution_mode")))),
            "runner",
            model,
        )
        backend = _optional_string(
            row.get("backend", row.get("attention_backend", provenance.get("backend"))),
            "backend",
            model,
        )
        version = _optional_string(row.get("vllm_version", envelope_version), "vllm_version", model)
        assert version is not None

        inadmissible_reason = _standalone_flashinfer_reason(
            version=version,
            family=family,
            runner=runner,
            backend=backend,
            kernel_name=kernel_name,
        )
        return cls(
            model=model,
            tp=tp,
            ep=ep,
            rank=rank,
            execution_form=execution_form,
            step_kind=step_kind,
            shape_bucket=shape_bucket,
            shape=shape,
            family=family,
            operator=operator,
            priced_scope=priced_scope,
            layer=layer,
            kernel_name=kernel_name,
            launch_count=launch_count,
            kernel_kind=kernel_kind,
            ownership_status=ownership_status,
            ownership_source=ownership_source,
            ownership=ownership,
            evidence=evidence,
            runner=runner,
            backend=backend,
            vllm_version=version,
            ownership_reason=ownership_reason,
            inadmissible_reason=inadmissible_reason,
        )


@dataclass(frozen=True)
class ObservationDocument:
    """The versioned input envelope consumed by the comparison core."""

    collector: str | None
    vllm_version: str
    observations: tuple[Observation, ...]
    metadata: Mapping[str, Any]


def _copy_json(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True))


def _shape_signature(shape: Mapping[str, Any]) -> str:
    return json.dumps(shape, sort_keys=True, separators=(",", ":"))


def _required_string(row: Mapping[str, Any], field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ObservationError(f"Observation field {field!r} must be a non-empty string")
    return value.strip()


def _optional_string(value: Any, field: str, model: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ObservationError(f"{model}: {field} must be a non-empty string when present")
    return value.strip()


def _positive_int(value: Any, field: str, model: str) -> int:
    if type(value) is not int or value <= 0:
        raise ObservationError(f"{model}: {field} must be a positive integer")
    return value


def _nonnegative_int(value: Any, field: str, model: str) -> int:
    if type(value) is not int or value < 0:
        raise ObservationError(f"{model}: {field} must be a non-negative integer")
    return value


def _canonical(value: Any, aliases: Mapping[str, str], field: str, model: str) -> str:
    if not isinstance(value, str) or value.strip() not in aliases:
        allowed = ", ".join(sorted(set(aliases.values())))
        raise ObservationError(f"{model}: {field} must be one of {allowed}")
    return aliases[value.strip()]


def _string_values(value: Any, field: str, model: str) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        values = (value.strip(),)
    elif isinstance(value, (list, tuple)):
        values = tuple(item.strip() if isinstance(item, str) else "" for item in value)
    else:
        raise ObservationError(f"{model}: {field} must be a string or a list of strings")
    if not values or any(not value for value in values) or len(set(values)) != len(values):
        raise ObservationError(f"{model}: {field} must contain one or more distinct non-empty strings")
    return values


def _canonical_kernel_kind(value: Any, name: str) -> str:
    if value is not None:
        if not isinstance(value, str):
            raise ObservationError(f"Kernel {name!r}: kernel kind must be a string")
        value = _AUXILIARY_KIND_ALIASES.get(value.strip().lower(), value.strip().lower())
        if value not in KERNEL_KINDS:
            raise ObservationError(f"Kernel {name!r}: kernel kind must be one of {KERNEL_KINDS}")
        return value
    for pattern in _AUXILIARY_NAME_PATTERNS:
        if pattern.search(name):
            if "copy" in name.lower() or "memcpy" in name.lower() or "memset" in name.lower():
                return "copy"
            return "elementwise"
    return "compute"


def _ownership_status(ownership: Mapping[str, Any]) -> str:
    status = ownership.get("status")
    if ownership.get("ambiguous") is True or status == "ambiguous":
        return "ambiguous"
    if ownership.get("proven") is True or status == "proven":
        return "proven"
    return "missing"


def _proven_ownership_problem(
    *,
    execution_form: str,
    operator: tuple[str, ...] | None,
    priced_scope: tuple[str, ...] | None,
    layer: int | None,
    ownership: Mapping[str, Any],
) -> str | None:
    if operator is None:
        return "proven ownership has no owning operator"
    if priced_scope is None:
        return "proven ownership has no priced scope"
    if layer is None:
        return "proven ownership has no layer"
    if not ownership.get("source"):
        return "proven ownership has no evidence source"
    if execution_form != "EAGER":
        source = str(ownership.get("source"))
        capture_id = ownership.get("capture_record_id", ownership.get("capture_id"))
        clone_id = ownership.get(
            "clone_node_id",
            ownership.get("graph_node_id", ownership.get("node_id")),
        )
        if source != "capture_record":
            return "graph ownership must cite a capture_record source"
        if capture_id in (None, ""):
            return "graph ownership has no capture record id"
        if clone_id in (None, ""):
            return "graph ownership has no clone node id"
    else:
        source = str(ownership.get("source"))
        annotation = ownership.get("annotation_id", ownership.get("annotation", ownership.get("event_id")))
        if source not in {"cpu_annotation", "record_function"}:
            return "eager ownership must cite a CPU annotation source"
        if annotation in (None, ""):
            return "eager ownership has no annotation id"
    return None


def _evidence_problem(execution_form: str, evidence: Mapping[str, Any]) -> str | None:
    trace_file = evidence.get("trace_file")
    if not isinstance(trace_file, Mapping) or not trace_file.get("sha256"):
        return "proven ownership has no trace file hash"
    event_ids = evidence.get("event_ids")
    if not isinstance(event_ids, list) or not event_ids:
        return "proven ownership has no event ids"
    if execution_form != "EAGER":
        capture_record = evidence.get("capture_record")
        if not isinstance(capture_record, Mapping) or not capture_record.get("sha256"):
            return "graph ownership has no capture record hash"
    return None


def _standalone_flashinfer_reason(
    *,
    version: str,
    family: str,
    runner: str | None,
    backend: str | None,
    kernel_name: str,
) -> str | None:
    if version != "v0.28.0" or family != "attention":
        return None
    runner_name = "" if runner is None else runner.lower()
    backend_name = "" if backend is None else backend.lower()
    kernel_name_lower = kernel_name.lower()
    if (
        (runner_name in _STANDALONE_NAMES or "standalone" in runner_name)
        and "flashinfer" in (backend_name + kernel_name_lower)
    ):
        return "standalone FlashInfer attention is not the native v0.28.0 serving path"
    return None


def _display_values(values: tuple[str, ...] | None) -> str | list[str] | None:
    if values is None:
        return None
    if len(values) == 1:
        return values[0]
    return list(values)


def _read_json(path: Path) -> Any:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def load_observation_document(path: str | Path) -> ObservationDocument:
    """Load and validate one normalized observation document."""

    path = Path(path)
    payload = _read_json(path)
    if isinstance(payload, list):
        payload = {"observations": payload}
    if not isinstance(payload, Mapping):
        raise ObservationError(f"{path}: document must be an object")
    schema = payload.get("schema", OBSERVATION_SCHEMA)
    if schema != OBSERVATION_SCHEMA:
        raise ObservationError(f"{path}: expected schema {OBSERVATION_SCHEMA!r}, got {schema!r}")
    rows = payload.get("observations")
    if not isinstance(rows, list):
        raise ObservationError(f"{path}: observations must be a list")
    version = payload.get("vllm_version", "v0.28.0")
    if not isinstance(version, str) or not version.strip():
        raise ObservationError(f"{path}: vllm_version must be a non-empty string")
    collector = payload.get("collector")
    if collector is not None and collector not in {"serving", "profiler"}:
        raise ObservationError(f"{path}: collector must be 'serving' or 'profiler'")
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ObservationError(f"{path}: metadata must be an object")
    observations = tuple(
        Observation.from_mapping(row, envelope_version=version.strip()) for row in rows
    )
    return ObservationDocument(collector, version.strip(), observations, _copy_json(metadata))


def _ensure_documents(
    serving: ObservationDocument | Iterable[Observation],
    profiler: ObservationDocument | Iterable[Observation],
) -> tuple[ObservationDocument, ObservationDocument]:
    def document(value: ObservationDocument | Iterable[Observation], collector: str) -> ObservationDocument:
        if isinstance(value, ObservationDocument):
            return value
        rows = tuple(value)
        if not all(isinstance(row, Observation) for row in rows):
            raise TypeError("compare_observations expects ObservationDocument or iterable[Observation]")
        versions = {row.vllm_version for row in rows}
        version = next(iter(versions), "v0.28.0")
        if len(versions) > 1:
            raise ObservationError(f"{collector}: observations contain multiple vLLM versions")
        return ObservationDocument(collector, version, rows, {})

    return document(serving, "serving"), document(profiler, "profiler")


def _group_rows(rows: Iterable[Observation]) -> dict[ContextKey, list[Observation]]:
    grouped: dict[ContextKey, list[Observation]] = defaultdict(list)
    for row in rows:
        grouped[row.context].append(row)
    return dict(grouped)


def _owner_groups(rows: Iterable[Observation]) -> dict[OwnerKey | None, list[Observation]]:
    grouped: dict[OwnerKey | None, list[Observation]] = defaultdict(list)
    for row in rows:
        grouped[row.owner_key].append(row)
    return dict(grouped)


def _kernel_counts(rows: Iterable[Observation]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in rows:
        counts[row.kernel_name] += row.launch_count
    return counts


def _kernel_kinds(rows: Iterable[Observation]) -> dict[str, set[str]]:
    kinds: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        kinds[row.kernel_name].add(row.kernel_kind)
    return dict(kinds)


def _ownership_summary(rows: Iterable[Observation]) -> dict[str, Any]:
    rows = list(rows)
    counts = Counter(row.ownership_status for row in rows)
    reasons = sorted({row.ownership_reason for row in rows if row.ownership_reason})
    return {
        "status_counts": {status: counts.get(status, 0) for status in OWNERSHIP_STATUSES},
        "complete": bool(rows) and all(row.owner_proven for row in rows),
        "reasons": reasons,
    }


def _difference(
    *,
    side: str,
    kernel: str,
    serving_count: int,
    profiler_count: int,
    rows: Sequence[Observation],
    owner_key: OwnerKey | None,
) -> dict[str, Any]:
    delta = profiler_count - serving_count
    if side == "serving":
        delta = serving_count - profiler_count
    kind_values = sorted({row.kernel_kind for row in rows if row.kernel_name == kernel})
    return {
        "side": side,
        "kernel": kernel,
        "kind": kind_values[0] if len(kind_values) == 1 else kind_values,
        "serving_launch_count": serving_count,
        "profiler_launch_count": profiler_count,
        "delta": delta,
        "owner": None if owner_key is None else owner_key.as_dict(),
    }


def _owner_operator_values(owner: Any) -> tuple[str, ...]:
    if not isinstance(owner, Mapping):
        return ()
    value = owner.get("operator")
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list):
        return tuple(item for item in value if isinstance(item, str))
    return ()


def _classify_differences(
    serving_rows: Sequence[Observation],
    profiler_rows: Sequence[Observation],
    owner_key: OwnerKey | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    serving_counts = _kernel_counts(serving_rows)
    profiler_counts = _kernel_counts(profiler_rows)
    serving_kinds = _kernel_kinds(serving_rows)
    profiler_kinds = _kernel_kinds(profiler_rows)
    path: list[dict[str, Any]] = []
    auxiliary: list[dict[str, Any]] = []
    for kernel in sorted(set(serving_counts) | set(profiler_counts)):
        serving_count = serving_counts.get(kernel, 0)
        profiler_count = profiler_counts.get(kernel, 0)
        if serving_count == profiler_count:
            continue
        kinds = serving_kinds.get(kernel, set()) | profiler_kinds.get(kernel, set())
        side = "serving" if serving_count > profiler_count else "profiler"
        difference = _difference(
            side=side,
            kernel=kernel,
            serving_count=serving_count,
            profiler_count=profiler_count,
            rows=tuple(serving_rows) + tuple(profiler_rows),
            owner_key=owner_key,
        )
        if kinds & {"elementwise", "copy"}:
            auxiliary.append(difference)
        else:
            path.append(difference)
    return path, auxiliary


def _scope_difference(
    serving_rows: Sequence[Observation],
    profiler_rows: Sequence[Observation],
) -> dict[str, Any] | None:
    serving_key = next((row.owner_key for row in serving_rows if row.owner_key is not None), None)
    profiler_key = next((row.owner_key for row in profiler_rows if row.owner_key is not None), None)
    if serving_key == profiler_key:
        return None
    if serving_key is None and profiler_key is None:
        return None
    return {
        "serving_owner": None if serving_key is None else serving_key.as_dict(),
        "profiler_owner": None if profiler_key is None else profiler_key.as_dict(),
        "reason": "the same kernel observations have different priced-scope ownership",
    }


def _entry_status(
    *,
    path_difference: Sequence[Mapping[str, Any]],
    auxiliary_drift: Sequence[Mapping[str, Any]],
    scope_difference: Sequence[Mapping[str, Any]],
    serving_rows: Sequence[Observation],
    profiler_rows: Sequence[Observation],
    inadmissible: Sequence[str],
) -> str:
    if inadmissible or path_difference or auxiliary_drift or scope_difference:
        return FAIL
    if not serving_rows or not profiler_rows:
        return FAIL
    if not all(row.owner_proven for row in (*serving_rows, *profiler_rows)):
        return UNVERIFIED
    return PASS


def _entry(
    *,
    context: ContextKey,
    owner_key: OwnerKey | None,
    serving_rows: Sequence[Observation],
    profiler_rows: Sequence[Observation],
) -> dict[str, Any]:
    path_difference, auxiliary_drift = _classify_differences(
        serving_rows, profiler_rows, owner_key
    )
    scope = _scope_difference(serving_rows, profiler_rows)
    scope_difference = [] if scope is None else [scope]
    inadmissible = sorted({
        row.inadmissible_reason
        for row in (*serving_rows, *profiler_rows)
        if row.inadmissible_reason
    })
    if inadmissible:
        for reason in inadmissible:
            path_difference.append({
                "side": "profiler",
                "kernel": None,
                "kind": "inadmissible_observation",
                "serving_launch_count": None,
                "profiler_launch_count": None,
                "delta": None,
                "owner": None if owner_key is None else owner_key.as_dict(),
                "reason": reason,
            })
    status = _entry_status(
        path_difference=path_difference,
        auxiliary_drift=auxiliary_drift,
        scope_difference=scope_difference,
        serving_rows=serving_rows,
        profiler_rows=profiler_rows,
        inadmissible=inadmissible,
    )
    rows = tuple(serving_rows) + tuple(profiler_rows)
    evidence = {
        "serving": [row.evidence_record() for row in serving_rows],
        "profiler": [row.evidence_record() for row in profiler_rows],
    }
    ownership = {
        "serving": _ownership_summary(serving_rows),
        "profiler": _ownership_summary(profiler_rows),
    }
    return {
        "index": (rows[0].index(owner_key) if rows else context.as_dict()),
        "status": status,
        "path_difference": path_difference,
        "auxiliary_drift": auxiliary_drift,
        "scope_difference": scope_difference,
        "differing_kernels": path_difference + auxiliary_drift,
        "ownership": ownership,
        "inadmissible_observations": inadmissible,
        "evidence": evidence,
        "observation_count": {
            "serving": len(serving_rows),
            "profiler": len(profiler_rows),
        },
        "launch_count": {
            "serving": sum(row.launch_count for row in serving_rows),
            "profiler": sum(row.launch_count for row in profiler_rows),
        },
        "kernel_counts": {
            "serving": dict(sorted(_kernel_counts(serving_rows).items())),
            "profiler": dict(sorted(_kernel_counts(profiler_rows).items())),
        },
        "differing_operators": _differing_operators(
            path_difference,
            auxiliary_drift,
            scope_difference,
        ),
        "failure_options": list(FAILURE_OPTIONS) if status == FAIL else [],
    }


def _differing_operators(
    path_difference: Sequence[Mapping[str, Any]],
    auxiliary_drift: Sequence[Mapping[str, Any]],
    scope_difference: Sequence[Mapping[str, Any]],
) -> list[str]:
    operators: set[str] = set()
    for difference in (*path_difference, *auxiliary_drift):
        operators.update(_owner_operator_values(difference.get("owner")))
    for scope in scope_difference:
        for key in ("serving_owner", "profiler_owner"):
            operators.update(_owner_operator_values(scope.get(key)))
        for key in ("serving_owners", "profiler_owners"):
            owners = scope.get(key)
            if isinstance(owners, list):
                for owner in owners:
                    operators.update(_owner_operator_values(owner))
    return sorted(operators)


def _scope_keys(rows: Iterable[Observation]) -> set[OwnerKey | None]:
    return set(_owner_groups(rows))


def _context_entry(
    *,
    context: ContextKey,
    serving_rows: Sequence[Observation],
    profiler_rows: Sequence[Observation],
    owner_key: OwnerKey | None,
) -> dict[str, Any]:
    entry = _entry(
        context=context,
        owner_key=owner_key,
        serving_rows=serving_rows,
        profiler_rows=profiler_rows,
    )
    entry["index"]["shape"] = {
        "bucket": context.shape_bucket,
        **({key: value for key, value in (serving_rows[0].shape if serving_rows else profiler_rows[0].shape).items()
            if key != "bucket"}),
    }
    return entry


def _compare_context(
    context: ContextKey,
    serving_rows: Sequence[Observation],
    profiler_rows: Sequence[Observation],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    complete_ownership = (
        bool(serving_rows)
        and bool(profiler_rows)
        and all(row.owner_proven for row in (*serving_rows, *profiler_rows))
    )

    # A graph trace without a capture record, or an eager trace without its
    # annotation, cannot be compared by owner.  Compare the step multiset only
    # in that case.  This makes an exact unowned match UNVERIFIED while still
    # allowing a real path or auxiliary difference to FAIL.
    if not complete_ownership:
        broad_path, broad_auxiliary = _classify_differences(
            serving_rows, profiler_rows, None
        )
        entry = _context_entry(
            context=context,
            serving_rows=serving_rows,
            profiler_rows=profiler_rows,
            owner_key=None,
        )
        if broad_path or broad_auxiliary:
            entry["context_difference"] = {
                "path_difference": broad_path,
                "auxiliary_drift": broad_auxiliary,
            }
            entry["path_difference"] = broad_path
            entry["auxiliary_drift"] = broad_auxiliary
            entry["differing_kernels"] = broad_path + broad_auxiliary
            entry["status"] = FAIL
            entry["failure_options"] = list(FAILURE_OPTIONS)
        group = {
            "index": context.as_dict(),
            "status": entry["status"],
            "entry_ids": [0],
            "priced_scopes": [entry["index"].get("priced_scope")],
            "execution_form": context.execution_form,
            "family": context.family,
            "shape_bucket": context.shape_bucket,
            "step_kind": context.step_kind,
        }
        return [entry], group

    serving_groups = _owner_groups(serving_rows)
    profiler_groups = _owner_groups(profiler_rows)
    owner_keys = sorted(set(serving_groups) | set(profiler_groups), key=_owner_sort_key)
    entries: list[dict[str, Any]] = []
    for owner_key in owner_keys:
        left = tuple(serving_groups.get(owner_key, ()))
        right = tuple(profiler_groups.get(owner_key, ()))
        entries.append(_context_entry(
            context=context,
            serving_rows=left,
            profiler_rows=right,
            owner_key=owner_key,
        ))

    # When both sides have complete ownership, an identical whole-step kernel
    # multiset with different owner keys is a scope difference.  This catches a
    # fused scope that was incorrectly split or assigned to one operator.
    if complete_ownership and set(serving_groups) != set(profiler_groups):
        serving_counts = _kernel_counts(serving_rows)
        profiler_counts = _kernel_counts(profiler_rows)
        if serving_counts == profiler_counts:
            scope = {
                "serving_owners": [key.as_dict() for key in sorted(serving_groups, key=_owner_sort_key) if key],
                "profiler_owners": [key.as_dict() for key in sorted(profiler_groups, key=_owner_sort_key) if key],
                "reason": "kernel path matches but priced-scope ownership differs",
            }
            if entries:
                entries[0]["scope_difference"].append(scope)
                entries[0]["status"] = FAIL
                entries[0]["differing_kernels"] = entries[0]["path_difference"] + entries[0]["auxiliary_drift"]

    # Add context-wide residuals to the first entry. Per-owner entries already
    # expose per-layer launch-count differences; this record preserves the
    # complete step-level view for adapters that cannot prove ownership.
    group_status = _combine_status(entry["status"] for entry in entries)
    group = {
        "index": context.as_dict(),
        "status": group_status,
        "entry_ids": list(range(len(entries))),
        "priced_scopes": sorted({
            json.dumps(entry["index"].get("priced_scope"), sort_keys=True)
            for entry in entries
        }),
        "execution_form": context.execution_form,
        "family": context.family,
        "shape_bucket": context.shape_bucket,
        "step_kind": context.step_kind,
    }
    return entries, group


def _owner_sort_key(owner: OwnerKey | None) -> tuple[Any, ...]:
    if owner is None:
        return (1, (), (), -1)
    return (0, owner.operator, owner.priced_scope, owner.layer)


def _combine_status(statuses: Iterable[str]) -> str:
    statuses = list(statuses)
    if not statuses:
        return UNVERIFIED
    if FAIL in statuses:
        return FAIL
    if UNVERIFIED in statuses:
        return UNVERIFIED
    return PASS


def compare_observations(
    serving: ObservationDocument | Iterable[Observation],
    profiler: ObservationDocument | Iterable[Observation],
) -> dict[str, Any]:
    """Compare serving and profiler observations and return a JSON result."""

    serving_doc, profiler_doc = _ensure_documents(serving, profiler)
    input_issues: list[str] = []
    if serving_doc.vllm_version != profiler_doc.vllm_version:
        input_issues.append(
            f"vLLM version differs: serving={serving_doc.vllm_version}, profiler={profiler_doc.vllm_version}"
        )
    serving_contexts = _group_rows(serving_doc.observations)
    profiler_contexts = _group_rows(profiler_doc.observations)
    contexts = sorted(set(serving_contexts) | set(profiler_contexts))
    entries: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    for context in contexts:
        context_entries, group = _compare_context(
            context,
            tuple(serving_contexts.get(context, ())),
            tuple(profiler_contexts.get(context, ())),
        )
        offset = len(entries)
        for entry in context_entries:
            entry["entry_id"] = offset
            offset += 1
        group["entry_ids"] = list(range(len(entries), len(entries) + len(context_entries)))
        entries.extend(context_entries)
        groups.append(group)

    status = _combine_status(group["status"] for group in groups)
    if input_issues:
        status = FAIL
    result = {
        "schema": RESULT_SCHEMA,
        "status": status,
        "input": {
            "serving_collector": serving_doc.collector,
            "profiler_collector": profiler_doc.collector,
            "vllm_version": serving_doc.vllm_version,
            "serving_observations": len(serving_doc.observations),
            "profiler_observations": len(profiler_doc.observations),
            "issues": input_issues,
        },
        "groups": groups,
        "entries": entries,
        "summary": {
            "groups": {state: sum(group["status"] == state for group in groups) for state in STATUSES},
            "entries": {state: sum(entry["status"] == state for entry in entries) for state in STATUSES},
        },
        "failure_options": list(FAILURE_OPTIONS) if status == FAIL else [],
        "ownership_policy": {
            "pass_requires_proven_owner": True,
            "unowned_exact_kernel_match": UNVERIFIED,
            "unowned_kernel_difference": FAIL,
        },
    }
    return result


def render_result(result: Mapping[str, Any]) -> str:
    """Render the result for a human while retaining all details in JSON."""

    lines = [f"kernel_identity: {result['status']}"]
    for group in result.get("groups", []):
        index = group["index"]
        layout = index["layout"]
        lines.append(
            "  "
            + "/".join((
                str(index["family"]),
                str(index["execution_form"]),
                str(index["step_kind"]),
                str(index["shape"]["bucket"]),
                f"tp{layout['tp']}-ep{layout['ep']}-rank{index['rank']}",
            ))
            + f": {group['status']}"
        )
        for entry in result.get("entries", []):
            if entry.get("entry_id") not in group.get("entry_ids", []):
                continue
            owner = entry["index"].get("priced_scope")
            if entry["path_difference"]:
                lines.append(f"    path difference ({owner}): {json.dumps(entry['path_difference'], sort_keys=True)}")
            if entry["auxiliary_drift"]:
                lines.append(f"    auxiliary drift ({owner}): {json.dumps(entry['auxiliary_drift'], sort_keys=True)}")
            if entry["scope_difference"]:
                lines.append(f"    scope difference ({owner}): {json.dumps(entry['scope_difference'], sort_keys=True)}")
            if entry["inadmissible_observations"]:
                lines.append(
                    "    inadmissible observations: "
                    + json.dumps(entry["inadmissible_observations"], sort_keys=True)
                )
            if entry["status"] == UNVERIFIED:
                reasons = entry["ownership"]["serving"]["reasons"] + entry["ownership"]["profiler"]["reasons"]
                lines.append(f"    ownership evidence: {json.dumps(sorted(set(reasons)), sort_keys=True)}")
    if result["failure_options"]:
        lines.append("  failure options: " + "; ".join(result["failure_options"]))
    return "\n".join(lines)


def _write_result(path: Path, result: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--serving-observations", "--serving", dest="serving", type=Path, required=True)
    parser.add_argument("--profiler-observations", "--profiler", dest="profiler", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    serving = load_observation_document(args.serving)
    profiler = load_observation_document(args.profiler)
    result = compare_observations(serving, profiler)
    _write_result(args.output, result)
    print(render_result(result))
    return {PASS: 0, FAIL: 1, UNVERIFIED: 2}[result["status"]]


__all__ = [
    "ContextKey",
    "EXECUTION_FORMS",
    "FAIL",
    "FAILURE_OPTIONS",
    "FAMILIES",
    "Observation",
    "ObservationDocument",
    "ObservationError",
    "OBSERVATION_SCHEMA",
    "OwnerKey",
    "PASS",
    "RESULT_SCHEMA",
    "UNVERIFIED",
    "build_parser",
    "compare_observations",
    "load_observation_document",
    "main",
    "render_result",
]


if __name__ == "__main__":
    sys.exit(main())
