#!/usr/bin/env python3
"""Build a deterministic Poisson-arrival trace for the canonical client gate."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random

from frontier.request_generator.trace_replay_request_generator import (
    CANONICAL_TRACE_SCHEMA,
    MICROSECONDS_PER_SECOND,
    TraceReplayRequestGenerator,
    _format_arrival_microseconds,
    _next_arrival_microseconds,
)

from tests.comparison.calibration.pd_replay import DRAIN_POLICY, canonical_trace_warmup

SCHEMA = CANONICAL_TRACE_SCHEMA
TRACE_FIELDS = ("arrived_at", "num_prefill_tokens", "num_decode_tokens")
OUTPUT_FILES = ("trace.csv", "request_ids.json", "warmup_pool.csv", "manifest.json")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _phase_rows(rng: random.Random, *, phase: str, count: int, start_s: float, qps: float,
                prompt_min_tokens: int, prompt_max_tokens: int,
                output_min_tokens: int, output_max_tokens: int, seed: int,
                warmup_classes=None) -> list[dict]:
    rows = []
    clock_s = start_s
    previous_arrival_us = round(start_s * MICROSECONDS_PER_SECOND)
    for index in range(count):
        clock_s += rng.expovariate(qps)
        previous_arrival_us = _next_arrival_microseconds(clock_s, previous_arrival_us)
        if warmup_classes is not None:
            classes, stride = warmup_classes
            bounds = classes[(index // stride) % len(classes)]
            prompt_min_tokens = bounds["min"]
            prompt_max_tokens = bounds["max"] - int(not bounds["max_inclusive"])
        rows.append({
            "request_id": f"trace-seed-{seed}-{phase}-r{index:06d}",
            "role": phase,
            "arrived_at": previous_arrival_us / MICROSECONDS_PER_SECOND,
            "num_prefill_tokens": rng.randint(prompt_min_tokens, prompt_max_tokens),
            "num_decode_tokens": rng.randint(output_min_tokens, output_max_tokens),
        })
    return rows


def _csv_write(path: Path, fields: tuple[str, ...], rows: list[dict], *, arrival_field: str) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        for row in rows:
            values = []
            for field in fields:
                value = row[arrival_field] if field == "arrived_at" else row[field]
                values.append(
                    _format_arrival_microseconds(round(value * MICROSECONDS_PER_SECOND))
                    if field == "arrived_at" else value
                )
            writer.writerow(values)


def build(output_dir: Path, *, seed: int, qps: float, num_formal_requests: int,
          num_warmup_requests: int, prompt_min_tokens: int, prompt_max_tokens: int,
          output_min_tokens: int, output_max_tokens: int, repetitions: int = 3,
          warmup_prompt_length_classes: list[dict] | None = None,
          warmup_server_stride: int | None = None, drain_server_count: int | None = None) -> dict:
    """Write the trace package and its identity maps; refuse to replace existing files."""

    if (type(seed) is not int or not math.isfinite(qps) or qps <= 0
            or type(num_formal_requests) is not int or num_formal_requests <= 0
            or type(num_warmup_requests) is not int or num_warmup_requests <= 0
            or type(repetitions) is not int or repetitions <= 0
            or type(prompt_min_tokens) is not int or prompt_min_tokens <= 0
            or type(prompt_max_tokens) is not int or prompt_max_tokens < prompt_min_tokens
            or type(output_min_tokens) is not int or output_min_tokens <= 1
            or type(output_max_tokens) is not int or output_max_tokens < output_min_tokens):
        raise ValueError("Invalid Poisson trace settings")
    settings = {
        "algorithm": ("python_random_expovariate_and_uniform_integer_v2"
                      if warmup_prompt_length_classes is not None or warmup_server_stride is not None
                      else "python_random_expovariate_and_uniform_integer_v1"),
        "seed": seed,
        "target_qps": qps,
        "num_formal_requests": num_formal_requests,
        "num_warmup_requests": num_warmup_requests,
        "prompt_tokens": {"distribution": "uniform_integer_inclusive", "min": prompt_min_tokens,
                          "max": prompt_max_tokens},
        "output_tokens": {"distribution": "uniform_integer_inclusive", "min": output_min_tokens,
                          "max": output_max_tokens},
        "repetitions": repetitions,
    }
    if warmup_prompt_length_classes is not None or warmup_server_stride is not None:
        settings.update(warmup_prompt_length_classes=warmup_prompt_length_classes,
                        warmup_server_stride=warmup_server_stride)
    warmup_classes = canonical_trace_warmup(settings)
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"trace output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    lengths = dict(prompt_min_tokens=prompt_min_tokens, prompt_max_tokens=prompt_max_tokens,
                   output_min_tokens=output_min_tokens, output_max_tokens=output_max_tokens, seed=seed)
    warmup = _phase_rows(rng, phase="warmup", count=num_warmup_requests, start_s=0.0,
                         qps=qps, warmup_classes=warmup_classes, **lengths)
    formal_phase_offset_s = warmup[-1]["arrived_at"]
    formal = _phase_rows(rng, phase="formal", count=num_formal_requests, start_s=formal_phase_offset_s,
                         qps=qps, **lengths)
    trace_rows = warmup + formal
    for index, row in enumerate(trace_rows):
        phase_offset_s = formal_phase_offset_s if row["role"] == "formal" else 0.0
        row.update(phase_arrived_at=row["arrived_at"] - phase_offset_s, frontier_request_id=index)

    _csv_write(output_dir / "trace.csv", TRACE_FIELDS, trace_rows, arrival_field="arrived_at")
    request_ids = {
        "formal_request_ids": [row["request_id"] for row in formal],
        "qualification_only": False,
        "rows": trace_rows,
        "sizing_request_ids": [],
        "warmup_request_ids": [row["request_id"] for row in warmup],
    }
    (output_dir / "request_ids.json").write_text(
        json.dumps(request_ids, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    warmup_fields = ("request_id", "arrived_at", "num_prefill_tokens", "num_decode_tokens")
    _csv_write(output_dir / "warmup_pool.csv", warmup_fields, warmup, arrival_field="phase_arrived_at")

    formal_total_tokens = sum(row["num_prefill_tokens"] + row["num_decode_tokens"] for row in formal)
    formal_span_s = formal[-1]["phase_arrived_at"] - formal[0]["phase_arrived_at"] if len(formal) > 1 else 0.0
    warmup_span_s = warmup[-1]["phase_arrived_at"] - warmup[0]["phase_arrived_at"] if len(warmup) > 1 else 0.0
    manifest = {
        "schema": SCHEMA,
        "generator": settings,
        "selection": {"num_formal_requests": num_formal_requests,
                      "rule": "all formal rows in request_ids.json, in trace order"},
        "arrivals": {
            "process": "poisson",
            "target_qps": qps,
            "formal_phase_offset_s": formal_phase_offset_s,
            "formal_first_arrival_s": formal[0]["phase_arrived_at"],
            "formal_last_arrival_s": formal[-1]["phase_arrived_at"],
            "formal_realized_span_s": formal_span_s,
            "formal_realized_mean_qps": (num_formal_requests - 1) / formal_span_s if formal_span_s > 0 else None,
            "warmup_first_arrival_s": warmup[0]["phase_arrived_at"],
            "warmup_last_arrival_s": warmup[-1]["phase_arrived_at"],
            "warmup_realized_span_s": warmup_span_s,
            "formal_offset_rule": "last warmup arrival",
        },
        "trace": {
            "file": "trace.csv",
            "fields": list(TRACE_FIELDS),
            "row_identity": "request_ids.json rows use frontier_request_id as the zero-based trace row ordinal",
            "arrival_time": ("arrived_at is global within this file, in whole microseconds written with six "
                             "decimals; a formal row's phase_arrived_at is arrived_at - formal_phase_offset_s"),
        },
        "lengths": {
            "prompt_tokens": {"distribution": "uniform_integer_inclusive", "min": prompt_min_tokens,
                              "max": prompt_max_tokens},
            "output_tokens": {"distribution": "uniform_integer_inclusive", "min": output_min_tokens,
                              "max": output_max_tokens},
            "formal_prompt_tokens": sum(row["num_prefill_tokens"] for row in formal),
            "formal_output_tokens": sum(row["num_decode_tokens"] for row in formal),
            "formal_total_tokens": formal_total_tokens,
        },
        "frontier_replay": {
            "loader": "TraceReplayRequestGenerator",
            "trace_file": "trace.csv",
            "prefill_scale_factor": 1.0,
            "decode_scale_factor": 1.0,
            "time_scale_factor": 1.0,
            "minimum_max_tokens": max(row["num_prefill_tokens"] + row["num_decode_tokens"]
                                       for row in trace_rows),
            "request_id_binding": "frontier_request_id is the row ordinal; the harness records the actual runtime ID mapping",
        },
        "native_request_contract": (
            "One /v1/completions request per trace row at its global arrived_at from the repetition origin; "
            "a formal row's phase_arrived_at is measured from formal_phase_offset_s; construct exactly "
            "num_prefill_tokens deterministic valid prompt token IDs from the stable template request_id; "
            "use max_tokens = min_tokens = num_decode_tokens and ignore_eos; runtime evidence must confirm counts."
        ),
        "warmup": {
            "trace_file": "warmup_pool.csv",
            "num_requests_per_repetition": num_warmup_requests,
            "origin": "the repetition origin; the formal phase starts formal_phase_offset_s later on the same timeline",
            "included_in_metrics": False,
        },
        "repetitions": {
            "clean_repetitions": repetitions,
            "repeat_indices": list(range(1, repetitions + 1)),
            "runtime_request_id_rule": "{request_id}-repeat{repeat:02d}",
            "request_id_binding": "the native harness qualifies each warmup and formal template ID with its repetition",
            "sequence": "warmup and formal rows as one continuous stream on the trace timeline; observed idle between repetitions",
        },
        "measurement": {
            "population": "formal rows only; warmup IDs are excluded",
            "window_start": "first actual formal request dispatch",
            "window_end": "last formal output token",
            "ttft": "per-request client dispatch to first output token",
            "tpot": "per-request (last output - first output) / (actual output tokens - 1)",
            "e2e": "per-request client dispatch to last output token",
            "token_throughput": "sum of actual formal prompt plus output tokens / dispatch-to-last-output window",
        },
        "reproducibility": {
            "builder": "tests/comparison/calibration/build_canonical_trace_workload.py",
            "seed": seed,
            "rule": "seeded Python PRNG, ordered rows, UTF-8, LF, sorted JSON keys, no timestamps or absolute paths",
        },
    }
    if drain_server_count is not None:
        if (type(drain_server_count) is not int or drain_server_count <= 0
                or not warmup_classes or warmup_classes[1] % drain_server_count):
            raise ValueError("Independent drain requires warm-up classes covering every server")
        manifest["collection_policy"] = {"name": DRAIN_POLICY, "servers": drain_server_count}
        manifest["warmup"]["origin"] = "warm-up phase origin"
        manifest["repetitions"]["sequence"] = "warmup, verified drain, formal, verified idle"
        manifest["native_request_contract"] = manifest["native_request_contract"].replace(
            "at its global arrived_at from the repetition origin", "at its phase_arrived_at from its phase origin")
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "SHA256SUMS").write_text(
        "".join(f"{sha256_of(output_dir / name)}  {name}\n" for name in OUTPUT_FILES), encoding="utf-8")

    from frontier.config import TraceRequestGeneratorConfig
    from tests.comparison.calibration.pd_replay import canonical_workload

    if canonical_workload(output_dir) is None:
        raise ValueError("Native trace reader did not recognize the generated workload")
    frontier_config = TraceRequestGeneratorConfig(
        trace_file=str(output_dir / "trace.csv"),
        prefill_scale_factor=1.0,
        decode_scale_factor=1.0,
        time_scale_factor=1.0,
        max_tokens=manifest["frontier_replay"]["minimum_max_tokens"],
    )
    frontier_requests = TraceReplayRequestGenerator(frontier_config).generate()
    if len(frontier_requests) != len(trace_rows) or any(
        request.arrived_at != row["arrived_at"]
        or request.num_prefill_tokens != row["num_prefill_tokens"]
        or request.num_decode_tokens != row["num_decode_tokens"]
        for request, row in zip(frontier_requests, trace_rows)
    ):
        raise ValueError("Frontier trace reader changed the generated workload")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--qps", type=float, required=True)
    parser.add_argument("--num-formal-requests", type=int, required=True)
    parser.add_argument("--num-warmup-requests", type=int, required=True)
    parser.add_argument("--prompt-min-tokens", type=int, required=True)
    parser.add_argument("--prompt-max-tokens", type=int, required=True)
    parser.add_argument("--output-min-tokens", type=int, required=True)
    parser.add_argument("--output-max-tokens", type=int, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmup-prompt-length-classes", type=json.loads,
                        help="JSON list of {min, max, max_inclusive} prompt classes")
    parser.add_argument("--warmup-server-stride", type=int)
    args = parser.parse_args(argv)
    manifest = build(args.output_dir, seed=args.seed, qps=args.qps,
                     num_formal_requests=args.num_formal_requests,
                     num_warmup_requests=args.num_warmup_requests,
                     prompt_min_tokens=args.prompt_min_tokens, prompt_max_tokens=args.prompt_max_tokens,
                     output_min_tokens=args.output_min_tokens, output_max_tokens=args.output_max_tokens,
                     repetitions=args.repetitions,
                     warmup_prompt_length_classes=args.warmup_prompt_length_classes,
                     warmup_server_stride=args.warmup_server_stride)
    print(json.dumps({"schema": manifest["schema"], "formal_requests": args.num_formal_requests,
                      "warmup_requests": args.num_warmup_requests,
                      "formal_total_tokens": manifest["lengths"]["formal_total_tokens"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
