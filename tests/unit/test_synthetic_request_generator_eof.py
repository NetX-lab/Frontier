#!/usr/bin/env python3
"""Regression tests for SyntheticRequestGenerator when trace inputs exhaust."""

from __future__ import annotations

from pathlib import Path

from frontier.config import (
    FixedRequestLengthGeneratorConfig,
    StaticRequestIntervalGeneratorConfig,
    SyntheticRequestGeneratorConfig,
    TraceRequestIntervalGeneratorConfig,
    TraceRequestLengthGeneratorConfig,
)
from frontier.request_generator.synthetic_request_generator import (
    SyntheticRequestGenerator,
)


def _write_interval_csv(path: Path) -> None:
    path.write_text(
        "arrival_time\n2024-01-01 00:00:01\n2024-01-01 00:00:02\n",
        encoding="utf-8",
    )


def _write_length_csv(path: Path) -> None:
    path.write_text(
        "num_prefill_tokens,num_decode_tokens\n16,8\n",
        encoding="utf-8",
    )


def test_num_requests_stops_cleanly_when_interval_trace_exhausts(
    tmp_path: Path,
) -> None:
    interval_csv = tmp_path / "intervals.csv"
    _write_interval_csv(interval_csv)

    cfg = SyntheticRequestGeneratorConfig(
        length_generator_config=FixedRequestLengthGeneratorConfig(
            prefill_tokens=10,
            decode_tokens=5,
        ),
        interval_generator_config=TraceRequestIntervalGeneratorConfig(
            trace_file=str(interval_csv),
            start_time="2024-01-01 00:00:00",
            end_time="2024-01-01 00:00:10",
        ),
        num_requests=5,
        seed=0,
    )
    requests = SyntheticRequestGenerator(cfg).generate()
    assert len(requests) == 1
    assert requests[0].arrived_at == 1.0


def test_duration_stops_cleanly_when_interval_trace_exhausts(
    tmp_path: Path,
) -> None:
    interval_csv = tmp_path / "intervals.csv"
    _write_interval_csv(interval_csv)

    cfg = SyntheticRequestGeneratorConfig(
        length_generator_config=FixedRequestLengthGeneratorConfig(
            prefill_tokens=10,
            decode_tokens=5,
        ),
        interval_generator_config=TraceRequestIntervalGeneratorConfig(
            trace_file=str(interval_csv),
            start_time="2024-01-01 00:00:00",
            end_time="2024-01-01 00:00:10",
        ),
        duration=100.0,
        seed=0,
    )
    requests = SyntheticRequestGenerator(cfg).generate()
    assert len(requests) == 1
    assert requests[0].arrived_at == 1.0


def test_num_requests_and_duration_stop_cleanly_when_length_trace_exhausts(
    tmp_path: Path,
) -> None:
    length_csv = tmp_path / "lengths.csv"
    _write_length_csv(length_csv)

    cfg_count = SyntheticRequestGeneratorConfig(
        length_generator_config=TraceRequestLengthGeneratorConfig(
            trace_file=str(length_csv),
            max_tokens=128,
        ),
        interval_generator_config=StaticRequestIntervalGeneratorConfig(),
        num_requests=5,
        seed=0,
    )
    requests_count = SyntheticRequestGenerator(cfg_count).generate()
    assert len(requests_count) == 1

    cfg_duration = SyntheticRequestGeneratorConfig(
        length_generator_config=TraceRequestLengthGeneratorConfig(
            trace_file=str(length_csv),
            max_tokens=128,
        ),
        interval_generator_config=StaticRequestIntervalGeneratorConfig(),
        duration=10.0,
        seed=0,
    )
    requests_duration = SyntheticRequestGenerator(cfg_duration).generate()
    assert len(requests_duration) == 1
