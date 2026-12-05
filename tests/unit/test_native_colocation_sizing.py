"""Arithmetic regressions for repeated native co-location sizing cases."""

import pytest

from tests.comparison.calibration import native_colocation_launcher as launcher


def formal_rows(gap):
    return [
        {"repeat": repeat, "segment": "formal", "status": "completed",
         "dispatch_monotonic": repeat * gap + index / 10,
         "last_token_monotonic": repeat * gap + (index + 1) / 10}
        for repeat in (1, 2, 3) for index in range(10)
    ]


def test_formal_delivery_excludes_repeat_gaps_and_warmup():
    rows = formal_rows(100)
    rows.append({"repeat": 1, "segment": "warmup", "status": "completed",
                 "dispatch_monotonic": 0, "last_token_monotonic": 99})
    delivery = launcher._formal_delivery(rows, 10)
    assert delivery["completion_throughput_qps"] == pytest.approx(10)
    assert delivery["delivery_fraction"] == pytest.approx(1)
    assert delivery == launcher._formal_delivery(formal_rows(10), 10)
    assert [row["repeat"] for row in delivery["repeats"]] == [1, 2, 3]


def test_formal_delivery_penalizes_incomplete_requests_and_uses_worst_repeat():
    rows = formal_rows(100)
    failed = [row for row in rows if row["repeat"] == 2][-1]
    failed.update(status="failed", last_token_monotonic=None, response_monotonic=202)
    rows.append({"repeat": 2, "segment": "formal", "status": "not_submitted",
                 "dispatch_monotonic": None})
    result = launcher._formal_delivery(rows, 1)
    assert result["completed_requests"] == 29
    assert result["completion_throughput_qps"] == pytest.approx(4.5)
    assert result["delivery_fraction"] == pytest.approx(9 / 11)
    assert result["repeats"][1]["planned_requests"] == 11
    assert result["repeats"][1]["completed_requests"] == 9
    assert result["repeats"][1]["duration_s"] == 2


@pytest.mark.parametrize("rows", [[], [
    {"repeat": 1, "segment": "formal", "status": "not_submitted", "dispatch_monotonic": None},
]])
def test_no_completed_formal_requests_cannot_pass(rows):
    result = launcher._formal_delivery(rows, 10)
    assert result["completed_requests"] == 0
    assert result["completion_throughput_qps"] == 0
    assert result["delivery_fraction"] == 0


def observation(qps, fraction, elapsed):
    return {"qps": qps, "status": "CLIENT_WORKLOAD_VERIFIED", "elapsed_s": elapsed,
            "delivery": {"delivery_fraction": fraction}}


@pytest.mark.parametrize(("fractions", "stable", "below", "duration", "saturation"), [
    ([1, 0.8, 1], 10, 20, 100, 10),
    ([1, 0.95, 0.8], 20, 30, 200, 20),
    ([0.8, 1, 1], None, 10, None, None),
    ([1, 1, 1], 30, None, 300, None),
])
def test_sizing_uses_contiguous_prefix_and_selected_complete_case_duration(
        fractions, stable, below, duration, saturation):
    config = {"model": "fixture", "layout": "fixture", "run_kind": "sizing",
              "workload": {"minimum_delivery_fraction": 0.9}}
    report = launcher._sizing_report(config, [observation(qps, fraction, elapsed)
        for qps, fraction, elapsed in zip([10, 20, 30], fractions, [100, 200, 300])])
    assert report["saturation_bracket"]["last_stable_qps"] == stable
    assert report["saturation_bracket"]["first_below_delivery_threshold_qps"] == below
    assert report["cell_duration_estimate_s"] == duration
    assert report["estimated_saturation_qps"] == saturation


def test_native_failure_does_not_claim_measured_saturation():
    config = {"model": "fixture", "layout": "fixture", "run_kind": "sizing",
              "workload": {"minimum_delivery_fraction": 0.9}}
    rows = [observation(10, 1, 100), {"qps": 20, "status": "FAILED", "error": "native failure"}]
    report = launcher._sizing_report(config, rows)
    assert report["observations"] == rows
    assert report["estimated_saturation_qps"] is None
    assert report["saturation_bracket"]["first_below_delivery_threshold_qps"] is None
    assert report["cell_duration_estimate_s"] == 100
