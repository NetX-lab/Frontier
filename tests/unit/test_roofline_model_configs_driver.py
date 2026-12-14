"""The roofline model-config driver accepts only the output of a completed roofline run."""

from __future__ import annotations

import json

import pytest

from tests.integration.run_roofline_model_configs import request_times


def write_metrics(directory, *, predictor_type="roofline", total=4, completed=4, ttft=12.5):
    directory.mkdir(parents=True)
    (directory / "system_metrics.json").write_text(json.dumps({
        "simulation_metadata": {
            "execution_time_predictor_type": predictor_type,
            "total_requests": total,
            "completed_requests": completed,
        },
        "ttft_statistics": {"mean": ttft},
        "tpot_statistics": {"mean": 1.5},
        "request_e2e_time_statistics": {"mean": 20.0},
    }))


def test_a_completed_roofline_run_has_no_failures(tmp_path):
    write_metrics(tmp_path / "metrics")

    result = request_times(tmp_path, expected_requests=4)

    assert result["result_failures"] == []
    assert (result["predictor_type"], result["requests"], result["ttft_mean_ms"]) == ("roofline", 4, 12.5)


def test_a_run_without_metrics_or_with_two_metrics_files_fails(tmp_path):
    assert request_times(tmp_path, 4)["result_failures"] == ["0 system_metrics.json files, expected 1"]
    write_metrics(tmp_path / "first")
    write_metrics(tmp_path / "second")
    assert request_times(tmp_path, 4)["result_failures"] == ["2 system_metrics.json files, expected 1"]


@pytest.mark.parametrize(
    "written, failure",
    [
        ({"predictor_type": "random_forrest"}, "predictor_type=random_forrest, expected roofline"),
        ({"total": 3, "completed": 3}, "requests=3, expected 4"),
        ({"completed": 2}, "completed_requests=2, expected 4"),
        ({"ttft": None}, "ttft_mean_ms=None, expected a time above zero"),
    ],
)
def test_another_predictor_missing_requests_and_missing_times_fail(tmp_path, written, failure):
    write_metrics(tmp_path / "metrics", **written)

    assert failure in request_times(tmp_path, expected_requests=4)["result_failures"]
