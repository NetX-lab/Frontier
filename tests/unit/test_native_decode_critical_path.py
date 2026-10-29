"""Regression checks for DP4 diagnostic attribution and incomplete trace windows."""

from copy import deepcopy

import pytest

from tests.integration.step5_pd import native_decode_critical_path as critical


def exports(dp_size=4, steps=2):
    result = []
    for dp in range(dp_size):
        for tp in range(2):
            records = []
            for ordinal in range(steps):
                clock = dp * 100 + ordinal * 10000
                gather = [20, 15, 12, 8][dp]
                scatter = [20, 15, 10, 5][dp]
                kernels = [
                    (0, 1, "embedding", "kernel"),
                    (10 + tp, 3 - tp, "AllReduce", "kernel"),
                    (13, 6, "router_gemm", "kernel"),
                    (15, 3, "elementwise", "kernel"),
                    (40 - gather, gather, "AllGather", "kernel"),
                    (45, 10, "deep_gemm", "kernel"),
                    (80 - scatter, scatter, "ReduceScatter", "kernel"),
                    (90 + tp, 3 - tp, "AllReduce", "kernel"),
                    (94, 1, "norm", "kernel"),
                    (96, 2, "AllGather", "kernel"),
                    (99, 1, "copy_result", "kernel"),
                ]
                records.append({"ts": clock, "context": 0, "decode": 9,
                                "kernels": [(start + clock, *rest) for start, *rest in kernels]})
            result.append({"dp": dp, "tp": tp, "steps": records})
    return result


def test_dp4_uses_all_peers_and_closes_without_overlap_double_counting():
    result = critical.analyze(exports(), dp_size=4, tp_size=2, max_offset_us=500, moe_layers=1)
    assert result["matched_groups"] == 2
    assert len(result["steps"]) == 8
    for row in result["steps"]:
        assert row["closure_error_us"] == pytest.approx(0)
        assert row["span_ms"] == pytest.approx(.1)
        assert row["body_ms"] + row["prefix_ms"] == pytest.approx(row["span_ms"])
        assert sum(row["excluded_overlap_ms"].values()) == pytest.approx(.003)
    dp0 = result["steps"][0]
    assert dp0["phases_ms"]["dp_all_gather"] == pytest.approx(.008)
    assert dp0["phases_ms"]["dp_all_gather_wait_estimate"] == pytest.approx(.012)
    assert dp0["phases_ms"]["dp_reduce_scatter"] == pytest.approx(.005)
    assert dp0["phases_ms"]["dp_reduce_scatter_wait_estimate"] == pytest.approx(.015)
    dp3 = result["steps"][3]
    assert dp3["phases_ms"]["dp_all_gather_wait_estimate"] == 0
    assert dp3["phases_ms"]["dp_reduce_scatter_wait_estimate"] == 0


def test_partial_window_is_reported_and_does_not_reuse_an_earlier_step():
    inputs = exports()
    inputs[-1]["steps"].pop()
    result = critical.analyze(inputs, dp_size=4, tp_size=2, max_offset_us=500, moe_layers=1)
    assert result["matched_groups"] == 1
    assert result["matching"]["rejected_reference_steps"] == {"clock_offset_or_missing_step": 1}
    assert len(result["steps"]) == 4


def test_mixed_step_is_excluded_for_all_engines():
    inputs = exports()
    inputs[-1]["steps"][0]["context"] = 1
    result = critical.analyze(inputs, dp_size=4, tp_size=2, max_offset_us=500, moe_layers=1)
    assert result["matched_groups"] == 1
    assert result["matching"]["rejected_reference_steps"] == {"mixed_prefill": 1}


def test_duplicate_reference_cannot_claim_same_peer_step_twice():
    inputs = exports(steps=1)
    inputs[0]["steps"].append(deepcopy(inputs[0]["steps"][0]))
    result = critical.analyze(inputs, dp_size=4, tp_size=2, max_offset_us=500, moe_layers=1)
    assert result["matched_groups"] == 1
    assert result["matching"]["rejected_reference_steps"] == {"duplicate_rank_step": 1}


def test_missing_rank_does_not_establish_dp4_coverage():
    inputs = exports()
    inputs.pop()
    with pytest.raises(ValueError, match="every configured DP/TP rank"):
        critical.analyze(inputs, dp_size=4, tp_size=2, max_offset_us=500, moe_layers=1)


@pytest.mark.parametrize("stop", [7, 9])
def test_all_ranks_truncated_together_do_not_establish_forward_coverage(stop):
    inputs = exports(steps=1)
    for item in inputs:
        item["steps"][0]["kernels"] = item["steps"][0]["kernels"][:stop]
    result = critical.analyze(inputs, dp_size=4, tp_size=2, max_offset_us=500, moe_layers=1)
    assert result["matched_groups"] == 0
    assert result["summary"] == {}
    assert result["matching"]["rejected_reference_steps"] == {"incomplete_forward": 1}


def test_terminal_gather_cannot_replace_missing_moe_layers():
    result = critical.analyze(exports(steps=1), dp_size=4, tp_size=2,
                              max_offset_us=500, moe_layers=2)
    assert result["matched_groups"] == 0
    assert result["matching"]["rejected_reference_steps"] == {"incomplete_forward": 1}
