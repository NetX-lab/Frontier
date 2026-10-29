from types import SimpleNamespace

import pytest

from frontier.scheduler.utils.collective_timing import (
    attention_delay_seconds,
    prepare_decode_final_timing,
    prepare_prefill_final_timing,
    validate_decode_layer_advance,
)
from frontier.scheduler.utils.request_selection import collect_active_requests
from frontier.scheduler.utils.pdaf_release import prepare_a2f_release_plan


def test_attention_delay_converts_milliseconds():
    execution_time = SimpleNamespace(get_single_layer_attention_scope_time=lambda: 2.5)
    assert attention_delay_seconds(execution_time) == pytest.approx(0.0025)


def _launch_stall(forward_launch_ms, spans=None):
    def stall(device_span):
        if spans is not None:
            spans.append(device_span)
        return max(0.0, forward_launch_ms * 1e-3 - device_span)

    return stall


def test_prefill_final_timing_preserves_component_and_pipeline_units():
    execution_time = SimpleNamespace(
        final_residual_time=0.0, final_residual_kernel_gap_time=0.0, pipeline_time=4.0, total_time=10.0, model_time=8.0, forward_preparation_time=0.0,
        forward_launch_stall_time=_launch_stall(0.0),
    )
    timing = prepare_prefill_final_timing(execution_time, [3.0, 5.0], 1.0, 0.0, 0.0)
    assert timing.pipeline_time == pytest.approx(0.004)
    assert timing.cpu_overhead == pytest.approx(2.0)
    assert timing.forward_launch_stall_time == 0.0
    assert timing.explicit_model_time == pytest.approx(0.008)
    assert timing.total_time == pytest.approx(2.004)
    assert timing.completion_time == pytest.approx(3.004)
    assert timing.actual_execution_time == pytest.approx(3.004)


def test_prefill_final_timing_charges_launch_left_exposed_by_the_simulated_span():
    spans = []
    execution_time = SimpleNamespace(
        final_residual_time=0.0, final_residual_kernel_gap_time=0.0, pipeline_time=4.0, total_time=10.0, model_time=8.0, forward_preparation_time=0.0,
        forward_launch_stall_time=_launch_stall(1500.0, spans),
    )
    # The layer events simulated 1.0 s of device work and the pipeline send 4 ms.
    timing = prepare_prefill_final_timing(execution_time, [3.0, 5.0], 1.5, 0.5, 0.5)
    assert spans == [pytest.approx(1.004)]
    assert timing.forward_launch_stall_time == pytest.approx(0.496)
    assert timing.total_time == pytest.approx(0.004 + 2.0 + 0.496)
    assert timing.completion_time == pytest.approx(1.5 + 2.5)



def test_prefill_final_timing_launches_from_the_dp_sync_not_the_stage_start():
    spans = []
    execution_time = SimpleNamespace(
        final_residual_time=0.0, final_residual_kernel_gap_time=0.0, pipeline_time=4.0, total_time=10.0, model_time=8.0, forward_preparation_time=0.0,
        forward_launch_stall_time=_launch_stall(1500.0, spans),
    )
    # The stage started at 0.5 s; its DP peer reached the same stage at 1.0 s.
    timing = prepare_prefill_final_timing(execution_time, [3.0, 5.0], 1.5, 0.5, 1.0)
    assert spans == [pytest.approx(0.504)]
    assert timing.forward_launch_stall_time == pytest.approx(0.996)
    # Launch start, then the 1.5 s launch, then the CPU overhead.
    assert timing.completion_time == pytest.approx(1.0 + 1.5 + 2.0)
    assert timing.actual_execution_time == pytest.approx(timing.completion_time - 0.5)

def test_prefill_final_timing_rejects_negative_cpu_overhead():
    execution_time = SimpleNamespace(
        final_residual_time=0.0, final_residual_kernel_gap_time=0.0, pipeline_time=4.0, total_time=7.0, model_time=8.0,
        forward_launch_stall_time=_launch_stall(0.0),
    )
    with pytest.raises(ValueError, match="CPU overhead"):
        prepare_prefill_final_timing(execution_time, [1.0], 1.0, 0.0, 0.0)


def test_decode_final_timing_matches_existing_decomposition():
    execution_time = SimpleNamespace(
        final_residual_time=0.0, final_residual_kernel_gap_time=0.0, pipeline_time=4.0,
        total_time=10.0,
        model_time=8.0,
        forward_preparation_time=0.0,
        decode_draft_proposer_time=3.0,
        mtp_terminal_overshoot_time=2.0,
        forward_launch_stall_time=_launch_stall(0.0),
    )
    timing = prepare_decode_final_timing(execution_time, 0.02)
    assert timing.pipeline_time == pytest.approx(0.004)
    assert timing.cpu_overhead == pytest.approx(2.0)
    assert timing.forward_launch_stall_time == 0.0
    assert timing.draft_proposer_time == pytest.approx(0.003)
    assert timing.mtp_terminal_overshoot_time == pytest.approx(0.002)
    assert timing.total_time == pytest.approx(2.007)


def test_decode_final_timing_charges_launch_left_exposed_by_the_simulated_span():
    spans = []
    execution_time = SimpleNamespace(
        final_residual_time=0.0, final_residual_kernel_gap_time=0.0, pipeline_time=0.0,
        total_time=10.0,
        model_time=8.0,
        forward_preparation_time=0.0,
        decode_draft_proposer_time=0.0,
        mtp_terminal_overshoot_time=0.0,
        forward_launch_stall_time=_launch_stall(30.0, spans),
    )
    timing = prepare_decode_final_timing(execution_time, 0.025)
    assert spans == [pytest.approx(0.025)]
    assert timing.forward_launch_stall_time == pytest.approx(0.005)
    assert timing.total_time == pytest.approx(2.005)


def test_final_timing_leaves_out_the_preparation_that_ran_before_the_first_layer():
    # vLLM prepares a forward's inputs before its DP all-reduce, so the stage
    # tail after the last layer holds the rest of the CPU overhead only.
    prefill = SimpleNamespace(
        final_residual_time=0.0, final_residual_kernel_gap_time=0.0, pipeline_time=4.0, total_time=10.0, model_time=8.0, forward_preparation_time=500.0,
        forward_launch_stall_time=_launch_stall(0.0),
    )
    assert prepare_prefill_final_timing(prefill, [3.0, 5.0], 1.0, 0.0, 0.5).cpu_overhead == pytest.approx(1.5)
    decode = SimpleNamespace(
        final_residual_time=0.0, final_residual_kernel_gap_time=0.0, pipeline_time=4.0, total_time=10.0, model_time=8.0, forward_preparation_time=500.0,
        decode_draft_proposer_time=0.0, mtp_terminal_overshoot_time=0.0,
        forward_launch_stall_time=_launch_stall(0.0),
    )
    assert prepare_decode_final_timing(decode, 0.02).cpu_overhead == pytest.approx(1.5)


def test_decode_layer_advance_rejects_completed_request():
    request = SimpleNamespace(
        id=4,
        completed=True,
        completed_layer_count=8,
        current_decode_token_index=2,
    )
    with pytest.raises(ValueError, match="layer counter"):
        validate_decode_layer_advance([request], 8)


def test_collect_active_requests_deduplicates_and_skips_idle_or_completed():
    first = SimpleNamespace(id=1, completed=False)
    duplicate = SimpleNamespace(id=1, completed=False)
    done = SimpleNamespace(id=2, completed=True)
    idle = SimpleNamespace(is_idle=True, current_execution_requests=[first])
    active = SimpleNamespace(
        is_idle=False, current_execution_requests=[first, duplicate, done]
    )
    assert collect_active_requests([idle, active]) == [first]


def test_a2f_release_plan_marks_idle_lane_without_mutating_input():
    active = SimpleNamespace(is_idle=False)
    queues = {(0, None): [(3, active)]}
    plan = prepare_a2f_release_plan(queues, ((0, None), (1, None)), {(1, None)})
    assert plan.barrier_ready is True
    assert plan.idle_lanes == ((1, None),)
    assert len(plan.picked) == 1
    assert queues == {(0, None): [(3, active)]}


@pytest.mark.parametrize("device_span", [.004, .010])
def test_final_boundary_gap_extends_device_span_before_hiding_host_launch(device_span):
    spans = []
    execution = SimpleNamespace(
        final_residual_time=2.0, final_residual_kernel_gap_time=1.0,
        pipeline_time=0.0, total_time=.020, model_time=.020,
        forward_preparation_time=0.0, decode_draft_proposer_time=0.0,
        mtp_terminal_overshoot_time=0.0,
        forward_launch_stall_time=_launch_stall(8.0, spans),
    )
    prefill = prepare_prefill_final_timing(execution, [device_span * 1000], device_span, 0., 0.)
    decode = prepare_decode_final_timing(execution, device_span)
    assert spans == pytest.approx([device_span + .003] * 2)
    assert prefill.explicit_model_time == pytest.approx(device_span + .003)
    assert prefill.completion_time == pytest.approx(max(device_span + .003, .008))
    assert decode.total_time == pytest.approx(prefill.total_time)
