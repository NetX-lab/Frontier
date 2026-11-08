"""Compare active native gating contexts without publishing predictor inputs."""

import argparse
from dataclasses import replace
import json
from pathlib import Path


def planned_cells(plan, input_path):
    from frontier.profiling.moe.inputs import (
        MoERoutingProfileCell,
        read_routing_profile_inputs,
    )

    inputs = {item.moe_input_id: item for item in read_routing_profile_inputs(input_path)}
    controlled, evaluation = [], []
    for partition in plan["partitions"]:
        control = partition["control"]
        base = inputs[control["input_id"]]
        lane = control["source_lane"]
        assert len(base.source_frames) == plan["attention_dp"]
        for selection in [control, *partition["targets"]]:
            original = inputs[selection["input_id"]]
            frame = original.source_frames[selection["source_lane"]]
            assert original.gathered_physical_rows == partition["gathered_rows"]
            assert frame.physical_rows == partition["physical_rows"]
            assert frame.live_rows == selection["live_rows"] > 0
            assert frame.gating_runtime_context == "standalone_legacy"
            frames = list(base.source_frames)
            frames[lane] = replace(frame, source_lane_id=lane)
            item = replace(base, source_frames=tuple(frames))
            label = f"{partition['name']}_live{frame.live_rows}"
            cell = MoERoutingProfileCell(item, "source_local", lane)
            controlled.append((label, partition, cell))
            if selection in partition["targets"]:
                cell = MoERoutingProfileCell(original, "source_local", selection["source_lane"])
                evaluation.append((label, partition, cell))
    assert len(controlled) == plan["controlled_variants"]
    assert len(evaluation) == plan["evaluation_calls"]
    calls = [(f"forward_{name}", part, cell, True) for name, part, cell in controlled]
    calls += [(f"reverse_{name}", part, cell, True) for name, part, cell in reversed(controlled)]
    calls += [(f"evaluation_{name}", part, cell, False) for name, part, cell in evaluation]
    assert len({name for name, _, _, _ in calls}) == len(calls)
    return calls


def gating_trace(trace_path):
    from frontier.profiling.utils.record_function_tracer import RecordFunctionTracer

    tracer = RecordFunctionTracer(str(trace_path.parent.parent))
    events = json.loads(trace_path.read_text())["traceEvents"]
    samples = []
    for event in events:
        if event.get("cat") != "user_annotation" or event.get("name") != "vidur_moe_gating_linear":
            continue
        kernels = []
        for child in tracer.find_children(events, event) or []:
            if child.get("cat") not in ("cuda_runtime", "cuda_driver"):
                continue
            kernel = tracer.find_correlated_event(events, child, allowed_categories={"kernel"})
            if kernel is not None:
                kernels.append({"name": kernel["name"], "duration_us": kernel["dur"],
                                "grid": kernel.get("args", {}).get("grid"),
                                "block": kernel.get("args", {}).get("block")})
        samples.append({"duration_ms": sum(k["duration_us"] for k in kernels) / 1000,
                        "kernels": kernels})
    return samples


def run(plan, calls, output_dir):
    import numpy as np
    import pandas as pd
    import torch
    from unittest.mock import patch

    from frontier.profiling.common.model_config import ModelConfig
    from frontier.profiling.common.runtime_identity import step5_measurement_columns
    from frontier.profiling.common.timer_stats_store import TimerStatsStore
    from frontier.profiling.moe.main import (
        _attach_moe_output_metadata,
        _attach_runtime_identity,
        _resolve_fp8_settings,
        _resolve_model_arch_for_metadata,
        _resolve_quant_signature_for_metadata,
        serialize_typed_operator_contract_column,
    )
    from frontier.profiling.moe.moe_wrapper import ACTIVE_STEPS, WARMUP_STEPS, MoEWrapper
    from frontier.profiling.moe.routed_layer_groups import resolve_routed_layer_groups
    from frontier.profiling.utils import ProfileMethod

    assert (WARMUP_STEPS, ACTIVE_STEPS) == (plan["warmup_steps"], plan["active_steps"])
    config = ModelConfig.from_model_name(plan["model"])
    groups = {group.layer_range: group for group in resolve_routed_layer_groups(config)}
    use_fp8, block_shape = _resolve_fp8_settings(config, None, None, plan["model"])
    store = TimerStatsStore(profile_method="record_function")
    store.profile_method = ProfileMethod.RECORD_FUNCTION
    output_dir.mkdir(parents=True, exist_ok=False)
    states, records = {}, []
    for index, (name, partition, cell, controlled) in enumerate(calls):
        call_dir = output_dir / name
        (call_dir / "profiler_traces").mkdir(parents=True)
        key = partition["name"]
        if key not in states:
            wrapper = MoEWrapper(model_config=config, num_tensor_parallel_workers=1,
                expert_parallel_size=plan["expert_parallel"], profile_method="record_function",
                rank=0, output_dir=str(call_dir), use_vllm_kernel=True, use_fp8=use_fp8,
                per_channel_quant=False, block_shape=block_shape,
                routed_layer_group=groups[partition["group"]], routing_runtime_path="position_cyclic")
            with torch.inference_mode():
                hidden = [wrapper._materialize_gating_hidden_states(frame.physical_rows)
                          for frame in cell.routing_input.source_frames]
                copies = [value.clone() for value in hidden]
                parameters = [value.detach().clone() for value in wrapper.gating.parameters()]
                logits = [wrapper.gating.gate(value)[0].clone() for value in hidden]
            states[key] = (wrapper, hidden, copies, parameters, logits)
        wrapper, hidden, copies, parameters, logits = states[key]
        wrapper.output_dir = str(call_dir)
        equality = None
        if controlled:
            lane = cell.source_lane_id
            with torch.inference_mode():
                wrapper.gating.bind_source_frame(cell.routing_input.source_frames[lane], device=hidden[lane].device)
                equality = bool(torch.equal(logits[lane], wrapper.gating.gate(hidden[lane])[0]))
            cursor = 0

            def materialize(num_tokens):
                nonlocal cursor
                assert cursor < len(hidden)
                value = hidden[cursor]
                assert value.shape[0] == num_tokens
                cursor += 1
                return value

            with patch.object(wrapper, "_materialize_gating_hidden_states", materialize):
                row = wrapper.profile(routing_cell=cell)
            assert cursor == len(hidden)
            assert "_materialize_gating_hidden_states" not in wrapper.__dict__
            with torch.inference_mode():
                equality = equality and bool(torch.equal(logits[lane], wrapper.gating.gate(hidden[lane])[0]))
        else:
            assert "_materialize_gating_hidden_states" not in wrapper.__dict__
            row = wrapper.profile(routing_cell=cell)
        with torch.inference_mode():
            fixed_hidden = all(torch.equal(value, copy) for value, copy in zip(hidden, copies))
            fixed_weights = all(torch.equal(value, copy) for value, copy in zip(wrapper.gating.parameters(), parameters))
        traces = list((call_dir / "profiler_traces").glob("*.json"))
        assert len(traces) == 1
        samples = gating_trace(traces[0])
        times = np.array([sample["duration_ms"] for sample in samples])
        stats = row["time_stats"]["moe_gating_linear"]
        assert len(times) == ACTIVE_STEPS
        assert np.isclose(float(np.median(times)), float(stats["median"]), rtol=1e-12)
        cv = float(np.std(times) / np.mean(times))
        qualified = bool(np.all(times > 0) and cv <= plan["max_cv"] and
                         all(len(sample["kernels"]) == stats["kernel_count"] > 0 for sample in samples))
        record = {"name": name, "order": index, "partition": key,
                  "controlled": controlled, "evaluation_only": True,
                  "cell": cell.to_json(), "row": row, "gating_samples": samples,
                  "trace": str(traces[0].relative_to(output_dir)), "cv": cv,
                  "quality_pass": qualified, "output_equal": equality,
                  "native_binding_equal": json.loads(row["native_binding"]) == partition["native_binding"],
                  "fixed_hidden": fixed_hidden, "fixed_weights": fixed_weights,
                  "hidden_shapes": [list(value.shape) for value in hidden],
                  "hidden_dtypes": [str(value.dtype) for value in hidden]}
        records.append(record)
        def scalar(value):
            if isinstance(value, np.generic):
                return value.item()
            raise TypeError(type(value).__name__)
        (output_dir / "observations.json").write_text(json.dumps(records, indent=2, default=scalar) + "\n")
        print("GATING_LIVE_DOMAIN", name, json.dumps({"cv": cv, "quality_pass": qualified,
              "median_ms": float(stats["median"]), "output_equal": equality}), flush=True)
    df = pd.DataFrame([record["row"] for record in records])
    df = pd.json_normalize(df["time_stats"]).add_prefix("time_stats.").join(df.drop(columns=["time_stats"]))
    df = serialize_typed_operator_contract_column(df)
    quant = _resolve_quant_signature_for_metadata(config)
    df = _attach_moe_output_metadata(df, precision_str=ModelConfig._dtype_to_str(config.dtype),
        model_arch=_resolve_model_arch_for_metadata(config),
        model_architecture_profile=config.get_model_architecture_profile().profile_id,
        quant_signature=quant, measurement_type="KERNEL_ONLY")
    df = df.assign(**step5_measurement_columns(json.loads(df["native_facts"].iloc[0])))
    args = argparse.Namespace(source_revision=plan["source_revision"],
                              model_config_revision=plan["model_config_revision"])
    df = _attach_runtime_identity(df, args, plan["model"], quant)
    df.insert(0, "diagnostic_call", [record["name"] for record in records])
    df.to_csv(output_dir / "measurements.csv", index=False)
    (output_dir / "COMPLETE").write_text("Finite diagnostic complete; no price admission.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    calls = planned_cells(plan, args.inputs)
    if args.dry_run:
        print(json.dumps({"status": "PLANNED", "calls": [
            {"name": name, "partition": part["name"], "controlled": controlled, "cell": cell.to_json()}
            for name, part, cell, controlled in calls], "price_publication": False,
            "routing_switch": False}))
        return
    run(plan, calls, args.output_dir)


if __name__ == "__main__":
    main()
