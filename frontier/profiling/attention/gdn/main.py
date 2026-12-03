"""CLI for profiling Qwen3.5 gated-delta-network layers with vLLM."""

from __future__ import annotations

import argparse
from pathlib import Path
import os

import pandas as pd

from frontier.attention.profiling_mapping import validate_attention_profiling_dataframe
from frontier.attention.families import GATED_DELTA_NET_ATTENTION_FAMILY
from frontier.profiling.common.version_args import add_vllm_version_argument, resolve_output_root
from frontier.profiling.common.vllm_compat import check_vllm_version
from frontier.profiling.vllm_adapters import validate_supported_vllm_version

SUPPORTED_VLLM_VERSIONS = ("v0.10.2",)
from frontier.profiling.common.model_config import ModelConfig
from frontier.profiling.attention.gdn.inputs import GDNProfileInput, validate_profile_iterations
from frontier.profiling.common.output_paths import build_profiling_output_path
from frontier.profiling.common.profile_method import profile_method_to_measurement_type
from frontier.profiling.common.worker_attestation import (
    ensure_unverified_runtime_output_allowed,
    sidecar_path_for,
    validate_worker_payloads_or_quarantine,
    write_unverified_debug_quarantine,
    write_verified_provenance_sidecar,
)
from frontier.provenance import StagedGenerationPublisher
from frontier.provenance.contract import LaunchTopology


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_vllm_version_argument(parser)
    parser.add_argument("--model", required=True, help="Frontier model config name")
    parser.add_argument("--model-path", required=True, help="Local HF model directory")
    parser.add_argument("--device", default="mi355x")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--profile-method", default="device_event")
    parser.add_argument("--prefill-seq-lens", nargs="+", type=int, default=[16, 128, 512])
    parser.add_argument("--prefill-batch-sizes", nargs="+", type=int, default=[1])
    parser.add_argument("--decode-batch-sizes", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--decode-context-len", type=int, default=512)
    parser.add_argument("--continuation-context-len", type=int, default=512)
    parser.add_argument("--include-continuation-prefill", action="store_true")
    parser.add_argument("--include-mixed", action="store_true")
    parser.add_argument("--warmup-iterations", type=int, default=3)
    parser.add_argument("--profile-iterations", type=int, default=10)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-batch-size", type=int, default=128)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    args = parser.parse_args()
    resolve_output_root(args)
    return args


def build_profile_inputs(args: argparse.Namespace) -> list[GDNProfileInput]:
    inputs = [
        GDNProfileInput.prefill(seq_len=seq_len, batch_size=batch_size)
        for batch_size in args.prefill_batch_sizes
        for seq_len in args.prefill_seq_lens
    ]
    if args.include_continuation_prefill:
        inputs.extend(
            GDNProfileInput.prefill(
                seq_len=seq_len,
                batch_size=batch_size,
                context_len=args.continuation_context_len,
            )
            for batch_size in args.prefill_batch_sizes
            for seq_len in args.prefill_seq_lens
        )
    inputs.extend(
        GDNProfileInput.decode(
            batch_size=batch_size,
            context_len=args.decode_context_len,
        )
        for batch_size in args.decode_batch_sizes
    )
    if args.include_mixed:
        inputs.append(
            GDNProfileInput.mixed(
                decode_batch_size=max(args.decode_batch_sizes),
                decode_context_len=args.decode_context_len,
                prefill_seq_len=max(args.prefill_seq_lens),
            )
        )
    return inputs


def main() -> None:
    args = _parse_args()
    validate_supported_vllm_version(
        args.vllm_version,
        SUPPORTED_VLLM_VERSIONS,
        component="attention.gdn.main",
    )
    model_config = ModelConfig.from_model_name(args.model)
    measurement_type = profile_method_to_measurement_type(args.profile_method)
    if measurement_type.value != "DEVICE_EVENT":
        raise ValueError("The standard GDN producer requires DEVICE_EVENT measurements")
    validate_profile_iterations(args.warmup_iterations, args.profile_iterations)
    if str(model_config.dtype).removeprefix("torch.") != "bfloat16":
        raise ValueError("The native GDN producer requires bfloat16 model dtype")
    gdn_config = model_config.get_gdn_config()
    if gdn_config is None or model_config.get_num_gdn_layers() <= 0:
        raise ValueError("GDN profiler requires an enabled GDN model")
    gdn_config.get_state_layout(tensor_parallel_size=args.tensor_parallel_size)
    profile_inputs = build_profile_inputs(args)
    if not profile_inputs:
        raise ValueError("GDN profiling campaign must contain workloads")
    for profile_input in profile_inputs:
        profile_input.validate_capacity(
            max_batch_size=args.max_batch_size, max_model_len=args.max_model_len,
        )
    # Keep vLLM imports behind the actual producer construction.  This module
    # remains importable for CPU-side CLI planning and schema tests.
    output_path = Path(build_profiling_output_path(
        output_root=args.output_dir,
        profiling_type="compute",
        hardware=args.device,
        model_name=args.model,
        op_name="gdn",
    ))
    suppressed_paths = (output_path, sidecar_path_for(output_path))
    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    ensure_unverified_runtime_output_allowed(
        suppressed_paths, allow_unverified_runtime=allow_unverified
    )
    physical_rank = int(os.environ.get("RANK", "0"))
    try:
        check_vllm_version(args.vllm_version)
    except Exception as exc:
        if allow_unverified:
            if physical_rank == 0:
                write_unverified_debug_quarantine(
                    target_path=output_path,
                    default_stem=output_path.stem,
                    vllm_version_label=args.vllm_version,
                    producer_family="gdn_attention",
                    op_family="gdn_attention",
                    execution_mode="native",
                    executed_provider="vllm_rocm_aiter_triton_dispatch",
                    errors=(str(exc),),
                    suppressed_production_paths=suppressed_paths,
                )
            return
        raise
    from frontier.profiling.attention.gdn.vllm_wrapper import VllmQwen35GDNWrapper

    rows = []
    topology = LaunchTopology(
        launcher="torchrun" if args.tensor_parallel_size > 1 else "single_process",
        world_size=max(1, int(args.tensor_parallel_size)),
        nnodes=1,
        nproc_per_node=max(1, int(args.tensor_parallel_size)),
        tp_size=max(1, int(args.tensor_parallel_size)),
    )
    validated_receipts = ()
    with VllmQwen35GDNWrapper(
        frontier_model_config=model_config,
        model_path=args.model_path,
        device_name=args.device,
        profile_method=args.profile_method,
        max_model_len=args.max_model_len,
        max_batch_size=args.max_batch_size,
        tensor_parallel_size=args.tensor_parallel_size,
    ) as wrapper:
        writer_rank = wrapper.rank == 0
        try:
            gathered = wrapper.attest_runtime(
                vllm_version=args.vllm_version,
                allow_unverified_runtime=allow_unverified,
            )
        except Exception as exc:
            if allow_unverified:
                if writer_rank:
                    write_unverified_debug_quarantine(
                        target_path=output_path,
                        default_stem=output_path.stem,
                        vllm_version_label=args.vllm_version,
                        producer_family="gdn_attention",
                        op_family="gdn_attention",
                        execution_mode="native",
                        executed_provider=(
                            "vllm_rocm_aiter_triton_dispatch"
                            if getattr(wrapper, "use_aiter_dispatch", False)
                            else "vllm_rocm_standard_dispatch"
                        ),
                        errors=(str(exc),),
                        suppressed_production_paths=suppressed_paths,
                        launch_topology=topology,
                    )
                return
            raise
        errors = [err for _, err in gathered if err is not None]
        if errors or any(receipt is None for receipt, _ in gathered):
            if allow_unverified:
                if writer_rank:
                    write_unverified_debug_quarantine(
                        target_path=output_path,
                        default_stem=output_path.stem,
                        vllm_version_label=args.vllm_version,
                        producer_family="gdn_attention",
                        op_family="gdn_attention",
                        execution_mode="native",
                        executed_provider=(
                            "vllm_rocm_aiter_triton_dispatch"
                            if getattr(wrapper, "use_aiter_dispatch", False)
                            else "vllm_rocm_standard_dispatch"
                        ),
                        errors=tuple(errors) or ("Missing worker attestation receipt",),
                        suppressed_production_paths=suppressed_paths,
                        launch_topology=topology,
                    )
                return
            raise RuntimeError(f"GDN worker attestation failed: {errors}")

        payloads = [receipt for receipt, _ in gathered if receipt is not None]
        if writer_rank:
            validated_receipts, qpath = validate_worker_payloads_or_quarantine(
                payloads,
                allow_unverified_runtime=allow_unverified,
                target_path=output_path,
                default_stem=output_path.stem,
                vllm_version_label=args.vllm_version,
                platform="rocm",
                producer_family="gdn_attention",
                op_family="gdn_attention",
                execution_mode="native",
                launch_topology=topology,
                suppressed_production_paths=suppressed_paths,
                allow_shared_device_uuid=(int(args.tensor_parallel_size) == 1),
            )
            if qpath is not None:
                return
        else:
            try:
                validate_worker_payloads_or_quarantine(
                    payloads,
                    allow_unverified_runtime=False,
                    target_path=output_path,
                    default_stem=output_path.stem,
                    vllm_version_label=args.vllm_version,
                    platform="rocm",
                    producer_family="gdn_attention",
                    op_family="gdn_attention",
                    execution_mode="native",
                    launch_topology=topology,
                    allow_shared_device_uuid=(int(args.tensor_parallel_size) == 1),
                )
            except Exception:
                if allow_unverified:
                    return
                raise

        for profile_input in profile_inputs:
            rows.append(
                wrapper.profile(
                    profile_input,
                    warmup_iterations=args.warmup_iterations,
                    profile_iterations=args.profile_iterations,
                )
            )

    if not writer_rank:
        return

    dataframe = pd.DataFrame(rows)
    dataframe = (
        pd.json_normalize(dataframe["time_stats"])
        .add_prefix("time_stats.")
        .join(dataframe.drop(columns=["time_stats"]))
    )
    validate_attention_profiling_dataframe(
        dataframe,
        GATED_DELTA_NET_ATTENTION_FAMILY,
        measurement_type=dataframe["measurement_type"].iloc[0],
    )
    output_target = Path(output_path)
    publisher = StagedGenerationPublisher(output_target.parent, "gdn_attention")
    staged_csv = publisher.register_artifact(
        output_target.name,
        output_target.name,
        measurement_type.value,
        flat_path=output_target,
    )
    dataframe.to_csv(staged_csv, index=False)
    flat_sidecar = sidecar_path_for(output_target)
    staged_sidecar = publisher.staged_path(flat_sidecar.name)
    provenance_env, written_sidecar = write_verified_provenance_sidecar(
        primary_artifact_path=staged_csv,
        artifact_paths=(staged_csv,),
        vllm_version_label=args.vllm_version,
        platform="rocm",
        op_family="gdn_attention",
        producer_family="gdn_attention",
        execution_mode="native",
        measurement_family=measurement_type.value,
        launch_topology=topology,
        participant_receipts=validated_receipts,
        device_sku=args.device,
        model_name=args.model,
        quant_signature=model_config.get_quant_signature(),
        allow_shared_device_uuid=(int(args.tensor_parallel_size) == 1),
        v1_sidecar={
            "model_name": args.model,
            "device": args.device,
            "tensor_parallel_size": int(args.tensor_parallel_size),
            "measurement_type": measurement_type.value,
        },
        sidecar_output_path=staged_sidecar,
    )
    publisher.register_mirror(written_sidecar.name, flat_sidecar)
    publisher.commit(
        provenance=provenance_env,
        expected_cases=(f"{args.model}:{measurement_type.value}",),
    )
    print(f"Wrote {len(dataframe)} GDN profiling rows to {output_path}")


if __name__ == "__main__":
    main()
