import argparse
from dataclasses import replace
import datetime
import gc
import json
import os
from itertools import product
from pathlib import Path
from typing import Any, List, Sequence

import pandas as pd

from frontier.profiling.common.offline_provenance import (
    RawInputSpec,
    ValidatedOfflineLineage,
    add_parent_evidence_arguments,
    extract_probe_log_metadata,
    quarantine_or_raise,
    validate_offline_lineage,
    write_offline_provenance_sidecar,
)
from frontier.profiling.common.version_args import add_vllm_version_argument, resolve_output_root
from frontier.profiling.common.worker_attestation import (
    ensure_unverified_runtime_output_allowed,
    sidecar_path_for,
    validate_worker_payloads_or_quarantine,
    write_unverified_debug_quarantine,
    write_verified_provenance_sidecar,
)
from frontier.provenance import StagedGenerationPublisher, atomic_write_text
from frontier.provenance.contract import LaunchTopology
from frontier.provenance.envelope import ExtrapolationMetadata, least_trusted_status
from frontier.config.precision_type import PrecisionType
from frontier.logger import init_logger
from frontier.profiling.cpu_overhead.analytical import (
    extrapolate_cpu_overhead_for_missing_tp,
)
from frontier.profiling.cpu_overhead.backends.factory import (
    create_cpu_overhead_backend,
    get_available_cpu_overhead_backends,
)
from frontier.profiling.cpu_overhead.backends.base_backend import (
    BaseCpuOverheadProfilerBackend,
)
from frontier.profiling.cpu_overhead.planning import (
    get_cpu_overhead_batch_sizes_to_profile,
    resolve_single_node_tp_plan,
)
from frontier.profiling.cpu_overhead.validation import validate_cpu_overhead_dataframe

logger = init_logger(__name__)


def _require_tqdm():
    try:
        from tqdm import tqdm  # pylint: disable=import-outside-toplevel
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "CPU overhead profiling requires 'tqdm'. Install tqdm before profiling."
        ) from exc
    return tqdm


def parse_args(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description="CPU Overhead Profiling")
    add_vllm_version_argument(parser)
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for profiling results",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=[
            "internlm/internlm-20b",
            "Qwen/Qwen-72B",
            "meta-llama/Llama-2-7b-hf",
            "codellama/CodeLlama-34b-Instruct-hf",
            "meta-llama/Llama-2-70b-hf",
        ],
        help="Models to profile",
    )
    parser.add_argument(
        "--num_tensor_parallel_workers",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="Number of tensor parallel workers to profile",
    )
    parser.add_argument(
        "--max_batch_size",
        type=int,
        default=128,
        help="Maximum batch size to profile",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="FP16",
        choices=[p.name for p in PrecisionType],
        help="Profiling precision type (default: %(default)s)",
    )
    parser.add_argument(
        "--batch_sizes",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Optional explicit batch sizes for profiling. When provided, "
            "--max_batch_size is ignored."
        ),
    )
    parser.add_argument(
        "--dtype",
        dest="precision",
        type=str,
        choices=[p.name for p in PrecisionType],
        help="Alias for --precision.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="sarathi",
        choices=list(get_available_cpu_overhead_backends()),
        help="CPU overhead profiling backend (default: %(default)s).",
    )
    parser.add_argument(
        "--single_node_gpu_capacity",
        type=int,
        default=None,
        help=(
            "Override local single-node GPU capacity used for TP planning. "
            "By default, backend runtime will auto-detect."
        ),
    )
    parser.add_argument(
        "--enable_analytical_tp_modeling",
        action="store_true",
        help=(
            "Enable analytical TP extrapolation when requested TP degree exceeds "
            "single-node measurable capacity."
        ),
    )
    parser.add_argument(
        "--vllm_cpu_overhead_input_file",
        type=str,
        default=None,
        help=(
            "Replay input file (.json/.jsonl) for --backend vllm. "
            "Required when backend=vllm."
        ),
    )
    parser.add_argument(
        "--parent_evidence",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Optional parent provenance or engine-identity JSON file(s) from the "
            "original recording run for --backend vllm."
        ),
    )
    parser.add_argument(
        "--parent_input_sha256",
        type=str,
        default=None,
        help=(
            "Optional expected SHA-256 hex digest of --vllm_cpu_overhead_input_file "
            "for offline --backend vllm replay verification."
        ),
    )
    add_parent_evidence_arguments(
        parser,
        include_expected_nodes=True,
        include_expected_cells=True,
    )
    args = parser.parse_args(argv)
    if args.vllm_cpu_overhead_input_file is not None and not args.vllm_cpu_overhead_input_file.strip():
        parser.error("--vllm_cpu_overhead_input_file must not be empty")
    if args.backend != "vllm" and (args.parent_evidence is not None or args.parent_input_sha256 is not None):
        parser.error("--parent_evidence and --parent_input_sha256 require --backend vllm")
    if args.parent_evidence is not None and any(not path.strip() for path in args.parent_evidence):
        parser.error("--parent_evidence entries must be non-empty paths")
    if args.parent_input_sha256 is not None:
        digest = args.parent_input_sha256.strip()
        if len(digest) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in digest):
            parser.error("--parent_input_sha256 must be a 64-character hex digest")
        args.parent_input_sha256 = digest.lower()

    args.default_output = args.output_dir is None
    args.output_dir = (
        f"{resolve_output_root(args)}/cpu_overhead/"
        f"{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    )

    return args


class _CpuOverheadQuarantined(Exception):
    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(str(path))


def profile_model(
    model_name: str,
    batch_sizes_to_profile: List[int],
    tensor_parallel_degrees: List[int],
    output_dir: str,
    pbar: Any,
    precision: str,
    backend: BaseCpuOverheadProfilerBackend,
    single_node_gpu_capacity: int | None,
    enable_analytical_tp_modeling: bool,
    *,
    vllm_version: str | None = None,
    allow_unverified_runtime: bool = False,
    suppressed_paths: tuple[Path, ...] = (),
    offline_lineage: ValidatedOfflineLineage | None = None,
) -> dict:
    measurable_tp_degrees, missing_tp_degrees = resolve_single_node_tp_plan(
        requested_tp_degrees=tensor_parallel_degrees,
        single_node_gpu_capacity=single_node_gpu_capacity,
    )
    if missing_tp_degrees and not enable_analytical_tp_modeling:
        raise ValueError(
            "Requested TP degrees exceed single-node measurable capacity. "
            f"missing_tp_degrees={missing_tp_degrees}, "
            f"single_node_gpu_capacity={single_node_gpu_capacity}. "
            "Either reduce --num_tensor_parallel_workers or set "
            "--enable_analytical_tp_modeling."
        )
    if not measurable_tp_degrees:
        raise ValueError(
            "No measurable TP degree remains for CPU overhead profiling. "
            "Provide at least one TP degree within single-node capacity."
        )

    results = []
    csv_path = Path(output_dir) / model_name / "cpu_overhead.csv"
    last_validated_receipts = ()
    last_topology: LaunchTopology | None = None

    for tensor_parallel_degree in measurable_tp_degrees:
        for batch_index, batch_size in enumerate(batch_sizes_to_profile):
            runner = None
            if backend.name != "vllm":
                runner = backend.create_runner(
                    model_name,
                    batch_size,
                    tensor_parallel_degree,
                    output_dir,
                    precision,
                )
                if vllm_version is not None and hasattr(backend, "attest_runner"):
                    last_topology = LaunchTopology(
                        launcher="ray",
                        world_size=1,
                        nnodes=1,
                        nproc_per_node=1,
                        tp_size=max(1, int(tensor_parallel_degree)),
                        logical_tp_emulation=(int(tensor_parallel_degree) > 1),
                    )
                    try:
                        payload = backend.attest_runner(runner, vllm_version=vllm_version)
                    except Exception as exc:
                        if allow_unverified_runtime:
                            qpath = write_unverified_debug_quarantine(
                                target_path=csv_path,
                                default_stem="cpu_overhead",
                                vllm_version_label=vllm_version,
                                producer_family="cpu_overhead",
                                op_family="cpu_overhead",
                                execution_mode="native",
                                executed_provider=backend.name,
                                errors=(str(exc),),
                                suppressed_production_paths=(csv_path, sidecar_path_for(csv_path), *suppressed_paths),
                                launch_topology=last_topology,
                            )
                            raise _CpuOverheadQuarantined(qpath) from exc
                        raise
                    last_validated_receipts, qpath = validate_worker_payloads_or_quarantine(
                        [payload],
                        allow_unverified_runtime=allow_unverified_runtime,
                        target_path=csv_path,
                        default_stem="cpu_overhead",
                        vllm_version_label=vllm_version,
                        platform="cpu",
                        producer_family="cpu_overhead",
                        op_family="cpu_overhead",
                        execution_mode="native",
                        launch_topology=last_topology,
                        suppressed_production_paths=(csv_path, sidecar_path_for(csv_path), *suppressed_paths),
                        allow_shared_device_uuid=True,
                    )
                    if qpath is not None:
                        raise _CpuOverheadQuarantined(qpath)
            try:
                if runner is None:
                    runner = backend.create_runner(
                        model_name,
                        batch_size,
                        tensor_parallel_degree,
                        output_dir,
                        precision,
                    )
                results.append(backend.run_runner(runner))
                del runner
                # trigger garbage collection
                gc.collect()
            except Exception as e:
                logger.error(
                    f"Failed to run {model_name}_{batch_size}_{tensor_parallel_degree} due to {e}"
                )
                # update progress bar
                pbar.update(len(batch_sizes_to_profile) - batch_index)
                break

            pbar.update(1)

    if not results:
        raise ValueError(
            "CPU overhead profiling produced no measured rows. "
            f"model_name={model_name}, measurable_tp_degrees={measurable_tp_degrees}."
        )

    df = pd.DataFrame(results)
    df["profiling_precision"] = precision
    if "cpu_overhead_source" not in df.columns:
        df["cpu_overhead_source"] = "measured"
    if missing_tp_degrees:
        logger.warning(
            "Applying analytical TP modeling for missing TP degrees %s "
            "(single-node measurable TP degrees: %s).",
            missing_tp_degrees,
            measurable_tp_degrees,
        )
        df = extrapolate_cpu_overhead_for_missing_tp(
            measured_df=df,
            target_tp_degrees=tensor_parallel_degrees,
        )
    df = validate_cpu_overhead_dataframe(df, expected_precision=precision)
    if backend.name == "vllm" and offline_lineage is not None:
        extrap_rows = df[df["cpu_overhead_source"] == "analytical_tp_scaling"]
        extrap_count = int(len(extrap_rows))
        if extrap_count > 0:
            extrap_meta = ExtrapolationMetadata(
                has_extrapolated_rows=True,
                extrapolated_row_count=extrap_count,
                extrapolation_method="analytical_tp_scaling",
                extrapolated_keys=tuple(f"tp={int(tp)}" for tp in sorted(missing_tp_degrees)),
            )
            effective_status = least_trusted_status(
                (offline_lineage.verification_status, "extrapolated")
            )
        else:
            extrap_meta = ExtrapolationMetadata()
            effective_status = offline_lineage.verification_status
        final_lineage = replace(
            offline_lineage,
            verification_status=effective_status,
            extrapolation=extrap_meta,
        )
        publisher = StagedGenerationPublisher(csv_path.parent, "cpu_overhead")
        staged_csv = publisher.register_artifact(
            csv_path.name,
            csv_path.name,
            "VLLM_CPU_OVERHEAD_REPLAY",
            flat_path=csv_path,
        )
        df.to_csv(staged_csv)
        flat_sidecar = sidecar_path_for(csv_path)
        staged_sidecar = publisher.staged_path(flat_sidecar.name)
        provenance_env, written_sidecar = write_offline_provenance_sidecar(
            primary_artifact_path=staged_csv,
            artifact_paths=(staged_csv,),
            lineage=final_lineage,
            producer_family="cpu_overhead",
            op_family="cpu_overhead",
            executed_provider="vllm_cpu_replay",
            measurement_family="VLLM_CPU_OVERHEAD_REPLAY",
            model_name=model_name,
            v1_sidecar={
                "model_name": model_name,
                "precision": precision,
                "backend": backend.name,
                "extrapolated_row_count": extrap_count,
                "engine_fingerprint": final_lineage.declared_instrumentation.engine_fingerprint,
            },
            sidecar_output_path=staged_sidecar,
        )
        publisher.register_mirror(written_sidecar.name, flat_sidecar)
        publisher.commit(
            provenance=provenance_env,
            expected_cases=tuple(f"{model_name}:tp{int(tp)}" for tp in sorted(tensor_parallel_degrees)),
            allow_extrapolated=(
                provenance_env.verification_status == "extrapolated"
                or provenance_env.extrapolation.has_extrapolated_rows
            ),
        )
        return

    if backend.name != "vllm" and vllm_version is not None and last_validated_receipts and last_topology is not None:
        publisher = StagedGenerationPublisher(csv_path.parent, "cpu_overhead")
        staged_csv = publisher.register_artifact(
            csv_path.name,
            csv_path.name,
            "SARATHI_CPU_OVERHEAD",
            flat_path=csv_path,
        )
        df.to_csv(staged_csv)
        flat_sidecar = sidecar_path_for(csv_path)
        staged_sidecar = publisher.staged_path(flat_sidecar.name)
        provenance_env, written_sidecar = write_verified_provenance_sidecar(
            primary_artifact_path=staged_csv,
            artifact_paths=(staged_csv,),
            vllm_version_label=vllm_version,
            platform="cpu",
            op_family="cpu_overhead",
            producer_family="cpu_overhead",
            execution_mode="native",
            measurement_family="SARATHI_CPU_OVERHEAD",
            launch_topology=last_topology,
            participant_receipts=last_validated_receipts,
            device_sku="cpu",
            model_name=model_name,
            allow_shared_device_uuid=True,
            v1_sidecar={
                "model_name": model_name,
                "precision": precision,
                "backend": backend.name,
            },
            sidecar_output_path=staged_sidecar,
        )
        publisher.register_mirror(written_sidecar.name, flat_sidecar)
        publisher.commit(
            provenance=provenance_env,
            expected_cases=tuple(f"{model_name}:tp{int(tp)}" for tp in sorted(tensor_parallel_degrees)),
        )
    else:
        atomic_write_text(csv_path, df.to_csv())


def _extract_vllm_replay_inline_metadata(input_path: Path) -> list[dict[str, Any]]:
    if not input_path.is_file():
        return []
    if input_path.suffix == ".jsonl":
        _, meta = extract_probe_log_metadata(input_path)
        return meta
    if input_path.suffix == ".json":
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        out: list[dict[str, Any]] = []
        if isinstance(payload, dict):
            if any(
                k in payload
                for k in (
                    "engine_fingerprint",
                    "declared_instrumentation",
                    "vllm_version_label",
                    "vllm_version",
                    "installed_vllm_version",
                    "runtime_versions",
                    "worker_receipts",
                )
            ):
                out.append(dict(payload, _source_path=str(input_path)))
            records = payload.get("records")
            if isinstance(records, list):
                for rec in records:
                    if isinstance(rec, dict) and any(
                        k in rec for k in ("engine_fingerprint", "vllm_version_label", "runtime_versions")
                    ):
                        out.append(dict(rec, _source_path=str(input_path)))
        elif isinstance(payload, list):
            for rec in payload:
                if isinstance(rec, dict) and any(
                    k in rec for k in ("engine_fingerprint", "vllm_version_label", "runtime_versions")
                ):
                    out.append(dict(rec, _source_path=str(input_path)))
        return out
    return []


def _validate_vllm_replay_parent_evidence(
    args: argparse.Namespace,
    *,
    suppressed_paths: tuple[Path, ...],
) -> ValidatedOfflineLineage | None:
    if args.backend != "vllm":
        return None
    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    target_path = Path(args.output_dir) / args.models[0] / "cpu_overhead.csv"
    try:
        for raw_path in args.parent_evidence or ():
            evidence_path = Path(raw_path)
            if not evidence_path.is_file():
                raise FileNotFoundError(f"Parent evidence file does not exist: {evidence_path}")
        if not args.vllm_cpu_overhead_input_file:
            raise ValueError(
                "CPU overhead backend 'vllm' requires --vllm_cpu_overhead_input_file."
            )
        input_path = Path(args.vllm_cpu_overhead_input_file)
        if not input_path.is_file():
            raise FileNotFoundError(
                f"vLLM CPU overhead input file does not exist: {input_path}"
            )
        expected_map = (
            {input_path: args.parent_input_sha256}
            if args.parent_input_sha256 is not None
            else None
        )
        inline_meta = _extract_vllm_replay_inline_metadata(input_path)
        return validate_offline_lineage(
            vllm_version_label=args.vllm_version,
            op_family="cpu_overhead",
            producer_family="cpu_overhead",
            executed_provider="vllm_cpu_replay",
            raw_inputs=(RawInputSpec(role="vllm_replay_input", path=input_path),),
            explicit_parent_evidence=args.parent_evidence,
            expected_input_sha256=expected_map,
            inline_engine_records=inline_meta,
            expected_nodes=getattr(args, "expected_nodes", None) or (),
            expected_cells=getattr(args, "expected_cells", None) or (),
            tp_size=max(int(tp) for tp in args.num_tensor_parallel_workers),
            require_cpu_probe=True,
        )
    except (ValueError, FileNotFoundError) as exc:
        qpath = quarantine_or_raise(
            allow_unverified_runtime=allow_unverified,
            error=exc,
            target_path=target_path,
            default_stem="cpu_overhead",
            vllm_version_label=args.vllm_version,
            producer_family="cpu_overhead",
            op_family="cpu_overhead",
            executed_provider="vllm_cpu_replay",
            suppressed_production_paths=suppressed_paths,
        )
        raise _CpuOverheadQuarantined(qpath) from exc


def main():
    args = parse_args()
    if args.default_output and os.path.exists(args.output_dir):
        raise FileExistsError(f"Output directory {args.output_dir} already exists")
    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    suppressed_paths = tuple(
        p
        for m in args.models
        for p in (
            Path(args.output_dir) / m / "cpu_overhead.csv",
            sidecar_path_for(Path(args.output_dir) / m / "cpu_overhead.csv"),
        )
    )
    ensure_unverified_runtime_output_allowed(
        [args.output_dir, *suppressed_paths], allow_unverified_runtime=allow_unverified
    )
    try:
        offline_lineage = _validate_vllm_replay_parent_evidence(
            args, suppressed_paths=suppressed_paths
        )
    except _CpuOverheadQuarantined:
        return
    backend = create_cpu_overhead_backend(
        args.backend,
        vllm_cpu_overhead_input_file=args.vllm_cpu_overhead_input_file,
    )
    backend.start()

    try:
        detected_single_node_capacity = backend.get_local_gpu_capacity()
        effective_single_node_capacity = (
            args.single_node_gpu_capacity
            if args.single_node_gpu_capacity is not None
            else detected_single_node_capacity
        )
        if (
            args.single_node_gpu_capacity is not None
            and detected_single_node_capacity is not None
            and args.single_node_gpu_capacity != detected_single_node_capacity
        ):
            logger.warning(
                "Overriding backend-detected single-node GPU capacity %s with CLI "
                "value %s.",
                detected_single_node_capacity,
                args.single_node_gpu_capacity,
            )

        if args.batch_sizes is not None:
            batch_sizes_to_profile = sorted(set(int(v) for v in args.batch_sizes))
            if not batch_sizes_to_profile:
                raise ValueError("--batch_sizes must contain at least one value.")
            if any(value <= 0 for value in batch_sizes_to_profile):
                raise ValueError(
                    "--batch_sizes values must be positive integers, "
                    f"got {batch_sizes_to_profile}"
                )
        else:
            batch_sizes_to_profile = get_cpu_overhead_batch_sizes_to_profile(args.max_batch_size)

        input_combos = product(
            args.models, args.num_tensor_parallel_workers, batch_sizes_to_profile
        )

        tqdm = _require_tqdm()
        pbar = tqdm(total=len(list(input_combos)))

        try:
            for model_name in args.models:
                profile_model(
                    model_name,
                    batch_sizes_to_profile,
                    args.num_tensor_parallel_workers,
                    args.output_dir,
                    pbar,
                    args.precision,
                    backend,
                    effective_single_node_capacity,
                    args.enable_analytical_tp_modeling,
                    vllm_version=args.vllm_version,
                    allow_unverified_runtime=allow_unverified,
                    suppressed_paths=suppressed_paths,
                    offline_lineage=offline_lineage,
                )
        except _CpuOverheadQuarantined:
            return
    finally:
        backend.stop()


if __name__ == "__main__":
    main()
