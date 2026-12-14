"""Check attention and kernel-gap RPC payloads in the vLLM 0.28 image without GPUs.

Run from the repository root with PYTHONPATH=. and --output /scratch/result.json.
The check captures production caller requests without starting LLM, resolves the
real extension and checks the image's safe serializer. Worker initialization,
attention kernels and live measurement results remain outside this CPU check.
Both worker extensions must be integrated in the checkout before running it.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


class CapturedRPC(Exception):
    """Stop the production caller at the engine transport boundary."""


def check(output: Path, report: dict) -> None:
    import torch
    import vllm
    from vllm import envs
    from vllm.utils.import_utils import resolve_obj_by_qualname
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder, UtilityResult
    from vllm.v1.worker.worker_base import WorkerWrapperBase

    from frontier.profiling.attention.runners import native
    from frontier.profiling.other_overhead.kernel_gap import main as kernel_gap
    from frontier.profiling.attention.standalone.attention_input import AttentionInput
    from frontier.profiling.attention.standalone.true_mixed_batch_input import TrueMixedBatchInput

    report.update(vllm_version=vllm.__version__, torch_version=torch.__version__,
                  insecure_serialization=envs.VLLM_ALLOW_INSECURE_SERIALIZATION)
    assert vllm.__version__.split("+")[0] == "0.28.0", vllm.__version__
    assert not envs.VLLM_ALLOW_INSECURE_SERIALIZATION, "Safe serialization must be the default"
    assert not torch.cuda.is_initialized(), "CUDA was initialized before the check"
    encoder, decoder = MsgpackEncoder(), MsgpackDecoder()
    rejected = []
    for callback in (native.prepare_worker, native.measure_worker,
                     kernel_gap._attest_kernel_gap_vllm_worker):
        try:
            encoder.encode([callback, (), {}])
        except TypeError as exc:
            assert "not serializable" in str(exc), str(exc)
            rejected.append({"callable": callback.__name__, "error": str(exc)})
        else:
            raise AssertionError(f"Callable unexpectedly serialized: {callback.__name__}")
    report["old_callable_rejections"] = rejected

    requests, engine_configs = [], []

    class Engine:
        def __init__(self, **kwargs):
            engine_configs.append(kwargs)
            self.llm_engine = SimpleNamespace(engine_core=SimpleNamespace(shutdown=lambda: None))

        def collective_rpc(self, method, args):
            requests.append([method, args, {}])
            raise CapturedRPC

    args = SimpleNamespace(
        output_dir=str(output.parent / "native_rpc_inputs"), allow_unverified_runtime=True,
        vllm_version="v0.28.0", attention_backend="FLASH_ATTN", profile_method="cuda_event",
        max_batch_size=4, max_model_len=128, block_size=16)
    items = [AttentionInput(16, 0, 1, True), AttentionInput(0, 16, 2, False),
             TrueMixedBatchInput([8], [16], [32])]
    # Intercept the lazy LLM export before build_engine can construct a real engine.
    with patch.dict(vllm.__dict__, {"LLM": Engine}):
        for model in ("llama3.1-8b", "qwen3-a3b-30b-moe"):
            try:
                native.prepare_collection(args, model, 1, "bf16", items, {})
            except CapturedRPC:
                pass
            else:
                raise AssertionError("prepare_collection did not reach collective_rpc")
    configured_extensions = {config["worker_extension_cls"] for config in engine_configs}
    assert configured_extensions == {
        "frontier.profiling.attention.runners.native.NativeAttentionWorkerExtension"}
    qualname = configured_extensions.pop()
    extension = resolve_obj_by_qualname(qualname)
    assert extension is native.NativeAttentionWorkerExtension
    report["extension_qualname"] = qualname

    for method in ("cuda_event", "record_function"):
        args.profile_method = method
        for item in items:
            state = {"native_engine": Engine(), "native_num_blocks": 32}
            try:
                native.profile_model(args, "llama3.1-8b", 1, [item], 32, "bf16", None, state)
            except CapturedRPC:
                pass
            else:
                raise AssertionError("profile_model did not reach collective_rpc")
    assert len(requests) == 8
    wrapper = WorkerWrapperBase()
    wrapper.worker = extension()
    decoded_requests = []
    for request in requests:
        assert isinstance(request[0], str)
        decoded = decoder.decode(encoder.encode(request))
        assert decoded == json.loads(json.dumps(request))
        # Exercise the actual wrapper's attribute forwarding without GPU methods.
        method = getattr(wrapper, decoded[0])
        assert method.__func__ is getattr(extension, decoded[0])
        inspect.signature(method).bind(*decoded[1], **decoded[2])
        decoded_requests.append(decoded)
    report["attention_caller_requests"] = decoded_requests

    gap_qualname = (
        "frontier.profiling.other_overhead.kernel_gap.main.KernelGapWorkerExtension")
    gap_extension = resolve_obj_by_qualname(gap_qualname)
    assert gap_extension is kernel_gap.KernelGapWorkerExtension
    gap_request = ["attest_kernel_gap_runtime", ["v0.28.0"], {}]
    gap_decoded = decoder.decode(encoder.encode(gap_request))
    assert gap_decoded == gap_request
    wrapper.worker = gap_extension()
    gap_method = getattr(wrapper, gap_decoded[0])
    assert gap_method.__func__ is gap_extension.attest_kernel_gap_runtime
    inspect.signature(gap_method).bind(*gap_decoded[1], **gap_decoded[2])
    report["kernel_gap_declared_request"] = {
        "extension_qualname": gap_qualname, "request": gap_decoded}

    # Synthetic transport examples, not observations from GPU preparation/timing.
    payloads = [
        {"receipt": {"global_rank": 0, "worker_kind": "process_pool_worker"},
         "executor_backend": "mp", "world_size": 1, "num_blocks": 32, "block_size": 16},
        {"worker_receipt": {"global_rank": 0}, "executor_backend": "mp"},
        {"time_stats": {"attn_decode": {"min": 0.1, "max": 0.1, "mean": 0.1,
            "median": 0.1, "std": 0.0, "count": 5, "kernel_count": 2}},
         "execution_form": "cuda_graph", "trace_path": None, "worker_rank": 0},
    ]
    result_decoder = MsgpackDecoder(UtilityResult)
    for payload in payloads:
        assert result_decoder.decode(encoder.encode(UtilityResult(payload))).result == payload
    report["synthetic_result_roundtrips"] = len(payloads)
    assert not torch.cuda.is_initialized(), "Check initialized CUDA"
    report["cuda_initialized"] = False
    report["limits"] = [
        "LLM was replaced only at construction; requests came from real prepare_collection/profile_model.",
        "WorkerWrapperBase attribute forwarding and method signatures checked; init_worker and GPU methods not executed.",
        "Kernel-gap request is the declared v0.28 method contract; its caller was not executed. v0.10 is not checked.",
        "Results are synthetic JSON payloads; live receipts, timing values and kernels require GPU verification.",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="JSON report path")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    report = {"status": "FAIL", "scope": "vllm_028_rpc_cpu", "python": sys.version}
    try:
        check(args.output, report)
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    else:
        report["status"] = "PASS"
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['status']}: {args.output}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
