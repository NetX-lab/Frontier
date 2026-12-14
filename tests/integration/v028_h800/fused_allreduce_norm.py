"""Issue the two eager Qwen prefill signatures once each under Kineto (no timing rows)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from expert_parallel.trace import _correlated_kernels
from frontier.profiling.common.trace.device_activity import _cpu_scope
from frontier.profiling.common.trace.kernel_trace import load_trace_events
from frontier.profiling.common.vllm_compat import check_vllm_version


OP = "vllm::flashinfer_trtllm_fused_allreduce_norm"
SHAPE = (512, 2048)
EPS = 1e-6
MAX_TOKENS = {2: 4096, 4: 512}  # prefill_signatures.json, not the activation row count


def operands(tp, rank, explicit):
    # Small binary fractions make every intermediate sum exactly representable in BF16.
    def activation(r):
        values = np.random.default_rng(r).integers(-16, 17, SHAPE, dtype=np.int16).astype(np.float32) / 16
        values[0] *= 2**-10  # Make epsilon observable above BF16 rounding in this row.
        return values

    x = activation(rank)
    residual = np.zeros_like(x) if explicit else activation(tp)
    gamma = np.resize(np.array([0.5, 1, 2], dtype=np.float32), SHAPE[1])
    summed = sum(activation(r) for r in range(tp)) + residual
    norm = summed / np.sqrt(np.mean(summed**2, axis=1, keepdims=True) + EPS) * gamma
    return (x, residual, gamma), (summed, norm)


def arguments(tp, x, residual, gamma, norm_out):
    return (x, residual, gamma, EPS, tp, True, True, MAX_TOKENS[tp], 1,
            norm_out, None, None, None, 0.0)


def trace_signature(events):
    op, = [e for e in events if e.get('cat') == 'cpu_op' and e['name'] == OP]
    owner = _cpu_scope(op)
    launches = [e for e in events if e.get('cat') in ('cuda_runtime', 'cuda_driver')
                and 'LaunchKernel' in e['name'] and owner.contains(_cpu_scope(e))]
    kernels = _correlated_kernels(events)
    if not kernels or any(op not in k.get('_cpu_events', []) for k in kernels):
        raise ValueError('Missing kernels or a kernel outside the single profiled native call')
    if {e['args']['correlation'] for e in launches} != {k['args']['correlation'] for k in kernels}:
        raise ValueError('Incomplete kernel launch correlation')
    kernels.sort(key=lambda k: (k['_launch']['ts'], k['ts']))
    fields = ('Input Dims', 'Input Strides', 'Input type', 'Concrete Inputs')
    return dict(operator=op['name'], operator_args={k: op['args'][k] for k in fields},
                correlated_kernels=[k['name'] for k in kernels])


def tensor_info(t):
    return dict(ptr=t.data_ptr(), dtype=str(t.dtype), shape=list(t.shape), stride=list(t.stride()))


def qualify(torch, fusion, group, device, output, tp, explicit, runtime):
    inputs, (summed, norm) = operands(tp, group.rank_in_group, explicit)

    def fresh():
        x, residual, gamma = (torch.from_numpy(a).to(device=device, dtype=torch.bfloat16) for a in inputs)
        out = torch.full_like(x, float('nan')) if explicit else None
        return arguments(tp, x, residual, gamma, out)

    issue = fusion.flashinfer_trtllm_fused_allreduce_norm
    issue(*fresh())  # Workspace creation and JIT outside the trace.
    args = fresh()
    torch.cuda.synchronize()
    group.barrier()
    bindings = {}
    native = fusion.flashinfer_comm.allreduce_fusion

    def observe(**kw):
        for name in ('input', 'residual_in', 'rms_gamma', 'residual_out', 'norm_out'):
            bindings[name] = tensor_info(kw[name])
        bindings['workspace_backend'] = kw['workspace'].backend
        bindings['use_oneshot'] = kw['use_oneshot']
        return native(**kw)

    with patch.object(fusion.flashinfer_comm, 'allreduce_fusion', observe), torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
    ) as profile:
        issue(*args)
        torch.cuda.synchronize()

    stem = output / f"tp{tp}-rank{group.rank_in_group}-{'explicit' if explicit else 'absent'}"
    trace = stem.with_suffix('.trace.json')
    profile.export_chrome_trace(str(trace))
    signature = trace_signature(load_trace_events(trace))
    x, residual, gamma = args[:3]
    residual_out, norm_out = (x, args[9]) if explicit else (residual, x)
    expected_bindings = dict(input=x, residual_in=residual, rms_gamma=gamma,
                             residual_out=residual_out, norm_out=norm_out)
    aliases_ok = all(bindings[name]['ptr'] == tensor.data_ptr() for name, tensor in expected_bindings.items())
    actual_sum, actual_norm = [t.float().cpu().numpy() for t in (residual_out, norm_out)]
    checks = dict(aliases=aliases_ok, residual_sum=np.array_equal(actual_sum, summed),
                  weighted_rmsnorm=np.allclose(actual_norm, norm, rtol=2**-7, atol=0))
    error = float(np.max(np.abs(actual_norm - norm)))
    result = dict(**runtime, **signature, trace=trace.name, bindings=bindings, checks=checks,
                  norm_max_abs_error=error if np.isfinite(error) else None)
    stem.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')
    if not all(checks.values()):
        raise ValueError(f'{stem}: {checks}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tp', type=int, required=True, choices=MAX_TOKENS)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tp = args.tp
    if int(os.environ['WORLD_SIZE']) != tp or int(os.environ['LOCAL_WORLD_SIZE']) != tp:
        parser.error('Requires single-node torchrun with --nproc-per-node equal to --tp')
    check_vllm_version('v0.28.0')
    import torch
    import vllm
    import flashinfer
    from vllm import envs
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as ps
    from vllm.v1.worker.gpu_worker import init_worker_distributed_environment

    if envs.VLLM_FLASHINFER_ALLREDUCE_BACKEND != 'auto':
        raise ValueError('D29 requires the default FlashInfer allreduce backend selection')
    rank, local = (int(os.environ[k]) for k in ('RANK', 'LOCAL_RANK'))
    device = torch.device('cuda', local)
    torch.cuda.set_device(device)
    config = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=tp, enable_expert_parallel=True,
                                                        distributed_executor_backend='external_launcher'))
    with set_current_vllm_config(config):
        init_worker_distributed_environment(config, rank, 'env://', local)
        from vllm.compilation.passes.fusion import allreduce_rms_fusion as fusion
        from vllm.distributed.device_communicators.flashinfer_all_reduce import destroy_fi_ar_workspace
        group = ps.get_tp_group()
        if list(group.ranks) != list(range(tp)):
            raise ValueError(f'Unexpected native TP group: {group.ranks}')
        args.output.mkdir(parents=True, exist_ok=True)
        runtime = dict(vllm=vllm.__version__, torch=torch.__version__, flashinfer=flashinfer.__version__,
                       gpu=torch.cuda.get_device_name(device), rank=rank, tp_ranks=list(group.ranks),
                       backend_selection=envs.VLLM_FLASHINFER_ALLREDUCE_BACKEND)
        for explicit in (True, False):
            qualify(torch, fusion, group, device, args.output, tp, explicit, runtime)
        destroy_fi_ar_workspace()
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


if __name__ == '__main__':
    main()
