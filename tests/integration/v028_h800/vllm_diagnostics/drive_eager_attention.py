"""Fixed-image CPU preflight or one H200 observation; invoke as a module (see report)."""
import argparse
from inspect import signature
import json
import subprocess
from math import isfinite
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from frontier.profiling.attention.runners import native
from .eager_attention import EagerAttentionExtension, ROWS, check_layout, fixed_sources, operands, require

EXTENSION = EagerAttentionExtension.__module__ + '.EagerAttentionExtension'
PREPARE = ('v0.28.0', 'FLASH_ATTN', 'cuda_event')


def preflight():
    import torch
    from vllm.utils.import_utils import resolve_obj_by_qualname
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    sources = fixed_sources()
    require(resolve_obj_by_qualname(EXTENSION) is EagerAttentionExtension, 'Worker extension import failed')
    worker = EagerAttentionExtension()
    requests = [('frontier_attention_prepare', list(PREPARE))]
    for queries, cached in ROWS:
        requests.append(('frontier_eager_attention', [list(queries), list(cached)]))
        tensors = operands(torch.empty, sum(queries), device='cpu', dtype=torch.bfloat16)
        for name, tensor in zip(('query', 'key', 'value'), tensors):
            check_layout(name, tensor, sum(queries), 0)
    for method, args in requests:
        call = MsgpackDecoder().decode(MsgpackEncoder().encode([method, args, {}]))
        require(call == [method, args, {}], f'RPC round-trip failed: {method}')
        signature(getattr(worker, call[0])).bind(*call[1], **call[2])
    require(not torch.cuda.is_initialized(), 'CPU preflight initialized CUDA')
    return dict(status='IMAGE_PREFLIGHT_PASS', vllm_version='0.28.0', torch_version=str(torch.__version__),
                source_sha256=sources, extension=EXTENSION, requests=requests, cuda_initialized=False)


def observe(directory):
    import vllm

    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader'], text=True)
    require(len(gpu.splitlines()) == 1 and gpu.startswith('NVIDIA H200,'),
            'Observation requires exactly one visible H200')
    args = SimpleNamespace(output_dir=str(directory), max_model_len=8192, block_size=16)
    constructor = vllm.LLM

    def select_extension(**options):
        require(options['worker_extension_cls'] == native.__name__ + '.NativeAttentionWorkerExtension',
                'Native runner no longer uses the expected worker extension')
        return constructor(**dict(options, worker_extension_cls=EXTENSION))

    with patch.object(vllm, 'LLM', select_extension):
        llm = native.build_engine(args, 'llama3.1-8b', 1, 'bf16', 128)
    try:
        prepared, = llm.collective_rpc('frontier_attention_prepare', args=PREPARE)
        require(prepared['world_size'] == 1 and prepared['block_size'] == 16, 'Native topology mismatch')
        rows = []
        for (queries, cached), row in ROWS.items():
            result, = llm.collective_rpc('frontier_eager_attention', args=(list(queries), list(cached)))
            require(result['row'] == row and result['num_blocks'] == prepared['num_blocks'], 'Unexpected row')
            samples = result['samples']
            require(len(samples) >= native.MIN_TIMED_REPEATS and all(
                isfinite(s[k]) and s[k] > 0 for s in samples
                for k in ('control_ms', 'observed_ms', 'kv_write_ms', 'fa3_ms')), 'Invalid CUDA event durations')
            rows.append(result)
        return dict(status='OBSERVED_DIAGNOSTIC_ONLY', gpu=gpu.strip(), prepared=prepared, rows=rows)
    finally:
        llm.llm_engine.engine_core.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('image', 'observe'))
    parser.add_argument('directory', type=Path, help='New output directory')
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    result = preflight() if args.mode == 'image' else observe(args.directory)
    with (args.directory / 'receipt.json').open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
