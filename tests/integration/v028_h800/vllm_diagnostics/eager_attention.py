"""CUDA-event observations of the two D32 NONE inputs. No profiling table output."""
from contextlib import ExitStack, contextmanager, nullcontext
from hashlib import sha256
from importlib.metadata import version
from inspect import getfile, signature
from pathlib import Path
from unittest.mock import patch

from frontier.profiling.attention.runners.native import NativeAttentionWorkerExtension, make_common_metadata
from frontier.profiling.common.repeated_timing import MIN_TIMED_REPEATS


ROWS = {((512,), (0,)): 'step-1-none', ((1, 4095), (515, 0)): 'step-5-none'}
METHODS = ('do_kv_cache_update', 'forward')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def row_id(queries, cached):
    key = tuple(queries), tuple(cached)
    require(key in ROWS and all(type(n) is int for seq in key for n in seq),
            f'Not a D32 NONE geometry: {key}')
    return ROWS[key]


def fixed_sources():
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

    digests = {cls.__name__: sha256(Path(getfile(cls)).read_bytes()).hexdigest()
               for cls in (Attention, FlashAttentionImpl)}
    require(version('vllm') == '0.28.0' and digests == {
        'Attention': '64a1b218f04a7178d9d41c12fc6ae08f6cff648031bf118216019a48d15572c7',
        'FlashAttentionImpl': '44f4f0b560f0b09575d52a9e7a44f064bb600796079edd548aab2e21b4f31064',
    }, f'Unexpected vLLM {version("vllm")} sources: {digests}')
    return digests


def operands(randn, tokens, **options):
    query = randn((tokens, 32, 128), **options)
    key = randn((tokens, 8, 128), **options)
    qkv = randn((tokens, 6144), **options)
    value = qkv[:, 5120:].view(tokens, 8, 128)
    return query, key, value


def layout(tensor):
    return dict(shape=list(tensor.shape), stride=list(tensor.stride()), dtype=str(tensor.dtype),
                storage_offset=tensor.storage_offset())


def check_layout(name, tensor, tokens, blocks):
    shapes = {'query': (tokens, 32, 128), 'output': (tokens, 32, 128),
              'key': (tokens, 8, 128), 'value': (tokens, 8, 128),
              'kv_cache': (blocks, 8, 16, 256), 'slot_mapping': (tokens,)}
    strides = {'query': (4096, 128, 1), 'output': (4096, 128, 1), 'key': (1024, 128, 1),
               'value': (6144, 128, 1), 'kv_cache': (32768, 256, 2048, 1), 'slot_mapping': (1,)}
    actual = layout(tensor)
    require(tuple(actual['shape']) == shapes[name] and tuple(actual['stride']) == strides[name]
            and actual['dtype'] == ('torch.int64' if name == 'slot_mapping' else 'torch.bfloat16')
            and (name != 'value' or actual['storage_offset'] == 5120), f'{name}: {actual}')
    return actual


@contextmanager
def intercept(impl, wrapper):
    with ExitStack() as stack:
        for method in METHODS:
            original = getattr(impl, method)
            stack.enter_context(patch.object(impl, method, wrapper(method, original)))
        yield


def sample_pairs(impl, forward, stream, new_event, repeats):
    # CUDA creates events lazily. Initialize every event before timing either path.
    def pair():
        events = new_event(), new_event()
        for event in events:
            event.record(stream)
        return events

    batches = [dict(control=pair(), observed=pair(), kv_write=pair(), fa3=pair())
               for _ in range(repeats)]
    stream.synchronize()
    samples = []
    for index, events in enumerate(batches):
        called = []

        def bracket(method, original):
            start, end = events['kv_write' if method == METHODS[0] else 'fa3']

            def call(*args, **kwargs):
                start.record(stream)
                result = original(*args, **kwargs)
                end.record(stream)
                called.append(method)
                return result
            return call

        order = ('control', 'observed') if index % 2 == 0 else ('observed', 'control')
        for kind in order:
            with intercept(impl, bracket) if kind == 'observed' else nullcontext():
                start, end = events[kind]
                start.record(stream)
                forward()
                end.record(stream)
        require(tuple(called) == METHODS, f'Unexpected backend calls in observed forward: {called}')
        samples.append(dict(order=list(order), observed_methods=called))
    stream.synchronize()
    for sample, events in zip(samples, batches):
        sample.update({kind + '_ms': start.elapsed_time(end) for kind, (start, end) in events.items()})
    return samples


class EagerAttentionExtension(NativeAttentionWorkerExtension):
    def frontier_eager_attention(self, queries, cached):
        row = row_id(queries, cached)
        import torch
        from vllm.config import set_current_vllm_config
        from vllm.forward_context import set_forward_context
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

        sources = fixed_sources()
        layer, builder, spec, rank = self._frontier_attention
        runner = self.model_runner
        config, impl = runner.vllm_config, layer.impl
        device_name = torch.cuda.get_device_name(runner.device)
        require(device_name == 'NVIDIA H200' and rank == 0 and config.parallel_config.tensor_parallel_size == 1
                and config.model_config.hf_config.model_type == 'llama'
                and layer.layer_name == 'model.layers.0.self_attn.attn' and type(impl) is FlashAttentionImpl
                and layer.attn_backend.get_name() == 'FLASH_ATTN' and impl.vllm_flash_attn_version == 3
                and (layer.num_heads, layer.num_kv_heads, layer.head_size, layer.head_size_v) == (32, 8, 128, 128)
                and layer.dtype == torch.bfloat16 and spec.block_size == 16 and impl.dcp_world_size == 1,
                'Requires the prepared TP1 H200 Llama BF16 layer 0 with FLASH_ATTN/FA3, block size 16')
        blocks, tokens = runner.kv_cache_config.num_blocks, sum(queries)
        stream = torch.cuda.current_stream(runner.device)
        seen = {}
        with torch.inference_mode(), set_current_vllm_config(config):
            common = make_common_metadata(torch, queries, cached, spec.block_size, blocks, runner.device)
            metadata = builder.build(common_prefix_len=0, common_attn_metadata=common)
            require(not metadata.use_cascade and metadata.num_actual_tokens == tokens, 'Unexpected FA metadata')
            query, key, value = operands(torch.randn, tokens, dtype=layer.dtype, device=runner.device)
            layer.kv_cache.zero_()

            def inspect_call(method, original):
                def call(*args, **kwargs):
                    bound = signature(original).bind(*args, **kwargs).arguments
                    require(method not in seen and bound['layer'] is layer and bound['kv_cache'] is layer.kv_cache
                            and torch.cuda.current_stream(runner.device) == stream, f'{method}: identity or stream')
                    if method == 'forward':
                        require(bound['attn_metadata'] is metadata, 'FA metadata replaced')
                        names = ('query', 'key', 'value', 'kv_cache', 'output')
                    else:
                        require(bound['slot_mapping'].data_ptr() == common.slot_mapping.data_ptr(), 'Slots replaced')
                        names = ('key', 'value', 'kv_cache', 'slot_mapping')
                    seen[method] = {n: check_layout(n, bound[n], tokens, blocks) for n in names}
                    return original(*args, **kwargs)
                return call

            def forward():
                return layer(query, key, value)

            with set_forward_context({layer.layer_name: metadata}, config, num_tokens=tokens,
                                     slot_mapping={layer.layer_name: common.slot_mapping}):
                with intercept(impl, inspect_call):
                    forward()
                require(tuple(seen) == METHODS, f'Unexpected warmup calls: {list(seen)}')
                for _ in range(MIN_TIMED_REPEATS):
                    forward()
                # A whole number of two-pair cycles gives each path equal turns going first.
                repeats = MIN_TIMED_REPEATS + MIN_TIMED_REPEATS % 2
                samples = sample_pairs(impl, forward, stream, lambda: torch.cuda.Event(enable_timing=True), repeats)
        return dict(status='DIAGNOSTIC_ONLY', row=row, queries=queries, cached=cached, total_tokens=tokens,
                    execution_form='eager', vllm_version=version('vllm'), source_sha256=sources,
                    torch_version=str(torch.__version__), device=device_name, worker_rank=rank,
                    layer=layer.layer_name, backend=layer.attn_backend.get_name(),
                    implementation=type(impl).__name__, flash_version=impl.vllm_flash_attn_version,
                    block_size=spec.block_size, num_blocks=blocks, operands=seen, samples=samples)
