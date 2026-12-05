from __future__ import annotations

import types

import pytest

import vllm_worker_probe as probe


class FakeWeight:
    def __init__(self, shape):
        self.shape = shape


class FakeLMHead:
    def __init__(self, shape, tp_size, tp_rank, vocab_size):
        self.weight = FakeWeight(shape)
        self.num_embeddings = vocab_size
        self.num_embeddings_padded = shape[0] * tp_size
        self.num_embeddings_per_partition = shape[0]
        self.org_vocab_size = vocab_size
        self.org_vocab_size_padded = vocab_size
        self.tp_size = tp_size
        self.tp_rank = tp_rank


class FakeModel:
    def __init__(self, lm_head):
        self.lm_head = lm_head


class FakeParallelState:
    def __init__(self, tp_size, tp_rank):
        self.tp_size = tp_size
        self.tp_rank = tp_rank

    def get_tensor_model_parallel_world_size(self):
        return self.tp_size

    def get_tensor_model_parallel_rank(self):
        return self.tp_rank


def fake_worker(shape, tp_size, tp_rank, vocab_size, fuse_allreduce_rms=False):
    model = FakeModel(FakeLMHead(shape, tp_size, tp_rank, vocab_size))
    pass_config = types.SimpleNamespace(fuse_allreduce_rms=fuse_allreduce_rms)
    vllm_config = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(tensor_parallel_size=tp_size),
        compilation_config=types.SimpleNamespace(pass_config=pass_config),
    )
    return types.SimpleNamespace(
        model_runner=types.SimpleNamespace(get_model=lambda: model),
        vllm_config=vllm_config,
        rank=tp_rank,
        local_rank=tp_rank,
    )


def test_lm_head_evidence_is_a_live_tensor_shape_and_keeps_config_input_separate():
    llama_receipt = probe.collect_worker_evidence(
        fake_worker((128256, 4096), 1, 0, 128256), FakeParallelState(1, 0)
    )
    llama_check = probe.validate_lm_head_receipts([llama_receipt], 128256, 1)
    assert llama_check["status"] == "verified"
    assert llama_receipt["observed"]["lm_head_weight_shape_per_shard"] == [128256, 4096]
    assert llama_receipt["observed"]["tensor_parallel_world_size"] == 1
    assert llama_check["bound_unpadded_vocabulary_size"] == 128256
    assert llama_check["observed_padded_vocabulary_size"] == 128256
    assert "observed_unpadded_vocabulary_size" not in llama_receipt["observed"]

    qwen_receipts = [
        probe.collect_worker_evidence(
            fake_worker((75968, 2048), 2, rank, 151936, fuse_allreduce_rms=True),
            FakeParallelState(2, rank),
        )
        for rank in range(2)
    ]
    qwen_check = probe.validate_lm_head_receipts(qwen_receipts, 151936, 2)
    assert qwen_check["status"] == "verified"
    assert qwen_check["observed_padded_vocabulary_size"] == 151936
    assert qwen_check["observed_fuse_allreduce_rms"] is True
    assert [shard["tensor_parallel_rank"] for shard in qwen_check["shards"]] == [0, 1]


def test_lm_head_absence_is_not_replaced_with_config_derived_evidence():
    result = probe.validate_lm_head_receipts([], 128256, 1)
    assert result["status"] == "failed"
    assert any("missing TP ranks" in error for error in result["errors"])
    assert result["observed_padded_vocabulary_size"] is None


def test_lm_head_evidence_rejects_shape_inconsistent_with_bound_config():
    receipt = probe.collect_worker_evidence(
        fake_worker((128000, 4096), 1, 0, 128256), FakeParallelState(1, 0)
    )
    result = probe.validate_lm_head_receipts([receipt], 128256, 1)
    assert result["status"] == "failed"
    assert any("smaller than bound config vocabulary" in error for error in result["errors"])


def test_worker_load_hook_records_evidence_after_native_model_loading(monkeypatch):
    events = []

    class FakeWorker:
        def load_model(self):
            events.append("loaded")
            return "model-ready"

        def initialize_from_config(self, config):
            events.append(("initialized", config))
            return "cache-ready"

    fake_module = types.SimpleNamespace(Worker=FakeWorker)

    class FakeLoader:
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            module.Worker = FakeWorker

    def write_receipt(worker):
        events.append(("receipt", worker))

    monkeypatch.setenv(probe.RECEIPT_ENV, "/tmp/t01-test-receipts")
    monkeypatch.setattr(probe, "write_receipt", write_receipt)
    monkeypatch.setattr(probe, "write_initialization_receipt",
                        lambda worker, config: events.append(("initialized-receipt", config)))
    probe._WorkerProbeLoader(FakeLoader()).exec_module(fake_module)
    worker = FakeWorker()
    assert worker.load_model() == "model-ready"
    assert events[0] == "loaded"
    assert events[1] == ("receipt", worker)
    config = object()
    assert worker.initialize_from_config(config) == "cache-ready"
    assert events[2:] == [("initialized", config), ("initialized-receipt", config)]


@pytest.mark.parametrize("asynchronous", [True, False])
def test_initialization_receipts_use_allocated_geometry_and_resolved_scheduler(asynchronous):
    receipts = []
    for rank in range(2):
        worker = types.SimpleNamespace(vllm_config=types.SimpleNamespace(
            scheduler_config=types.SimpleNamespace(async_scheduling=asynchronous)))
        cache = types.SimpleNamespace(num_blocks=123, kv_cache_groups=[types.SimpleNamespace(
            kv_cache_spec=types.SimpleNamespace(block_size=16), layer_names=["model.layers.0.attn"])])
        receipt = probe.collect_initialization_evidence(worker, cache, FakeParallelState(2, rank))
        assert receipt["async_scheduling"] is asynchronous
        assert receipt["num_gpu_blocks"] == 123
        assert receipt["cache_groups"][0]["block_size"] == 16
        receipts.append(receipt)
    assert probe.validate_initialization_receipts(receipts, 2)["status"] == "verified"
    assert probe.validate_initialization_receipts(receipts[:1], 2)["status"] == "failed"
    receipts[0]["async_scheduling"] = None
    assert probe.validate_initialization_receipts(receipts, 2)["status"] == "failed"


@pytest.mark.parametrize("field,value", [
    ("num_gpu_blocks", 124),
    ("cache_groups", [{"block_size": 32, "layer_names": ["model.layers.0.attn"]}]),
])
def test_initialization_rejects_rank_geometry_disagreement(field, value):
    receipts = []
    for rank in range(2):
        worker = types.SimpleNamespace(vllm_config=types.SimpleNamespace(
            scheduler_config=types.SimpleNamespace(async_scheduling=True)))
        cache = types.SimpleNamespace(num_blocks=123, kv_cache_groups=[types.SimpleNamespace(
            kv_cache_spec=types.SimpleNamespace(block_size=16), layer_names=["model.layers.0.attn"])])
        receipts.append(probe.collect_initialization_evidence(worker, cache, FakeParallelState(2, rank)))
    receipts[1][field] = value
    result = probe.validate_initialization_receipts(receipts, 2)
    assert result["status"] == "failed"
    assert "TP ranks disagree on allocated KV geometry" in result["errors"]
