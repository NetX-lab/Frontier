"""Shared structural P/D scheduler, lane and NIXL event test harness."""

from __future__ import annotations

from pathlib import Path
import posixpath
from types import SimpleNamespace

import pytest

from frontier.config import (
    AnalyticalKVCacheTransferConfig,
    ReplicaConfig,
    SyntheticRequestGeneratorConfig,
    VllmV1SchedulerConfig,
)
from frontier.entities import Batch, Replica, Request
from frontier.events.kv_cache_transfer_start_event import KVCacheTransferStartEvent
from frontier.kv_cache_transfer.analytical_kv_cache_transfer_predictor import (
    AnalyticalKVCacheTransferPredictor,
)
import frontier.profiling.common.runtime_identity as runtime_identity
from frontier.scheduler.cluster_scheduler.round_robin_cluster_scheduler import (
    RoundRobinClusterScheduler,
)
from frontier.scheduler.replica_scheduler.vllm_v1_engine_replica_scheduler import (
    VLLMv1EngineReplicaScheduler,
)
from frontier.scheduler.replica_stage_scheduler.stage_execution_context import (
    StageExecutionContext,
)
from frontier.types import ClusterType


REPO_ROOT = Path(__file__).resolve().parents[2]
DSA_FIXTURE_NAME = "test/dsa-model"
DSA_FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "dsa_model.json"
DEFAULT_MODEL_NAME = "deepseek-v3"


def bind_dsa_model_fixture(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str = DSA_FIXTURE_NAME,
    fixture_path: Path = DSA_FIXTURE_PATH,
) -> Path:
    """Bind ``model_name`` to ``fixture_path`` for test-scoped factories and hashes."""
    safe_filename = f"{model_name.replace('/', '__')}.json"
    virtual_path = (REPO_ROOT / "data" / "config" / "models" / safe_filename).resolve()

    orig_join = posixpath.join

    def _join(a, *p):
        result = orig_join(a, *p)
        parts = result.split("/")
        if parts[-1] == safe_filename and "models" in parts:
            return str(fixture_path)
        return result

    monkeypatch.setattr(posixpath, "join", _join)

    orig_json_path = runtime_identity.model_config_json_path

    def _json_path(name: str) -> Path:
        if name == model_name:
            return fixture_path
        return orig_json_path(name)

    monkeypatch.setattr(runtime_identity, "model_config_json_path", _json_path)

    orig_read_bytes = Path.read_bytes

    def _read_bytes(self: Path) -> bytes:
        try:
            if (
                self.name == safe_filename
                and self.parts[-4:] == ("data", "config", "models", safe_filename)
                and self.resolve() in (virtual_path, fixture_path.resolve())
            ):
                return orig_read_bytes(fixture_path)
        except OSError:
            pass
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _read_bytes)
    return fixture_path


class _StageContexts:
    def __init__(self, replica_id: int, ep_size: int = 8) -> None:
        self._context = StageExecutionContext(
            replica_id=replica_id, stage_id=0, ep_size=ep_size
        )

    def get_stage_execution_context(self, replica_id: int, stage_id: int):
        assert (replica_id, stage_id) == (self._context.replica_id, 0)
        return self._context

    def on_replica_batch_scheduled(self, time, replica_id, replica_local_id, batch):
        # Inert, as in BaseClusterScheduler: a DECODE lane notifies on every
        # batch it hands out.
        return None


class _Metrics:
    def __init__(self) -> None:
        self.starts = []
        self.ends = []
        self.replica_schedules = []

    def on_kv_cache_transfer_start(self, *args) -> None:
        self.starts.append(args)

    def on_kv_cache_transfer_end(self, *args) -> None:
        self.ends.append(args)

    def on_replica_schedule(self, *args, **kwargs) -> None:
        self.replica_schedules.append((args, kwargs))


class _GlobalScheduler:
    def __init__(self, source, target) -> None:
        self._clusters = {
            ClusterType.PREFILL: source,
            ClusterType.DECODE: target,
        }

    def get_cluster_scheduler(self, cluster_type):
        return self._clusters[cluster_type]

    def get_cluster_logical_time(self, _cluster_type):
        return 0.0


def _replica_config(
    attn_dp: int = 1,
    *,
    model_name: str | None = None,
    dsa_fixture: bool = False,
    **overrides,
) -> ReplicaConfig:
    if dsa_fixture:
        selected_model = DSA_FIXTURE_NAME if model_name is None else model_name
        with pytest.MonkeyPatch.context() as mp:
            bind_dsa_model_fixture(mp, model_name=selected_model)
            return ReplicaConfig(
                model_name=selected_model,
                device="h800",
                network_device="h800_dgx",
                attn_tensor_parallel_size=8,
                moe_tensor_parallel_size=1,
                attn_dp=attn_dp,
                moe_expert_parallel_size=8 * attn_dp,
                **overrides,
            )
    return ReplicaConfig(
        model_name=DEFAULT_MODEL_NAME if model_name is None else model_name,
        device="h800",
        network_device="h800_dgx",
        attn_tensor_parallel_size=8,
        moe_tensor_parallel_size=1,
        attn_dp=attn_dp,
        moe_expert_parallel_size=8 * attn_dp,
        **overrides,
    )


def _lane(
    cluster_type: ClusterType,
    *,
    num_blocks: int = 8,
    max_model_len: int = 4096,
    enable_prefix_caching: bool = False,
    attn_dp: int = 1,
    model_name: str | None = None,
    dsa_fixture: bool = False,
    ep_size: int = 8,
    replica_overrides: dict | None = None,
):
    replica_config = _replica_config(
        attn_dp,
        model_name=model_name,
        dsa_fixture=dsa_fixture,
        **(replica_overrides or {}),
    )
    request_config = SyntheticRequestGeneratorConfig()
    replica = Replica(replica_config, request_config, cluster_type)
    lane = VLLMv1EngineReplicaScheduler(
        replica_config=replica_config,
        replica_scheduler_config=VllmV1SchedulerConfig(
            num_blocks=num_blocks,
            num_blocks_mode="explicit",
            block_size=64,
            max_model_len=max_model_len,
            max_tokens_in_batch=256,
            batch_size_cap=8,
            enable_prefix_caching=enable_prefix_caching,
        ),
        request_generator_config=request_config,
        replica=replica,
        predictor=object(),
        cluster_scheduler=_StageContexts(replica.id, ep_size=ep_size),
        cluster_type=cluster_type,
        replica_local_id=0,
    )
    return lane, replica_config


def _source_cluster(lane, replica_config, predictor):
    return SimpleNamespace(
        _config=SimpleNamespace(replica_config=replica_config),
        _kv_cache_transfer_predictor=predictor,
        get_replica_scheduler=lambda replica_id, local_id: lane,
    )


def _target_cluster(lane, policy=RoundRobinClusterScheduler):
    scheduler = object.__new__(policy)
    scheduler._cluster_type = ClusterType.DECODE
    scheduler._cluster = SimpleNamespace(replicas={lane._replica_id: lane._replica})
    scheduler._replica_dp_size = 1
    scheduler._request_counter = 0
    scheduler._replica_schedulers = {(lane._replica_id, 0): lane}
    return scheduler


def _request_owned_by_prefill(lane, prompt_tokens: int) -> Request:
    request = Request(0.0, prompt_tokens, 3)
    lane._allocate_request(request, prompt_tokens)
    request._num_processed_tokens = prompt_tokens
    request._is_prefill_complete = True
    request._prefill_completed_at = 0.5
    lane._pending_kv_transfer_requests.add(request.id)
    return request


def _start_event(request: Request, source_lane) -> KVCacheTransferStartEvent:
    return KVCacheTransferStartEvent(
        1.0,
        source_replica_id=source_lane._replica_id,
        source_replica_local_id=0,
        target_cluster_type=ClusterType.DECODE,
        batch=Batch(
            replica_id=source_lane._replica_id,
            requests=[request],
            num_tokens=[request.num_prefill_tokens],
            is_moe=True,
        ),
        kv_cache_size_bytes=None,
        transfer_time_ms=None,
        kv_connector="nixl",
        source_batch_stage_id=0,
    )


def _harness(
    *,
    target_blocks: int = 8,
    target_max_model_len: int = 4096,
    model_name: str | None = None,
    dsa_fixture: bool = False,
):
    source_lane, source_config = _lane(
        ClusterType.PREFILL, model_name=model_name, dsa_fixture=dsa_fixture
    )
    target_lane, _ = _lane(
        ClusterType.DECODE,
        num_blocks=target_blocks,
        max_model_len=target_max_model_len,
        model_name=model_name,
        dsa_fixture=dsa_fixture,
    )
    predictor = AnalyticalKVCacheTransferPredictor(
        AnalyticalKVCacheTransferConfig(kv_connector="nixl")
    )
    source = _source_cluster(source_lane, source_config, predictor)
    target = _target_cluster(target_lane)
    return source_lane, target_lane, _GlobalScheduler(source, target), predictor
