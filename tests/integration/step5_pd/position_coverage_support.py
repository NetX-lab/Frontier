"""Read-only model bindings and semantic demands for the terminal observer audit.

No manager constructor, fit, prediction, Simulator, or profiling-table read is
used. Frontier is imported from the observer's frozen tree on PYTHONPATH.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import pickle

from frontier.config import ReplicaConfig, RandomForrestExecutionTimePredictorConfig, global_vars
from frontier.execution_time_predictor.prediction_model_registry import PredictionModelRegistry
from frontier.execution_time_predictor.step5_cost import step5_layer_metadata, step5_operator_binding
from frontier.moe_gating_runtime import get_moe_gating_base_model_name, get_moe_gating_prediction_model_name
from frontier.moe_load_imbalance import moe_operator_curve_features, moe_source_local_features
from frontier.operators.families import get_moe_profiling_operators
from frontier.profiling.moe.inputs import MoERoutingProfileInput, MoESourceFrame, SCHEMA_VERSION
from frontier.profiling.moe.routed_layer_groups import resolve_routed_layer_groups
from frontier.types import ClusterType, MeasurementType
from tests.integration.step5_pd.moe_curve_coverage import CurveCoveragePredictor, source_counts


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def role_name(value):
    return str(value).upper()


def load_key(row):
    return (row['method'], role_name(row['cluster']), row['model_name'], row['model_hash'],
            row['rows'], tuple(row['features']), row['target'])


def semantic_key(row):
    """First-observation ownership is intentionally absent; layers join separately."""
    return (row['role'], row['method'], row['operator'],
            canonical({k: float(v) for k, v in row['features'].items()}), row['gathered_width'],
            None if row['ordered_counts'] is None else tuple(row['ordered_counts']), row['all_dummy'])


def parse_inputs(payload):
    if payload['schema_version'] != SCHEMA_VERSION or payload['routing_runtime_path'] != 'position_cyclic':
        raise ValueError('Routing input schema/policy mismatch')
    items = [MoERoutingProfileInput(item['moe_input_id'],
             tuple(MoESourceFrame(**frame) for frame in item['source_frames']),
             item['gathered_physical_rows'], item.get('moe_prediction_coverage'))
             for item in payload['inputs']]
    if len({item.moe_input_id for item in items}) != len(items):
        raise ValueError('Routing inputs have repeated identities')
    return items


class ReadOnlyRegistry(PredictionModelRegistry):
    def __init__(self):
        # These are the existing registry's storage slots, without the manager's
        # initialization (which creates directories and can train/publish).
        for family in ('eager', 'device_event', 'kernel_only'):
            for prefix in ('_trained_models_', '_models_by_precision_'):
                setattr(self, prefix + family, {})
                setattr(self, prefix + family + '_by_contract', {})
        self._cluster_configs = {}

    @staticmethod
    def _measurement_family_name(method):
        return {'CUDA_EVENT': 'eager', 'DEVICE_EVENT': 'device_event',
                'KERNEL_ONLY': 'kernel_only'}[method.value]


class ModelInventory:
    def __init__(self, cache, loads, normal_calls):
        self.cache = Path(cache)
        self.registry = ReadOnlyRegistry()
        self.loaded = defaultdict(list)
        self.normal = defaultdict(list)
        self.models = {}
        self.errors = []
        self.model_receipts = []
        for row in normal_calls:
            self.normal[row['method'], role_name(row['cluster']), row['model_name'], row['model_hash']].append(row)
        for row in loads:
            self.loaded[row['method'], role_name(row['cluster']), row['model_name'], row['model_hash']].append(row)
        self._normal_keys = {load_key(row) for row in normal_calls}
        observed, fitted = Counter(map(load_key, loads)), Counter(map(load_key, normal_calls))
        self.unmatched_loads = [dict(key=list(key), calls=n) for key, n in (observed - fitted).items()]
        self.normal_only = [dict(key=list(key), calls=n) for key, n in (fitted - observed).items()]
        for row in loads:
            name, marker = row['model_name'], row['model_hash']
            # Deserialize each persisted artifact once. It is the trusted local
            # cache from this terminal observer, never a foreign pickle input.
            if (name, marker) in self.models:
                continue
            path = self.cache / f'{name}_{marker}.pkl'
            try:
                with path.open('rb') as stream:
                    model = pickle.load(stream)
                if model._frontier_model_hash != marker:
                    raise ValueError('Persisted model hash differs from load receipt')
                if tuple(model._frontier_feature_names) != tuple(row['features']):
                    raise ValueError('Persisted model feature columns differ from load receipt')
                if getattr(model, '_frontier_target_col', row['target']) != row['target']:
                    raise ValueError('Persisted model target differs from load receipt')
                measured = PredictionModelRegistry._measurement_identity(model)
                if measured['measurement_type'] != row['method']:
                    raise ValueError('Persisted measurement family differs from load receipt')
                binding = PredictionModelRegistry._native_measurement_binding(measured)
                self.models[name, marker] = model
                receipt = dict(path=str(path), sha256=sha256(path), model_name=name, model_hash=marker,
                               measurement_identity=measured, layer_identity=getattr(model, '_frontier_layer_cache_identity', None))
                self.model_receipts.append(receipt)
                if binding is not None and hasattr(model, '_frontier_moe_curve_support') and not name.endswith('_kernel_count'):
                    self.registry._active_measurement_type = MeasurementType(row['method'])
                    self.registry._store_model_precision(name, measured['operator_precision'], model)
            except Exception as exc:
                self.errors.append(dict(path=str(path), error=f'{type(exc).__name__}: {exc}'))
        # Cold initialization records can include count calls that a warm paired
        # load bypasses. Only an identity-consistent embedded pair explains them.
        self.embedded_normal_only = []
        for entry in self.normal_only:
            method, role, name, marker, rows, features, target = entry['key']
            explained = False
            if name.endswith('_kernel_count'):
                parent = name[:-len('_kernel_count')]
                for (m, r, n, h), records in self.loaded.items():
                    if (m, r, n) != (method, role, parent):
                        continue
                    model = self.models.get((n, h))
                    pair = getattr(model, '_frontier_kernel_count_model', None)
                    if pair is not None and pair._frontier_model_hash == marker:
                        normal_pair = self.normal.get((method, role, name, marker), [])
                        explained = bool(normal_pair and tuple(pair._frontier_feature_names) == tuple(features)
                            and pair._frontier_target_col == target
                            and pair._frontier_measurement_identity == model._frontier_measurement_identity
                            and any(rec['rows'] == rows for rec in records))
                    if explained:
                        break
            entry['explained_by_embedded_pair'] = explained
            if explained:
                self.embedded_normal_only.append(entry)

    def query_identity_errors(self, row, expected_model=None, binding=None, precision=None):
        errors = []
        cost = row.get('cost') or {}
        if cost.get('measurement_type') != row['method'] or cost.get('global_layer_id') != row['layer_id']:
            errors.append('cost method/layer differs from query')
        if precision and cost.get('precision') != precision:
            errors.append('cost precision differs from runtime layer binding')
        for name, marker, is_count in ((row['operator'], cost.get('duration_model_hash'), False),
                                     (row['operator'] + '_kernel_count', cost.get('kernel_count_model_hash'), True)):
            if marker is None:
                if binding is not None or row['method'] == 'KERNEL_ONLY':
                    errors.append('duration/count hash is absent')
                continue
            key = row['method'], row['role'], name, marker
            records = self.loaded.get(key, [])
            if not records and is_count:
                records = self.normal.get(key, [])
                duration = self.models.get((row['operator'], cost.get('duration_model_hash')))
                pair = getattr(duration, '_frontier_kernel_count_model', None)
                if pair is None or pair._frontier_model_hash != marker:
                    records = []
            if not records:
                errors.append(f'{name}/{marker} has no reconciled observer model support')
            elif not all(load_key(rec) in self._normal_keys for rec in records):
                errors.append(f'{name}/{marker} load/fit metadata differs')
        model = expected_model or self.models.get((row['operator'], cost.get('duration_model_hash')))
        if model is None:
            errors.append('duration model artifact is unavailable')
        else:
            if cost.get('duration_model_hash') != model._frontier_model_hash:
                errors.append('query selected a different duration hash')
            count = getattr(model, '_frontier_kernel_count_model', None)
            if count is not None and cost.get('kernel_count_model_hash') != count._frontier_model_hash:
                errors.append('query selected a different count hash')
            measured = PredictionModelRegistry._measurement_identity(model)
            if cost.get('precision') != measured['operator_precision']:
                errors.append('cost precision differs from persisted measurement identity')
            persisted_binding = PredictionModelRegistry._native_measurement_binding(measured)
            if row.get('selected_native_metadata') is not None and (persisted_binding is None or
                    row['selected_native_metadata'] != persisted_binding.get('selected_native_metadata')):
                errors.append('query native metadata differs from persisted measurement identity')
            names = tuple(model._frontier_feature_names)
            if not set(names).issubset(row['features']):
                errors.append('query lacks model features')
            if count is not None and (tuple(count._frontier_feature_names) != names
                    or count._frontier_measurement_identity != model._frontier_measurement_identity
                    or set(count._frontier_exact_lookup) != set(model._frontier_exact_lookup)):
                errors.append('persisted duration/count identities or feature keys differ')
            if binding is not None:
                measured = PredictionModelRegistry._measurement_identity(model)
                if PredictionModelRegistry._native_measurement_binding(measured) != binding:
                    errors.append('persisted model native binding differs from selected binding')
                if row.get('selected_native_metadata') != binding['selected_native_metadata']:
                    errors.append('query native metadata differs from selected model')
        return errors



def predictor_for(command, role, registry):
    def option(name, default=None):
        flag = '--' + name
        return command[command.index(flag) + 1] if flag in command else default
    dp = int(option('replica_config_attn_dp'))
    tp = int(option(f'cluster_config_{role.lower()}_replica_config_attn_tensor_parallel_size', '8'))
    ep = int(option(f'cluster_config_{role.lower()}_replica_config_moe_expert_parallel_size', str(dp * tp)))
    replica = ReplicaConfig(model_name=option('replica_config_model_name'),
        device=option('replica_config_device'), network_device=option('replica_config_network_device'),
        attn_dp=dp, attn_tensor_parallel_size=tp, moe_tensor_parallel_size=1,
        moe_expert_parallel_size=ep, moe_routing_distribution_type='position_cyclic',
        moe_all2all_backend=option('replica_config_moe_all2all_backend'))
    config_options = {}
    prefix = '--random_forrest_execution_time_predictor_config_'
    defaults = RandomForrestExecutionTimePredictorConfig()
    for flag in command:
        if flag.startswith(prefix):
            name = flag[len(prefix):]
            value = command[command.index(flag) + 1]
            default = getattr(defaults, name)
            config_options[name] = (value.lower() == 'true' if isinstance(default, bool) else
                type(default)(value) if isinstance(default, (int, float)) else value)
        elif flag.startswith('--no-random_forrest_execution_time_predictor_config_'):
            config_options[flag[len('--no-random_forrest_execution_time_predictor_config_'):]] = False
    global_vars.SYS_ARCH = option('sys_arch')
    global_vars.DECODE_CUDA_GRAPH_MODE = option('decode_cuda_graph_mode', 'none')
    global_vars.USE_CUDA_GRAPH = '--use_cuda_graph' in command
    return CurveCoveragePredictor(replica, ClusterType[role],
        RandomForrestExecutionTimePredictorConfig(**config_options), registry)


def semantic_demands(predictor, item, modes):
    """One record per EP participant/operator/group, retaining every layer demand.

    Repeated signatures share evidence, but EP participants are never omitted.
    Source-local operators receive ordered counts too, exactly as runtime does.
    """
    replica = predictor._replica_config
    if (len(item.source_frames) != replica.attn_dp or item.moe_prediction_coverage != 'operator_curves'
            or replica.moe_expert_parallel_size != replica.attn_dp * replica.attn_tensor_parallel_size):
        raise ValueError('Input differs from the observer topology/coverage')
    if any(mode not in ('NONE', 'FULL', 'PIECEWISE') for mode in modes):
        raise ValueError('Unrecognized forward graph mode')
    method = predictor.method_for_modes(modes)
    counts = source_counts(item, replica)
    experts, rem = divmod(replica.total_expert_num, replica.moe_expert_parallel_size)
    if rem:
        raise ValueError('Unequal contiguous expert ownership is unsupported')
    family = predictor._measurement_family_name(method)
    for group in resolve_routed_layer_groups(replica.model_config):
        candidates = [(model, binding) for model, binding, coverage
            in predictor._step5_native_expert_models(family, group)
            if coverage.uses_count_domain and binding['selected_native_metadata']['gathered_physical_rows']
                == item.gathered_physical_rows]
        if len(candidates) != 1:
            yield dict(role=predictor._cluster_type.name, method=method.value,
                moe_layer_ids=group.layer_range, layer_ids=list(group.layer_ids),
                gathered_width=item.gathered_physical_rows, operator=None,
                reconstruction_error='missing or ambiguous measured native width binding')
            continue
        _, binding = candidates[0]
        metadata = step5_layer_metadata(predictor, group.layer_ids[0])
        contract = replica.model_config.get_model_architecture_profile().resolve_layer_contract(
            replica.model_config, layer_id=group.layer_ids[0], operator_name='moe_grouped_gemm',
            moe_tp_size=replica.moe_tensor_parallel_size, expert_parallel_size=replica.moe_expert_parallel_size)
        for rank in range(replica.moe_expert_parallel_size):
            lane = rank // replica.attn_tensor_parallel_size
            source = item.source_frames[lane]
            local_counts = tuple(counts[index] for index in range(rank * experts, (rank + 1) * experts))
            gathered = moe_operator_curve_features(physical_rows=item.gathered_physical_rows,
                expert_token_counts=local_counts, hidden_dim=replica.model_config.embedding_dim,
                expert_hidden_dim=contract.effective_ffn_width, router_topk=replica.router_topk)
            for op in get_moe_profiling_operators(binding['native_context']):
                features = dict(gathered)
                if op.ep_agnostic:
                    features = moe_source_local_features(op.name, physical_rows=source.physical_rows,
                                                         live_rows=source.live_rows)
                    features['live_routing_token_count'] = source.live_rows
                name = get_moe_gating_prediction_model_name(op.name, requested_context=source.gating_runtime_context) \
                    if op.precision_name() == 'moe_gating' else op.name
                precision, identity = step5_operator_binding(predictor, metadata, op.name,
                                                             context=binding['native_context'])
                model = predictor._model_manager._get_family_model(family, name, precision_key=precision.name,
                    requested_identity=identity, native_binding=binding)
                yield dict(role=predictor._cluster_type.name, method=method.value, operator=name,
                    base_operator=get_moe_gating_base_model_name(name), features=features,
                    gathered_width=item.gathered_physical_rows, ordered_counts=local_counts,
                    all_dummy=not any(frame.live_rows for frame in item.source_frames),
                    moe_layer_ids=group.layer_range, layer_ids=list(group.layer_ids),
                    source_lane=lane, ep_rank=rank, source_physical_rows=source.physical_rows,
                    source_live_rows=source.live_rows, gating_runtime_context=source.gating_runtime_context,
                    precision=precision.name, selected_native_metadata=binding['selected_native_metadata'],
                    _model=model, _binding=binding)
