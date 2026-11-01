"""Verify saved Cause-B admission and four clean604 cache keys without fitting."""

from collections import Counter
from datetime import datetime, timezone
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import pickle
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import scipy
import sklearn

from frontier.execution_time_predictor.moe_dataset_training import (
    position_moe_operator_facts, select_moe_operator_features,
)
from frontier.execution_time_predictor.prediction_model_identity import (
    _serialize_selected_layer_cache_identity,
)
from frontier.execution_time_predictor.prediction_model_registry import PredictionModelRegistry
from frontier.execution_time_predictor.step5 import step5_operator_training_rows
from frontier.execution_time_predictor.step5_moe_pricing import step5_moe_pricing_rows
from frontier.moe_routing_runtime import filter_moe_operator_rows
from frontier.config import RandomForrestExecutionTimePredictorConfig
from tests.integration.step5_pd.moe_qualified_models import (
    load_case, original_generations, paired_partition, partition_key,
)

TASK_ID = 'D31.11b-admission-cache-confirm02'
CLEAN = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify')
HEAD = '604385e0447c5d8bbe177ca941439f8b5b8b9a93'
B = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01')
TASK = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800')
EVIDENCE = TASK / 'evidence/d31_11b_rebuild_20261101_01/recovery01'
OUT = Path(__file__).resolve().parent
POLICY = dict(max_cv=0.05, single_kernel_median_ms=0.010, single_kernel_max_std_ms=0.001)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def cell(row):
    rank = row['moe_ep_rank']
    return ('KERNEL_ONLY', row['moe_input_id'], row['moe_layer_ids'], row['moe_frame_scope'],
            int(float(row['moe_source_lane_id'])), None if pd.isna(rank) or rank == '' else int(float(rank)))


def git(*args):
    return subprocess.check_output(['git', *args], cwd=CLEAN, text=True).strip()


def shard(origin, part):
    parts = read(origin.analysis / 'summary.json')['partitions']
    ordinal = next(index for index, item in enumerate(parts, 1) if partition_key(item) == partition_key(part))
    path = origin.analysis / 'KERNEL_ONLY' / f'admitted_{ordinal:02d}_{part["operator"]}.csv'
    assert path.is_file() and path.stat().st_size < 100 * 1024 * 1024
    return path


def admitted_population():
    with (EVIDENCE / 'newly_admitted_rows05.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 781
    counts = Counter()
    for row in rows:
        assert row['method'] == 'KERNEL_ONLY' and row['moe_frame_scope'] == 'source_local'
        assert float(row['actual_kernel_count']) == 1 and float(row['samples']) == 20
        median, mean, std, cv = (float(row[name]) for name in ('actual_ms', 'actual_mean_ms', 'actual_std_ms', 'cv'))
        assert all(math.isfinite(value) and value > 0 for value in (median, mean, std, cv))
        assert median < POLICY['single_kernel_median_ms'] and std <= POLICY['single_kernel_max_std_ms']
        assert cv > POLICY['max_cv'] and math.isclose(cv, std / mean, rel_tol=1e-12)
        counts[row['split']] += 1
        if row['selected_native_generation'] == 'True':
            counts['selected_' + row['split']] += 1
    assert dict(counts) == dict(train=712, heldout=69, selected_train=567, selected_heldout=55)
    stats = read(EVIDENCE / 'admission_stats05.json')
    train_std = [float(row['actual_std_ms']) for row in rows if row['split'] == 'train']
    assert max(train_std) == stats['raw_train']['maximum']
    return dict(status='PASS', counts=dict(counts), training_std_max_ms=max(train_std),
                median_max_ms=max(float(row['actual_ms']) for row in rows),
                raw_csv_reverification='NOT_REPEATED; prior analysis_verification01.json is retained evidence')


def verify_family(family, registry):
    case_name, role = family['case'], family['role']
    summary_path = B / 'models01' / case_name / role.lower() / 'KERNEL_ONLY/summary.json'
    summary = read(summary_path)
    receipt_path = Path(summary['input_receipt'])
    started = time.monotonic()
    case = load_case(receipt_path)
    assert case.quality_policy == case.receipt['quality_policy'] == summary['quality_policy'] == POLICY
    assert len(case.parts) == len(summary['partitions']) == family['paired_duration_count_identities']
    for key in case.parts:
        paired_partition(case, key)
    assert not case.pairing_errors and not case.train_ids & {row['moe_input_id'] for row in case.observations}
    assert case.receipt['heldout_rows_promoted'] == 0
    assert len(case.observations) == family['heldout_rows']
    load_result = dict(status='PASS', seconds=time.monotonic() - started, receipt=str(receipt_path),
        partitions=len(case.parts), heldout_rows=len(case.observations), pairing_errors=0, heldout_id_overlap=0)
    candidates = [part for part in summary['partitions']
                  if part['operator'] == 'moe_gating_linear' and part['moe_layer_ids'] == '88-90' and part['fitted']]
    if case_name == 'h200_64' and role == 'DECODE':
        part, = [part for part in candidates if part['gathered_physical_rows'] == 64]
    else:
        part = min(candidates, key=lambda item: item['gathered_physical_rows'])
    key = partition_key(part)
    origin = case.partition_origins.get(key, case)
    path = shard(origin, part)
    metadata_rows = []
    original_parts = read(origin.analysis / 'summary.json')['partitions']
    for group in sorted({item['moe_layer_ids'] for item in original_parts}):
        other = next(item for item in original_parts if item['moe_layer_ids'] == group
                     and item['operator'] == 'moe_gating_linear'
                     and item['gathered_physical_rows'] == part['gathered_physical_rows'])
        metadata_rows.append(pd.read_csv(shard(origin, other), float_precision='round_trip', nrows=1).iloc[0])
    facts_groups = position_moe_operator_facts(pd.DataFrame(metadata_rows), case.replica)
    facts, = [facts for group in facts_groups for facts in group.values()
              if facts['spec'].profiling_name() == part['operator']
              and facts['row_metadata']['moe_layer_ids'] == part['moe_layer_ids']
              and facts['row_metadata']['native_binding'] == part['native_binding']]
    frame = pd.read_csv(path, float_precision='round_trip')
    retained_indices = {tuple(value): index for index, value in enumerate(case.receipt['retained_physical_cells'])}
    keep = [cell(row) in retained_indices for _, row in frame.iterrows()]
    frame = frame.loc[keep].copy()
    frame.index = pd.Index([retained_indices[cell(row)] for _, row in frame.iterrows()])
    selected = filter_moe_operator_rows(frame, operator_facts=facts,
        requested_runtime_path='position_cyclic', source_name=str(path))
    inert_frame, inert_facts, pricing_identity = step5_moe_pricing_rows(selected, facts, case.role, case.method)
    assert inert_frame is selected and inert_facts is facts and pricing_identity == {}
    context = dict(cluster_type=str(case.role), device=case.replica.device,
        model_name=case.replica.model_name, model_arch=case.replica.model_config.get_model_arch(),
        model_architecture_profile='step5', input_file=str(case.receipt['target']),
        operator_facts=facts, step5_generic_compute=case.replica.model_config)
    selected, bound = step5_operator_training_rows(facts['model_name'], selected, context, case.method)[0]
    selected, features = select_moe_operator_features(facts['model_name'], selected, operator_facts=bound['operator_facts'])
    selected_again, bound_again = step5_operator_training_rows(facts['model_name'], selected, bound, case.method)[0]
    assert selected_again.equals(selected) and bound_again['measurement_identity'] == bound['measurement_identity']
    identity = bound['measurement_identity']
    canonical = registry._canonical_measurement_identity(identity)
    target = f'time_stats.{part["operator"]}.{identity.get("duration_statistic", "median")}'
    assert target == f'time_stats.{part["operator"]}.median'
    assert selected[features + [target, f'time_stats.{part["operator"]}.kernel_count']].notna().all().all()
    precision = registry._get_profiling_precision_from_df(selected)
    name = facts['model_name']
    duration_hash = registry._get_model_hash(json.dumps([name, identity], sort_keys=True), selected,
        case.config, precision, case.method, layer_contract=facts['layer_contract'])
    count_name = name + '_kernel_count'
    count_hash = registry._get_model_hash(json.dumps([count_name, identity, {'fit_rows': 'active_launches'}], sort_keys=True),
        selected, case.config, precision, case.method, layer_contract=facts['layer_contract'])
    cache = summary_path.parent / 'KERNEL_ONLY/cache'
    duration_path = cache / f'{name}_{part["model_hash"]}.pkl'
    hashes = {str(duration_path): digest(duration_path)}
    with duration_path.open('rb') as stream:
        model = pickle.load(stream)
    count = model._frontier_kernel_count_model
    count_path = cache / f'{count._frontier_cache_model_name}_{count._frontier_model_hash}.pkl'
    hashes[str(count_path)] = digest(count_path)
    with count_path.open('rb') as stream:
        persisted_count = pickle.load(stream)
    assert duration_hash == part['model_hash'] == model._frontier_model_hash
    assert count_hash == count._frontier_model_hash == persisted_count._frontier_model_hash
    assert duration_path.name == f'{name}_{duration_hash}.pkl' and count_path.name == f'{count_name}_{count_hash}.pkl'
    layer_identity = _serialize_selected_layer_cache_identity(facts['layer_contract'])
    for fitted, declared in ((model, target), (count, f'time_stats.{part["operator"]}.kernel_count'),
                            (persisted_count, f'time_stats.{part["operator"]}.kernel_count')):
        assert fitted._frontier_measurement_identity == canonical
        registry._validate_cached_measurement_identity(model_name=name, model=fitted, requested_identity=identity)
        assert fitted._frontier_layer_cache_identity == layer_identity
        assert list(fitted._frontier_feature_names) == features and fitted._frontier_target_col == declared
    assert set(model._frontier_exact_lookup) == set(count._frontier_exact_lookup)
    runtime_options_path = Path('/data/ycfeng/tmp/d31_input_integration_20261031_01') / case_name / 'predictor_options02.json'
    runtime_config = RandomForrestExecutionTimePredictorConfig(**read(runtime_options_path))
    original_options = registry._get_hash_relevant_config(case.config)
    runtime_options = registry._get_hash_relevant_config(runtime_config)
    changes = {key: dict(rebuild=original_options[key], normal_init02=runtime_options[key])
               for key in original_options if original_options[key] != runtime_options[key]}
    runtime_hash = registry._get_model_hash(json.dumps([name, identity], sort_keys=True), selected,
        runtime_config, precision, case.method, layer_contract=facts['layer_contract'])
    assert set(changes) == {'moe_input_file', 'moe_kernel_only_input_file'}
    assert runtime_hash != duration_hash
    assert all(digest(path) == value for path, value in hashes.items())
    result = dict(case=case_name, role=role, load_case=load_result, status='PASS',
        operator=part['operator'], layer=part['moe_layer_ids'], gathered_width=part['gathered_physical_rows'],
        frame_source=str(path), frame_bytes=path.stat().st_size, selected_rows=len(selected), selected_columns=len(selected.columns),
        selected_frame_json_sha256=hashlib.sha256(selected.to_json().encode()).hexdigest(),
        features=features, duration_target=target, pricing_identity=pricing_identity,
        canonical_measurement_identity=canonical, canonical_layer_identity=layer_identity,
        duration_hash=duration_hash, count_hash=count_hash, duration_path=str(duration_path), count_path=str(count_path),
        exact_filename_and_markers_match=True, persisted_duration_count_pairing=True, cache_sha256_unchanged=hashes,
        config_options=origin.collection['analysis_command'][origin.collection['analysis_command'].index('--predictor-options') + 1],
        prior_normal_init_options=str(runtime_options_path), changed_hash_config=changes,
        prior_normal_init_duration_hash=runtime_hash, prior_normal_init_exact_reuse=False)
    del frame, selected, selected_again, model, count, persisted_count, case
    gc.collect()
    return result


def main():
    started = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (30 * 1024 ** 3, 30 * 1024 ** 3))
    csv.field_size_limit(sys.maxsize)
    assert git('rev-parse', 'HEAD') == HEAD and not git('status', '--porcelain')
    import frontier.config
    assert Path(frontier.config.__file__).resolve().is_relative_to(CLEAN)
    final = read(EVIDENCE / 'final_acceptance02.json')
    assert final['status'] == 'PASS' and final['quality_policy'] == POLICY
    registry = PredictionModelRegistry()
    result = dict(task_id=TASK_ID, started_at_utc=datetime.now(timezone.utc).isoformat(),
        clean_worktree=str(CLEAN), clean_head=HEAD, submodule=git('submodule', 'status'),
        python=sys.version, python_executable=sys.executable,
        versions=dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
        numerical_population=admitted_population(), families=[])
    for family in final['families']:
        result['families'].append(verify_family(family, registry))
        print(json.dumps({key: result['families'][-1][key] for key in ('case', 'role', 'duration_hash', 'count_hash',
                                                                    'prior_normal_init_duration_hash', 'status')}), flush=True)
    assert not git('status', '--porcelain')
    result.update(status='PASS', finished_at_utc=datetime.now(timezone.utc).isoformat(),
        wall_seconds=time.monotonic() - started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        estimator_creation=0, fits=0, cache_writes=0, raw_csv_hydration=0, actual_runtime_initialization='NOT_RUN',
        global_actual_position_coverage='UNVERIFIED', routing_switch='UNVERIFIED', clean_G_E='UNVERIFIED')
    with (OUT / 'result02.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({key: result[key] for key in ('status', 'wall_seconds', 'peak_rss_kib', 'estimator_creation', 'fits', 'cache_writes')}), flush=True)


if __name__ == '__main__':
    main()
