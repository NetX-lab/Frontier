"""Verify candidate provenance, priced targets, physical isolation and heldout errors."""
from collections import Counter
import csv
import json
import os
from pathlib import Path
import pickle
import resource
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
CLEAN = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package')
TASK = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800')
resource.setrlimit(resource.RLIMIT_AS, (31457280 * 1024, 31457280 * 1024))
os.environ.update(PYTHONPATH=str(CLEAN), TMPDIR=str(ROOT / 'tmp'), PYTHONDONTWRITEBYTECODE='1',
                  OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  NUMEXPR_NUM_THREADS='1', BLIS_NUM_THREADS='1')
sys.path.insert(0,str(CLEAN))

import pandas as pd
from frontier.execution_time_predictor.moe_dataset_training import position_moe_operator_facts, select_moe_operator_features
from frontier.execution_time_predictor.prediction_model_identity import _build_exact_feature_lookup
from frontier.execution_time_predictor.step5 import step5_operator_training_rows
from frontier.moe_load_imbalance import moe_source_local_features
from frontier.moe_routing_runtime import filter_moe_operator_rows
from frontier.profiling.moe.inputs import read_routing_profile_inputs
from frontier.types import ClusterType
from tests.integration.step5_pd.moe_curve_analysis import errors, query_model
from tests.integration.step5_pd.moe_qualified_models import (
    digest, load_case, measurement_identity, original_model, partition_key, validate_candidate_model,
)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def observation_key(row):
    return tuple(row[k] for k in ('method','operator','native_binding','gathered_physical_rows',
        'moe_input_id','moe_layer_ids','moe_frame_scope','moe_source_lane_id','moe_ep_rank'))


def main():
    output = ROOT / 'candidate_audit02.json'
    assert not output.exists(), 'Inspect the existing audit instead of repeating it'
    state = read(ROOT / 'execution02.json')
    assert state['status'] == 'QUALIFICATION_COMPLETE_PENDING_AUDIT'
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=CLEAN,text=True).strip() == state['frontier_commit']
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=CLEAN,text=True)
    target = Path(state['target'])
    receipt = read(state['receipt'])
    consumer = read(target.with_suffix('.consumer.json'))
    summary = read(ROOT / 'candidate02/summary.json')
    assert consumer['status'] == 'PASS' and summary['status'] == 'COMPLETE'
    assert receipt['quality_policy'] == summary['quality_policy'] == consumer['quality_policy']
    assert digest(target) == receipt['target_sha256'] == summary['input_sha256']
    assert digest(state['receipt']) == consumer['source_receipt_sha256']
    assert summary['heldout_rows_promoted'] == summary['unpaired_heldout_rows'] == summary['count_mismatches'] == 0
    case = load_case(Path(state['receipt']))
    frame = pd.read_csv(target,float_precision='round_trip')
    parts = {partition_key(part):part for part in summary['partitions']}
    models, contexts, records = {}, {}, []
    cache = ROOT / 'candidate02/CUDA_EVENT/cache'
    seeds = read(ROOT / 'candidate02/cache_sources.json')
    assert all(Path(seed['path']).is_relative_to(ROOT / 'analysis02/CUDA_EVENT/cache') for seed in seeds)
    assert all(digest(seed['path']) == seed['sha256'] for seed in seeds)
    seed_byte_changes = [dict(source=seed['path'],copy=seed['copy'],initial_sha256=seed['sha256'],
        final_sha256=digest(seed['copy'])) for seed in seeds if digest(seed['copy']) != seed['sha256']]
    for group in position_moe_operator_facts(frame,case.replica):
        for name, facts in group.items():
            rows = filter_moe_operator_rows(frame,operator_facts=facts,
                requested_runtime_path='position_cyclic',source_name=str(target))
            selected, bound = step5_operator_training_rows(name,rows,dict(operator_facts=facts,
                cluster_type=str(case.role),input_file=str(target),step5_generic_compute=case.replica.model_config),case.method)[0]
            selected, features = select_moe_operator_features(name,selected,operator_facts=bound['operator_facts'])
            metadata = bound['operator_facts']['row_metadata']
            key = (facts['spec'].profiling_name(),metadata['moe_layer_ids'],
                   int(metadata['gathered_physical_rows']),metadata['native_binding'])
            part = parts[key]
            if not part['fitted']:
                records.append(dict(operator=key[0],layer=key[1],width=key[2],fitted=False,error=part.get('error')))
                continue
            path, = cache.glob('*_'+part['model_hash']+'.pkl')
            with path.open('rb') as stream:
                model = pickle.load(stream)
            count = model._frontier_kernel_count_model
            previous = original_model(case,key)
            for current, prior in ((model,previous),(count,previous._frontier_kernel_count_model)):
                current_estimator = {k:v for k,v in vars(current).items() if not k.startswith('_frontier_')}
                prior_estimator = {k:v for k,v in vars(prior).items() if not k.startswith('_frontier_')}
                assert pickle.dumps(current_estimator) == pickle.dumps(prior_estimator)
            identity = measurement_identity(model)
            assert identity == bound['measurement_identity'] == measurement_identity(count)
            assert identity['source_revision'] == state['frontier_commit']
            assert identity['measurement_type'] == 'CUDA_EVENT'
            assert json.loads(identity['selected_native_metadata'])['prediction_cluster_type'] == str(ClusterType.PREFILL)
            assert json.loads(identity['selected_native_metadata'])['native_binding'] == key[3]
            assert model._frontier_target_col == part['duration_target']
            assert count._frontier_target_col == f'time_stats.{key[0]}.kernel_count'
            assert model._frontier_feature_names == count._frontier_feature_names == features
            validate_candidate_model(case,key,model)
            assert model._frontier_exact_lookup == _build_exact_feature_lookup(selected,features,part['duration_target'])
            assert count._frontier_exact_lookup == _build_exact_feature_lookup(selected,features,count._frontier_target_col)
            assert set(selected.moe_input_id) <= case.train_ids
            assert set(selected.moe_input_id).isdisjoint(case.inputs)
            source_rows = [dict(input_id=row.moe_input_id,physical=int(json.loads(row.routing_input)['source_frames'][int(row.moe_source_lane_id)]['physical_rows']),
                live=int(row.live_routing_token_count)) for row in selected.itertuples()] if facts['spec'].ep_agnostic else []
            contexts[key] = bound
            models[key] = model
            records.append(dict(operator=key[0],layer=key[1],width=key[2],native_binding=key[3],fitted=True,
                model_path=str(path),model_sha256=digest(path),model_hash=model._frontier_model_hash,
                count_hash=count._frontier_model_hash,features=features,duration_target=model._frontier_target_col,
                count_target=count._frontier_target_col,measurement_identity=identity,train_rows=len(selected),
                train_input_ids=sorted(set(selected.moe_input_id)),source_rows=source_rows,
                reused_exact_cache=part['reused_exact_cache'],exact_duration_count_keys=len(model._frontier_exact_lookup)))
    with (ROOT / 'analysis02/heldout_predictions.csv').open(newline='') as stream:
        original = {observation_key(row):row for row in csv.DictReader(stream)}
    with (ROOT / 'candidate02/heldout_predictions.csv').open(newline='') as stream:
        heldout = list(csv.DictReader(stream))
    assert len(original) == len(heldout) == summary['heldout_rows']
    assert original.keys() == {observation_key(row) for row in heldout}
    for row in heldout:
        old = original[observation_key(row)]
        for field in ('actual_ms','actual_min_ms','actual_max_ms','actual_mean_ms','actual_std_ms',
                      'actual_kernel_count','samples','raw_actual_ms','raw_actual_std_ms'):
            assert row[field] == old[field]
        if row['domain_membership'] == 'inside':
            absolute, relative = errors(float(row['actual_ms']),float(row['predicted_ms']))
            assert absolute == float(row['absolute_error_ms']) and relative == float(row['relative_error'])
            assert float(row['actual_kernel_count']) == float(row['predicted_kernel_count'])
    assert errors(0,1) == (1,None)
    per_operator = []
    for operator in sorted({row['operator'] for row in heldout}):
        rows = [row for row in heldout if row['operator'] == operator]
        qualified = [row for row in rows if row['observation_admitted'] == 'True']
        inside = [row for row in qualified if row['domain_membership'] == 'inside']
        maximum = max(inside,key=lambda row:float(row['relative_error']),default=None)
        per_operator.append(dict(operator=operator,heldout_rows=len(rows),qualified_rows=len(qualified),
            supported_qualified_rows=len(inside),domain_membership=dict(Counter(row['domain_membership'] for row in rows)),
            maximum_relative_error=None if maximum is None else float(maximum['relative_error']),
            maximum_error_observation=maximum))
    old_keys_path = TASK / 'evidence/d31_gate_physical_20261031_01/support_entry03/h200_32/missing_keys.json'
    former = [entry for entry in read(old_keys_path) if entry['key']['role'] == 'PREFILL'
              and entry['key']['method'] == 'CUDA_EVENT']
    frozen = {item.moe_input_id:item for item in read_routing_profile_inputs(ROOT / 'inputs/moe_inputs_train.json')}
    frozen.update(case.inputs)
    support = []
    isolation = []
    for entry in former:
        query = entry['key']
        matching = [key for key in models if key[:3] == (query['operator'],query['moe_layer_ids'],query['gathered_physical_rows'])]
        assert len(matching) == 1, 'Former query must retain exactly one native partition'
        key, = matching
        model = models[key]
        bound = contexts[key]
        assert bound['cluster_type'] == str(ClusterType.PREFILL)
        if 'gating_runtime_context' in measurement_identity(model):
            assert measurement_identity(model)['gating_runtime_context'] == query['gating_context']
        features = moe_source_local_features(query['operator'],physical_rows=query['source_physical_rows'],
                                             live_rows=query['source_live_rows'])
        if 'live_routing_token_count' in model._frontier_feature_names:
            features['live_routing_token_count'] = query['source_live_rows']
        assert set(features) == set(model._frontier_feature_names)
        item = next(frozen[input_id] for input_id in entry['input_ids'] if input_id in frozen)
        assert item.gathered_physical_rows == query['gathered_physical_rows']
        assert (not any(source.live_rows for source in item.source_frames)) == query['all_dummy']
        assert any((source.physical_rows,source.live_rows) ==
                   (query['source_physical_rows'],query['source_live_rows']) for source in item.source_frames)
        actual_query = SimpleNamespace(moe_frame_scope='source_local',expert_token_counts=None,
            routing_input=json.dumps(item.to_json()),
            gathered_physical_rows=query['gathered_physical_rows'])
        prediction = query_model(model,actual_query,features)
        support.append(dict(original_query=entry,native_binding=key[3],features=features,**prediction))
        if query['operator'] == 'moe_gating_linear':
            live = dict(features,live_routing_token_count=1)
            idle_key = tuple(float(features[name]) for name in model._frontier_feature_names)
            live_key = tuple(float(live[name]) for name in model._frontier_feature_names)
            assert idle_key != live_key and idle_key in model._frontier_exact_lookup
            try:
                model._frontier_moe_curve_support.validate(model,live,gathered_width=query['gathered_physical_rows'])
                live_result = 'SUPPORTED_SEPARATE_EXACT_KEY'
            except ValueError as error:
                live_result = str(error)
            isolation.append(dict(layer=key[1],physical_rows=query['source_physical_rows'],idle_key=idle_key,
                active_same_physical_key=live_key,active_same_physical_result=live_result,
                distinct_exact_keys=True,one_live_row_is_not_idle=True))
    result = dict(status='PASS',task_id=state['task_id'],quality_policy=summary['quality_policy'],
        target=str(target),target_sha256=digest(target),source_target_count_proof=records,
        heldout_rows=len(heldout),qualified_heldout_rows=summary['qualified_heldout_rows'],
        supported_qualified_heldout_rows=summary['supported_qualified_heldout_rows'],
        maximum_qualified_relative_error=summary['maximum_qualified_relative_error'],
        per_operator=per_operator,unavailable_or_rejected_rows=[row for row in heldout if row['domain_membership'] != 'inside'],
        former_cause_a_key_support=support,former_cause_a_evidence=dict(path=str(old_keys_path),sha256=digest(old_keys_path)),
        same_physical_gate_isolation=isolation,exact_lookups_recomputed_from_qualified_native_rows=True,
        duration_count_identities_and_prefill_role_verified=True,heldout_actual_fields_unchanged=True,
        zero_actual_relative_error='undefined (None)',zero_actual_observations=sum(float(row['actual_ms']) == 0 for row in heldout),
        count_mismatches=0,heldout_rows_promoted=0,price_publication=False,
        original_estimator_state_unchanged=True,seed_duration_pickle_byte_changes=seed_byte_changes,
        seed_pickle_change_cause='Existing _train_single_model reattaches paired counts and physical/count support, then persists the duration model (prediction_family_trainers.py:1697-1708); exact estimator state, identity, targets and lookups are verified separately',
        canonical_position_schedule_coverage=False,numerical_admission_owner='primary + analyzer')
    write(output,result)
    print(json.dumps({key:value for key,value in result.items() if key not in (
        'source_target_count_proof','per_operator','unavailable_or_rejected_rows','former_cause_a_key_support')},indent=2))


if __name__ == '__main__':
    main()
