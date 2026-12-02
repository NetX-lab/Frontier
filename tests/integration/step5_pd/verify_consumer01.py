"""Validate exported physical frames through the existing production consumer."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

from frontier.config import ReplicaConfig
from frontier.execution_time_predictor.moe_dataset_training import (
    position_moe_operator_facts, select_moe_operator_features,
)
from frontier.execution_time_predictor.step5 import step5_operator_training_rows
from frontier.moe_routing_runtime import filter_moe_operator_rows
from frontier.types import ClusterType, MeasurementType
from tests.integration.step5_pd.frontier_workload import DEVICES, MODEL
from tests.integration.step5_pd.moe_curve_analysis import cell_keys, observation_quality, pricing_declaration

SCRIPT_ROOT = Path(__file__).resolve().parent
FIXTURE_ROOT = SCRIPT_ROOT.parents[1] / "fixtures/vllm_versions/step-5-preview/decode_sequence"
ROOT = SCRIPT_ROOT


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def verify(path):
    receipt_path = path.with_suffix('.receipt.json')
    source = json.loads(receipt_path.read_text())
    if 'quality_policy' not in source:
        raise ValueError('Qualified input receipt is missing quality_policy; regenerate the receipt')
    output = path.with_suffix('.consumer.json')
    assert not output.exists(), 'Inspect the completed validation instead of repeating it'
    assert source['status'] == 'EXPORTED_FIELDS_VERIFIED'
    assert source['target'] == str(path) and digest(path) == source['target_sha256']
    frame = pd.read_csv(path)
    method = MeasurementType(source['method'])
    role = ClusterType[source['role']]
    assert len(frame) == source['retained_rows']
    assert frame.measurement_type.eq(method.value).all()
    assert frame.evidence_kind.eq('native_measurement').all()
    expected = {tuple(row[1:]) for row in source['retained_physical_cells']}
    assert len(expected) == len(frame) and set(cell_keys(frame)) == expected
    device, network = DEVICES['H200']
    dp = 2 if source['case'] == 'h200_32' else 4
    replica = ReplicaConfig(model_name=MODEL, device=device, network_device=network,
        attn_tensor_parallel_size=8, attn_dp=dp, moe_tensor_parallel_size=1,
        moe_expert_parallel_size=8 * dp, moe_routing_distribution_type='position_cyclic',
        moe_all2all_backend='allgather_reducescatter')
    records = []
    seen = set()
    for group in position_moe_operator_facts(frame, replica):
        for name, facts in group.items():
            rows = filter_moe_operator_rows(frame, operator_facts=facts,
                requested_runtime_path='position_cyclic', source_name=str(path))
            selected, context = step5_operator_training_rows(name, rows, dict(
                operator_facts=facts, cluster_type=str(role), input_file=str(path),
                step5_generic_compute=replica.model_config), method)[0]
            assert len(selected) == len(rows)
            facts = context['operator_facts']
            selected, features = select_moe_operator_features(name, selected, operator_facts=facts)
            quality = observation_quality(selected, facts['spec'].profiling_name(),
                expected_samples=20, quality_policy=source['quality_policy'],
                context=context, measurement_type=method)
            assert all(row['admitted'] for row in quality)
            seen.update(cell_keys(selected))
            identity = json.dumps(context['measurement_identity'], sort_keys=True,
                                  separators=(',', ':'))
            records.append(dict(operator=facts['spec'].profiling_name(),
                layer=facts['row_metadata']['moe_layer_ids'],
                gathered_width=facts['row_metadata']['gathered_physical_rows'],
                selected_rows=len(selected), features=features,
                **pricing_declaration(facts['spec'].profiling_name(), context),
                maximum_cv=max(row['cv'] for row in quality),
                raw_rejected_observations=sum(not row['raw_admitted'] for row in quality),
                quality=quality,
                single_kernel_std_observations=sum(row['admission'] == 'single_kernel_std' for row in quality),
                measurement_identity_sha256=hashlib.sha256(identity.encode()).hexdigest()))
    assert seen == expected
    result = dict(status='PASS', case=source['case'], role=source['role'], method=source['method'],
        target=str(path), target_sha256=source['target_sha256'], quality_policy=source['quality_policy'],
        source_receipt_sha256=digest(receipt_path), python=sys.version, pandas=pd.__version__,
        physical_frames=len(frame), applicable_observations=sum(x['selected_rows'] for x in records),
        single_kernel_std_observations=sum(x['single_kernel_std_observations'] for x in records),
        partitions=records, production_csv_reader='pandas.read_csv(default arguments)',
        complete_physical_contract=True, heldout_rows_promoted=0, models_refitted=False,
        original_models_reused=False, numerical_accuracy_verified=False,
        price_publication=False, canonical_position_schedule_coverage=False,
        finished_at_utc=datetime.now(timezone.utc).isoformat())
    output.write_text(json.dumps(result, indent=2) + '\n')
    print('CONSUMER_PASS', source['case'], source['role'], source['method'],
          len(frame), len(records), result['applicable_observations'], flush=True)


if __name__ == '__main__':
    for argument in sys.argv[1:]:
        verify(Path(argument).resolve())
