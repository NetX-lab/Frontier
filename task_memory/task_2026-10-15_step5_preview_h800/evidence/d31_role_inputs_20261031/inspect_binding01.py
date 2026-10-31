"""Check whether the existing shared P/D input can retain original role bindings."""
from datetime import datetime, timezone
from pathlib import Path
import json
import traceback

import pandas as pd

from frontier.config import ClusterConfig, ReplicaConfig, RandomForrestExecutionTimePredictorConfig
from frontier.execution_time_predictor.moe_dataset_training import position_moe_operator_facts, select_moe_operator_features
from frontier.execution_time_predictor.step5 import step5_operator_training_rows
from frontier.moe_routing_runtime import filter_moe_operator_rows
from frontier.types import MeasurementType

OUT = Path(__file__).resolve().parent
RESULTS = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results')
replica = ReplicaConfig(model_name='stepfun-ai/Step-5-Preview', device='h200',
    network_device='h200_dgx', attn_tensor_parallel_size=8, attn_dp=4,
    moe_tensor_parallel_size=1, moe_expert_parallel_size=32,
    moe_routing_distribution_type='position_cyclic')
frames, sources = {}, []
for role in ('prefill', 'decode'):
    root = RESULTS / f'item2b_h20064_{role}_kernel_only_20261030_01'
    receipt = json.loads((root / 'collection.json').read_text())
    artifact = next(item for item in receipt['files'] if '/train/' in item['path'])
    rows_read = 72 if role == 'prefill' else 1
    frame = pd.read_csv(artifact['path'], nrows=rows_read, float_precision='round_trip')
    assert len(frame) == rows_read and frame.gathered_physical_rows.nunique() == 1
    if role == 'prefill':
        facts = next(group['moe_gating_routing_topk'] for group in position_moe_operator_facts(frame, replica)
            if group['moe_gating_routing_topk']['row_metadata']['moe_layer_ids'] == '3-87')
    selected = filter_moe_operator_rows(frame, operator_facts=facts,
        requested_runtime_path='position_cyclic', source_name=artifact['path'])
    selected, _ = select_moe_operator_features('moe_gating_routing_topk', selected, operator_facts=facts)
    # One original qualified source row is sufficient for the identity check.
    selected = selected.iloc[:1].copy()
    base = 'time_stats.moe_gating_routing_topk.'
    cv = float(selected.iloc[0][base+'std']) / float(selected.iloc[0][base+'mean'])
    assert cv <= 0.05
    context = dict(operator_facts=facts, cluster_type=role, input_file=artifact['path'],
        step5_generic_compute=replica.model_config)
    single, identity = step5_operator_training_rows('moe_gating_routing_topk', selected,
        context, MeasurementType.KERNEL_ONLY)[0]
    frames[role] = selected
    sources.append(dict(role=role, original_path=artifact['path'], original_sha256=artifact['sha256'],
        rows_read=rows_read, input_id=selected.iloc[0].moe_input_id,
        gathered_width=int(selected.iloc[0].gathered_physical_rows), cv=cv,
        independent_selector_rows=len(single), native_source=identity['measurement_identity']['native_source']))

assert frames['prefill'].native_binding.iloc[0] == frames['decode'].native_binding.iloc[0]
assert frames['prefill'].gathered_physical_rows.iloc[0] == frames['decode'].gathered_physical_rows.iloc[0]
combined = pd.concat([frames['prefill'], frames['decode']], ignore_index=True)
combined.to_csv(OUT / 'selected_original_rows.csv.gz', index=False)
try:
    step5_operator_training_rows('moe_gating_routing_topk', combined, context, MeasurementType.KERNEL_ONLY)
except ValueError as error:
    combined_error = str(error)
    (OUT / 'combined_error.txt').write_text(traceback.format_exc())
else:
    combined_error = None

config = object.__new__(ClusterConfig)
config.execution_time_predictor_config = RandomForrestExecutionTimePredictorConfig()
prefill = config._create_execution_time_predictor_config_for_cluster('prefill')
decode = config._create_execution_time_predictor_config_for_cluster('decode')
result = dict(generated_at_utc=datetime.now(timezone.utc).isoformat(), sources=sources,
    per_role_selector_passed=True, combined_selector_error=combined_error,
    actual_role_configs_share_input_object=prefill is decode,
    current_role_input_override_fields=[name for name in ClusterConfig.__dataclass_fields__
        if ('prefill' in name or 'decode' in name) and 'input_file' in name],
    full_csvs_extracted=False, models_fitted=False, support_queried=False,
    price_publication=False, routing_switch=False)
(OUT / 'binding_result01.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps({key:value for key,value in result.items() if key != 'sources'}, indent=2))
