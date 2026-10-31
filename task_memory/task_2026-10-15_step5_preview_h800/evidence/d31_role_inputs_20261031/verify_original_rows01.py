"""Verify role paths preserve the two original qualified source observations."""
from pathlib import Path
import json
import pandas as pd
from frontier.config import ReplicaConfig, RandomForrestExecutionTimePredictorConfig
from frontier.execution_time_predictor.measurement_input_paths import resolve_measurement_input_paths
from frontier.execution_time_predictor.moe_dataset_training import position_moe_operator_facts
from frontier.execution_time_predictor.step5 import step5_operator_training_rows
from frontier.types import ClusterType, MeasurementType

root = Path(__file__).resolve().parent
prior = json.loads((root / 'binding_result01.json').read_text())
replica = ReplicaConfig(model_name='stepfun-ai/Step-5-Preview', device='h200', network_device='h200_dgx',
    attn_tensor_parallel_size=8, attn_dp=4, moe_tensor_parallel_size=1, moe_expert_parallel_size=32,
    moe_routing_distribution_type='position_cyclic')
# The small complete PREFILL package supplies both native routed-group contracts.
source = pd.read_csv(prior['sources'][0]['original_path'], float_precision='round_trip')
assert len(source) == 72
facts = next(group['moe_gating_routing_topk'] for group in position_moe_operator_facts(source, replica)
             if group['moe_gating_routing_topk']['row_metadata']['moe_layer_ids'] == '3-87')
rows = pd.read_csv(root / 'selected_original_rows.csv.gz', float_precision='round_trip')
config = RandomForrestExecutionTimePredictorConfig(moe_kernel_only_input_file=str(root / 'original_rows' / '{CLUSTER_TYPE}.csv'))
results = []
for index, role in enumerate((ClusterType.PREFILL, ClusterType.DECODE)):
    path = Path(resolve_measurement_input_paths(config, MeasurementType.KERNEL_ONLY,
        device=replica.device, model=replica.model_name, network_device=replica.network_device,
        cluster_type=role).moe)
    path.parent.mkdir(exist_ok=True)
    rows.iloc[[index]].to_csv(path, index=False)
    selected = pd.read_csv(path, float_precision='round_trip')
    pd.testing.assert_frame_equal(selected, rows.iloc[[index]].reset_index(drop=True))
    context = dict(operator_facts=facts, cluster_type=str(role), input_file=str(path),
                   step5_generic_compute=replica.model_config)
    admitted, identity = step5_operator_training_rows('moe_gating_routing_topk', selected,
        context, MeasurementType.KERNEL_ONLY)[0]
    assert identity['measurement_identity']['native_source'] == prior['sources'][index]['native_source']
    assert len(admitted) == 1
    results.append(dict(role=str(role), selected_path=str(path), rows=len(admitted), original_source_unchanged=True))
try:
    step5_operator_training_rows('moe_gating_routing_topk', rows, context, MeasurementType.KERNEL_ONLY)
except ValueError as error:
    rejection = str(error)
    assert rejection == prior['combined_selector_error']
else:
    raise AssertionError('Combined source generations must remain rejected')
result = dict(role_inputs=results, combined_source_rejection=rejection, models_fitted=False,
              support_queried=False, price_publication=False)
(root / 'original_rows_verification01.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
