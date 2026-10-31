"""Check raw role-specific overrides at the predictor's stored-path boundary."""
from pathlib import Path
import json
from frontier.config import ReplicaConfig, RandomForrestExecutionTimePredictorConfig
from frontier.types import ClusterType
from tests.unit.test_measurement_path_precedence import _PathProbePredictor

replica = ReplicaConfig(device='a100', network_device='a100_pairwise_nvlink', model_name='meta-llama/Llama-2-7b-hf')
result = []
for role in (ClusterType.PREFILL, ClusterType.DECODE):
    predictor = object.__new__(_PathProbePredictor)
    predictor._config = RandomForrestExecutionTimePredictorConfig()
    predictor._replica_config = replica
    predictor._model_config = replica.model_config
    predictor._cluster_type = role
    predictor._initialize_file_paths({'moe_kernel_only_input_file': '{CLUSTER_TYPE}/explicit.csv'})
    actual = predictor._moe_input_file_kernel_only
    assert actual == f'{role}/explicit.csv'
    result.append({'role':str(role),'stored_path':actual})
Path(__file__).with_name('raw_override_verification01.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
