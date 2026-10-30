import importlib.util
import json
from pathlib import Path
from collections import Counter

from frontier.config import MetricsConfig, RandomForrestExecutionTimePredictorConfig, ReplicaConfig, global_vars
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.profiling.moe.inputs import read_routing_profile_inputs
from frontier.types import ClusterType, MeasurementType

path=Path('/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_coverage.py')
spec=importlib.util.spec_from_file_location('coverage_command',path)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
root=Path('/data/ycfeng/tmp/d31_inventory_20261030/coverage_validation01')
analysis=Path('/data/ycfeng/tmp/d31_item2b_analysis_20261029')
manager=ExecutionTimePredictionModelManager({},MetricsConfig(cache_dir=str(root/'registry'),output_dir=str(root),write_metrics=False))
receipts=module.load_models(json.loads((analysis/'resume02/summary.json').read_text()),analysis/'native01',manager)
replica=ReplicaConfig(model_name='stepfun-ai/Step-5-Preview',device='h200',network_device='h200_dgx',attn_tensor_parallel_size=8,attn_dp=4,moe_tensor_parallel_size=1,moe_expert_parallel_size=32,moe_routing_distribution_type='position_cyclic',moe_all2all_backend='allgather_reducescatter')
options=json.loads(Path('/data/ycfeng/tmp/step5_d31_profiles_20261026/options05/predictor_options_h200_64_host.json').read_text())
config=RandomForrestExecutionTimePredictorConfig(**options)
global_vars.SYS_ARCH='pd-disaggregation'
global_vars.DECODE_CUDA_GRAPH_MODE='full_and_piecewise'
global_vars.USE_CUDA_GRAPH=False
predictors={role:module.CurveCoveragePredictor(replica,role,config,manager) for role in (ClusterType.PREFILL,ClusterType.DECODE)}
print('dimensions',replica.total_expert_num,replica.router_topk,'loaded_models',len(receipts))
for role,predictor in predictors.items():
    print(role,{mode:predictor.method_for_modes((mode,)*4).value for mode in ('NONE','FULL','PIECEWISE')})
inputs=read_routing_profile_inputs('/data/ycfeng/tmp/step5_item2b_curves_20261029_04/inputs/decode_dp4_heldout.json')
results=[]
for item in inputs:
    for method in (MeasurementType.KERNEL_ONLY,MeasurementType.CUDA_EVENT):
        results.extend(module.input_queries(predictors[ClusterType.DECODE],item,method))
counts=Counter((row['method'],row['supported']) for row in results)
print('queries',dict(counts))
(root/'query_results.json').write_text(json.dumps(results,indent=2)+'\n')
assert counts['KERNEL_ONLY',True]==336
assert counts['KERNEL_ONLY',False]==0
assert counts['CUDA_EVENT',False]>0
assert predictors[ClusterType.PREFILL].method_for_modes(('NONE',)*4) is MeasurementType.CUDA_EVENT
assert predictors[ClusterType.PREFILL].method_for_modes(('FULL',)*4) is MeasurementType.KERNEL_ONLY
print('PASS')
