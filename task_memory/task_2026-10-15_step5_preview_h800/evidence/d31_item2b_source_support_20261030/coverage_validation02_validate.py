"""Verify rejection behavior on declared source-valid constructed inputs."""
import importlib.util
import json
from pathlib import Path
from collections import Counter
from frontier.config import MetricsConfig, RandomForrestExecutionTimePredictorConfig, ReplicaConfig, global_vars
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.profiling.moe.inputs import MoERoutingProfileInput, MoESourceFrame
from frontier.types import ClusterType, MeasurementType

path=Path('/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_coverage.py')
spec=importlib.util.spec_from_file_location('coverage_command',path)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
root=Path('/data/ycfeng/tmp/d31_inventory_20261030/coverage_validation02')
analysis=Path('/data/ycfeng/tmp/d31_item2b_analysis_20261029')
manager=ExecutionTimePredictionModelManager({},MetricsConfig(cache_dir=str(root/'registry'),output_dir=str(root),write_metrics=False))
module.load_models(json.loads((analysis/'resume02/summary.json').read_text()),analysis/'native01',manager)
options=json.loads(Path('/data/ycfeng/tmp/step5_d31_profiles_20261026/options05/predictor_options_h200_64_host.json').read_text())
config=RandomForrestExecutionTimePredictorConfig(**options)
global_vars.SYS_ARCH='pd-disaggregation'; global_vars.DECODE_CUDA_GRAPH_MODE='full_and_piecewise'; global_vars.USE_CUDA_GRAPH=False

def replica(dp):
    return ReplicaConfig(model_name='stepfun-ai/Step-5-Preview',device='h200',network_device='h200_dgx',attn_tensor_parallel_size=8,attn_dp=dp,moe_tensor_parallel_size=1,moe_expert_parallel_size=dp*8,moe_routing_distribution_type='position_cyclic',moe_all2all_backend='allgather_reducescatter')
def item(name,dp,live=9,width=16,context=6160):
    return MoERoutingProfileInput(name,tuple(MoESourceFrame(lane,(1,)*live,(context,)*live,width,'standalone_legacy') for lane in range(dp)),dp*width,'operator_curves')

cases=[('missing_ordered_direction',replica(4),ClusterType.DECODE,item('CONSTRUCTED_CONTEXT6162',4,context=6162)),('missing_source_live_key',replica(4),ClusterType.DECODE,item('CONSTRUCTED_LIVE5',4,live=5)),('new_gathered_width',replica(4),ClusterType.DECODE,item('CONSTRUCTED_WIDTH32',4,width=32)),('wrong_topology',replica(2),ClusterType.DECODE,item('CONSTRUCTED_DP2',2)),('wrong_role',replica(4),ClusterType.PREFILL,item('CONSTRUCTED_PREFILL',4))]
results=[]
for name,rep,role,source in cases:
    predictor=module.CurveCoveragePredictor(rep,role,config,manager)
    rows=list(module.input_queries(predictor,source,MeasurementType.KERNEL_ONLY))
    reasons=Counter(row['reason'] for row in rows if not row['supported'])
    assert reasons,name
    if name in ('new_gathered_width','wrong_topology','wrong_role'):
        assert all(not row['supported'] and row['reason']=='missing_native_expert_partition' for row in rows),name
    if name=='missing_ordered_direction':
        assert any(row['ep_rank']==1 and 'ordered-count domain' in (row['reason'] or '') for row in rows)
    if name=='missing_source_live_key':
        assert any(row['scope']=='source_local' and 'exact physical/live' in (row['reason'] or '') for row in rows)
    result=dict(case=name,queries=len(rows),supported=sum(row['supported'] for row in rows),rejected=sum(not row['supported'] for row in rows),reasons=dict(reasons),source_input=source.to_json(),observation_kind='constructed_source_input_not_measurement')
    results.append(result)
    print(json.dumps({key:value for key,value in result.items() if key!='source_input'}))
try:
    predictor.method_for_modes(('NONE','FULL','FULL','FULL'))
except ValueError as exc:
    print('mixed_graph_mode_rejected',str(exc))
else:
    raise AssertionError('Mixed forward modes were admitted')
(root/'results.json').write_text(json.dumps(results,indent=2)+'\n')
print('PASS')
