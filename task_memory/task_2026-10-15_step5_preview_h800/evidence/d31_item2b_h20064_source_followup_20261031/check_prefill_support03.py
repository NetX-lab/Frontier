"""Inspect newly fitted PREFILL models on existing observed source inputs only."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import gzip,hashlib,importlib.util,json,sys
repo=Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
entry=repo/'tests/integration/step5_pd/moe_curve_coverage.py'
spec=importlib.util.spec_from_file_location('d31_coverage',entry)
coverage=importlib.util.module_from_spec(spec);spec.loader.exec_module(coverage)
from frontier.config import ReplicaConfig,MetricsConfig,RandomForrestExecutionTimePredictorConfig,global_vars
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.profiling.moe.inputs import read_routing_profile_inputs
from frontier.types import ClusterType
root=Path('/data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01')
original=Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01')
case=sys.argv[1];assert case=='h200_64';dp=4
output=root/(case+'_prefill_support03');output.mkdir(exist_ok=False)
inputs_root=Path('/data/ycfeng/tmp/d31_inventory_20261030')/(case+'_coverage01')
inventory_root=Path('/data/ycfeng/tmp/d31_inventory_20261030')/(case+'_source02')
config=RandomForrestExecutionTimePredictorConfig(**json.loads(Path('/data/ycfeng/tmp/step5_d31_profiles_20261026/options05',f'predictor_options_{case}_host.json').read_text()))
from tests.integration.step5_pd.frontier_workload import DEVICES,CASES
device,network_device=DEVICES[CASES[case]['gpu_type']]
replica=ReplicaConfig(model_name='stepfun-ai/Step-5-Preview',device=device,network_device=network_device,attn_tensor_parallel_size=8,attn_dp=dp,moe_tensor_parallel_size=1,moe_expert_parallel_size=8*dp,moe_routing_distribution_type='position_cyclic',moe_all2all_backend='allgather_reducescatter')
engine=json.loads((repo/'tests/integration/step5_pd/canonical_run_h200.json').read_text())['engine']
global_vars.SYS_ARCH='pd-disaggregation';global_vars.DECODE_CUDA_GRAPH_MODE=engine['compilation_config']['cudagraph_mode'].lower();global_vars.USE_CUDA_GRAPH=False
manager=ExecutionTimePredictionModelManager({},MetricsConfig(cache_dir=str(output/'registry'),output_dir=str(output),write_metrics=False))
model_receipts=[]
for method in ('cuda_event','kernel_only'):
 run=(root/'results'/'item2b_h20064_prefill_cuda_event_source_followup_20261031_01' if method=='cuda_event' else original/'results'/'item2b_h20064_prefill_kernel_only_20261030_01')
 collection=json.loads((run/'collection.json').read_text());assert collection['status']=='ANALYSIS_COMPLETE' and collection['analysis_exit_code']==0
 analysis=run/'analysis01';model_receipts.extend(coverage.load_models(json.loads((analysis/'summary.json').read_text()),analysis,manager))
predictor=coverage.CurveCoveragePredictor(replica,ClusterType.PREFILL,config,manager)
uses=Counter()
with gzip.open(inventory_root/'source_forwards.jsonl.gz','rt') as stream:
 for line in stream:
  row=json.loads(line)
  if row['role']=='PREFILL':uses[row['input_index'],tuple(row['graph_modes'])]+=1
inputs=read_routing_profile_inputs(inputs_root/'prefill_inputs.json')
queries=[];initialization=[]
for method in (coverage.MeasurementType.CUDA_EVENT,coverage.MeasurementType.KERNEL_ONLY):
 family=predictor._measurement_family_name(method)
 for group in coverage.resolve_routed_layer_groups(replica.model_config):
  for model,binding,contract in predictor._step5_native_expert_models(family,group):
   try:predictor._validate_step5_curve_source_models(family,group,binding);error=None
   except ValueError as exc:error=str(exc)
   initialization.append(dict(method=method.value,moe_layer_ids=group.layer_range,gathered_width=binding['selected_native_metadata']['gathered_physical_rows'],paired_source_valid=error is None,error=error))
for i,item in enumerate(inputs):
 modes=[(mode,count) for (index,mode),count in uses.items() if index==i]
 assert modes
 for mode,count in modes:
  method=predictor.method_for_modes(mode)
  for row in coverage.input_queries(predictor,item,method):queries.append(dict(row,forwards=count,input_index=i,graph_modes=mode))
with (output/'queries.jsonl').open('x') as stream:
 for row in queries:stream.write(json.dumps(row,separators=(',',':'))+'\n')
missing={}
for row in queries:
 if not row['supported']:
  key=(row['method'],row['moe_layer_ids'],row['gathered_physical_rows'],row['scope'],row['operator'],row['source_physical_rows'],row['source_live_rows'],row['gating_context'],tuple(row['ordered_local_counts'] or ()),row['all_dummy'])
  missing.setdefault(key,row)
(output/'missing_queries.json').write_text(json.dumps(list(missing.values()),indent=2)+'\n')
result=dict(queried_at_utc=datetime.now(timezone.utc).isoformat(),case=case,purpose='SOURCE_FOLLOWUP_CUDA_EVENT_WITH_ORIGINAL_KERNEL_ONLY_ON_EXISTING_BALANCED_SCHEDULE_ONLY',source_entry_sha256=hashlib.sha256(entry.read_bytes()).hexdigest(),models=model_receipts,input_rows=len(inputs),observed_forward_modes=len(uses),queries=len(queries),supported_queries=sum(row['supported'] for row in queries),missing_unique_queries=len(missing),missing_reasons=dict(Counter(row['reason'] for row in missing.values())),paired_source_initialization=initialization,status='PASS' if not missing and all(r['paired_source_valid'] for r in initialization) else 'INSUFFICIENT_EVIDENCE',decode_coverage_checked=False,position_priced_schedule_checked=False,price_publication=False,routing_switch=False)
(output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='models'},indent=2))
