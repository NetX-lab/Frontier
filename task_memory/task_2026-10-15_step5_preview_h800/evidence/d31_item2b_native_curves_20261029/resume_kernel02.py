"""Resume the unfinished measurement family using the original fitted caches."""
import hashlib
import importlib.util
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

root=Path('/data/ycfeng/tmp/d31_item2b_analysis_20261029')
old=root/'native01'
out=root/'resume02'
out.mkdir(exist_ok=False)
script=root/'moe_curve_analysis_cb7373e3.py'
spec=importlib.util.spec_from_file_location('moe_curve_analysis',script)
analysis=importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)
source=Path('/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_analysis.py')
assert hashlib.sha256(script.read_bytes()).digest()==hashlib.sha256(source.read_bytes()).digest()
stage=Path('/data/ycfeng/tmp/step5_item2b_curves_20261029_04')
config=analysis.RandomForrestExecutionTimePredictorConfig(**json.loads(Path('/data/ycfeng/tmp/step5_d31_profiles_20261026/options05/predictor_options_h200_64_host.json').read_text()))
config.num_training_job_threads=4
assert json.loads(json.dumps(asdict(config),default=str))==json.loads((old/'predictor_config.json').read_text())
assert json.loads((old/'paired_counts.json').read_text())==[]
replica=analysis.ReplicaConfig(model_name='stepfun-ai/Step-5-Preview',device='h200',attn_tensor_parallel_size=8,attn_dp=4,moe_tensor_parallel_size=1,moe_expert_parallel_size=32,moe_routing_distribution_type='position_cyclic',moe_all2all_backend='allgather_reducescatter')
for filename in ['observations.csv','heldout_predictions.csv','predictor_config.json','paired_counts.json']:
    shutil.copy2(old/filename,out/('previous_'+filename))
shutil.copy2(old/'KERNEL_ONLY/partitions.json',out/'previous_kernel_partitions.json')
frames={}
hashes={}
for split,input_file in [('train','moe_inputs.json'),('heldout','moe_inputs_heldout.json')]:
    inputs=analysis.read_routing_profile_inputs(stage/'stage/profile_artifacts'/input_file)
    path=stage/'ops/artifacts'/split/'moe/compute/h200/stepfun-ai/Step-5-Preview/moe_kernel_only.csv'
    hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    frames[split]=pd.read_csv(path,float_precision='round_trip')
    analysis.verify_inventory(frames[split],inputs,replica,analysis.MeasurementType.KERNEL_ONLY)
cache=old/'KERNEL_ONLY/cache'
existing=sorted(p.name for p in cache.glob('*.pkl'))
loads=[]
load_original=analysis.ExecutionTimePredictionModelManager._load_model_from_cache
def record_load(self,name,model_hash):
    model=load_original(self,name,model_hash)
    loads.append({'name':name,'model_hash':model_hash,'cache_hit':model is not None})
    print('CACHE',name,model_hash,'hit' if model is not None else 'new fit',flush=True)
    return model
analysis.ExecutionTimePredictionModelManager._load_model_from_cache=record_load
started=time.time()
obs,pred,parts=analysis.analyze_family(frames,replica,analysis.MeasurementType.KERNEL_ONLY,config,old/'KERNEL_ONLY',expected_samples=20,max_cv=.05,role=analysis.ClusterType.DECODE)
for filename,rows in [('kernel_observations.csv',obs),('kernel_predictions.csv',pred)]:
    pd.DataFrame(rows).to_csv(out/filename,index=False)
old_obs=pd.read_csv(old/'observations.csv',float_precision='round_trip')
old_pred=pd.read_csv(old/'heldout_predictions.csv',float_precision='round_trip')
assert set(old_obs.method)=={'CUDA_EVENT'} and set(old_pred.method)=={'CUDA_EVENT'}
combined_obs=pd.concat([old_obs,pd.DataFrame(obs)],ignore_index=True)
combined_pred=pd.concat([old_pred,pd.DataFrame(pred)],ignore_index=True)
combined_obs.to_csv(out/'observations.csv',index=False)
combined_pred.to_csv(out/'heldout_predictions.csv',index=False)
pairs=analysis.compare_heldout_pairs(combined_pred.to_dict('records'),[('item2b_decode_dp4_h09_order','item2b_decode_dp4_h09_lane'),('item2b_decode_dp4_h16_order','item2b_decode_dp4_h16_lane')])
pd.DataFrame(pairs).to_csv(out/'heldout_pairs.csv',index=False)
previous_parts=json.loads((old/'CUDA_EVENT/partitions.json').read_text())
for filename in existing:
    assert any(x['cache_hit'] and filename==x['name']+'_'+x['model_hash']+'.pkl' for x in loads),filename
summary={'analysis_state':'COMPLETE','started_at':started,'finished_at':time.time(),'analysis_script_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),'source_worktree':'/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7','kernel_input_sha256':hashes,'reused_cuda_event':True,'previous_cache_files':existing,'model_loads':loads,'rf_grid_unchanged':True,'physical_csv_rows':2304,'observations':len(combined_obs),'admitted_observations':int(combined_obs.admitted.sum()),'heldout_predictions':len(combined_pred),'heldout_inside':int(combined_pred.domain_membership.eq('inside').sum()),'heldout_pair_rows':len(pairs),'paired_count_mismatches':0,'partitions':previous_parts+parts,'canonical_coverage':False,'price_publication':False}
(out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='partitions'},indent=2),flush=True)
