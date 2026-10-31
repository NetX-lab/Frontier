"""Freeze qualified L2 observations without publishing predictor inputs."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import hashlib,json,math
import pandas as pd
from frontier.config import ReplicaConfig
from frontier.types import ClusterType,MeasurementType
from frontier.operators.typed_contracts import parse_typed_operator_contracts
from frontier.execution_time_predictor.step5 import step5_operator_training_rows
root=Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01')
out=root/'l2_candidates01';out.mkdir(exist_ok=False)
replica=ReplicaConfig(model_name='stepfun-ai/Step-5-Preview',device='h200',attn_tensor_parallel_size=8,attn_dp=2,moe_tensor_parallel_size=1,moe_expert_parallel_size=16)
ledger=[];files=[];checks=[]
for tag,role in [('item2b_l2_linear_prefill_20261030_01','PREFILL'),('item2b_l2_linear_decode_20261030_01','DECODE')]:
 collection=json.loads((root/'results'/tag/'collection.json').read_text())
 for source in collection['files']:
  path=Path(source['path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==source['sha256']
  frame=pd.read_csv(path,float_precision='round_trip');candidate=frame.copy();method=MeasurementType(source['method'])
  operators=sorted({op for value in frame.typed_operator_contracts for op in parse_typed_operator_contracts(value)})
  for index,row in frame.iterrows():
   contracts=parse_typed_operator_contracts(row.typed_operator_contracts)
   for op in list(contracts):
    prefix=f'time_stats.{op}.';values={field:float(row[prefix+field]) for field in ('min','max','mean','median','std','count')}
    cv=values['std']/values['mean'];valid=all(math.isfinite(v) for v in values.values()) and 0<values['min']<=values['mean']<=values['max'] and values['min']<=values['median']<=values['max'] and values['std']>=0
    kernel=float(row[prefix+'kernel_count']) if prefix+'kernel_count' in row else None
    reasons=[]
    if not valid:reasons.append('duration_statistics')
    if values['count']!=20:reasons.append('sample_count')
    if cv>0.05:reasons.append('cv')
    if method is MeasurementType.KERNEL_ONLY and (kernel is None or not math.isfinite(kernel) or kernel<=0 or kernel!=int(kernel)):reasons.append('kernel_count')
    if op=='emb':reasons.append('embedding_outer_setup_not_evicted')
    accepted=not reasons
    ledger.append(dict(run_id=tag,role=role,method=method.value,row_index=int(index),operator=op,num_tokens=int(row.num_tokens),cv=cv,samples=values['count'],median_ms=values['median'],kernel_count=kernel,candidate=accepted,reasons=reasons))
    if not accepted:
     for column in frame.columns:
      if column.startswith(prefix):candidate.at[index,column]=float('nan')
     del contracts[op]
   candidate.at[index,'typed_operator_contracts']=json.dumps(contracts,sort_keys=True,separators=(',',':'))
  dest=out/role.lower()/path.name;dest.parent.mkdir(exist_ok=True)
  candidate.to_csv(dest,index=False)
  # Re-read the persisted bytes through the unchanged runtime selector.
  saved=pd.read_csv(dest,float_precision='round_trip');selected_total=0
  for op in operators:
   expected=sum(r['candidate'] and r['operator']==op and r['run_id']==tag and r['method']==method.value for r in ledger)
   if expected:
    partitions=step5_operator_training_rows(op,saved,dict(step5_generic_compute=replica.model_config,cluster_type=str(ClusterType[role]),input_file=str(dest)),method)
    actual=sum(len(part) for part,context in partitions);assert actual==expected,(role,method,op,actual,expected)
    selected_total+=actual
   else:
    assert not any(op in parse_typed_operator_contracts(v) for v in saved.typed_operator_contracts)
   checks.append(dict(role=role,method=method.value,operator=op,candidate_rows=expected))
  files.append(dict(source_path=str(path),source_sha256=source['sha256'],candidate_path=str(dest),candidate_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),physical_rows=len(frame),selected_observations=selected_total))
assert len(ledger)==264 and sum(r['candidate'] for r in ledger)==169
report=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),status='CANDIDATES_FROZEN_NOT_PUBLISHED',operator_observations=len(ledger),candidate_observations=sum(r['candidate'] for r in ledger),excluded_observations=sum(not r['candidate'] for r in ledger),cv_failures=sum('cv' in r['reasons'] for r in ledger),embedding_exclusions=sum('embedding_outer_setup_not_evicted' in r['reasons'] for r in ledger),files=files,selector_checks=checks,trainer_consumption_verified=False,price_publication=False,routing_switch=False)
(out/'selection.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');(out/'observations.json').write_text(json.dumps(ledger,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('files','selector_checks')},indent=2))
