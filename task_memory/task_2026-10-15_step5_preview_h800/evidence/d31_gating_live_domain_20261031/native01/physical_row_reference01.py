"""Freeze an evaluation-only reference using the unchanged exact-lookup aggregation."""
from pathlib import Path
import json
import pandas as pd
from frontier.execution_time_predictor.prediction_model_identity import _build_exact_feature_lookup
root=Path('/data/ycfeng/tmp/d31_gating_live_domain_20261031_01')
quality=Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/h20032_quality01/observations.csv')
frame=pd.read_csv(quality,dtype={'moe_layer_ids':str})
plan=json.loads((root/'experiment_plan.json').read_text())
parts=[]
for part in plan['partitions']:
    selected=frame.loc[(frame.split=='train') & (frame.operator=='moe_gating_linear') &
        (frame.moe_layer_ids==part['group']) & (frame.gathered_physical_rows==part['gathered_rows']) &
        (frame.num_tokens==part['physical_rows']) & (frame.live_routing_token_count>0) &
        (frame.gating_runtime_context=='standalone_legacy') & frame.admitted]
    assert not selected.empty and selected.actual_kernel_count.nunique()==1
    lookup=_build_exact_feature_lookup(selected,['num_tokens'],'actual_ms')
    parts.append(dict(partition=part['name'],training_rows=len(selected),
        predicted_ms=lookup[(float(part['physical_rows']),)],kernel_count=int(selected.actual_kernel_count.iloc[0]),
        members=selected[['moe_input_id','moe_source_lane_id','live_routing_token_count','actual_ms','cv']].to_dict('records')))
result=dict(status='EVALUATION_REFERENCE_ONLY',rule='unchanged exact-lookup arithmetic mean of qualified active original train row medians, at fixed group/gathered/physical/context',
    original_quality_file=str(quality),partitions=parts,heldout_used=False,diagnostic_rows_used=False,price_publication=False)
(root/'physical_row_reference01.json').write_text(json.dumps(result,indent=2)+'\n')
for p in parts:print(p['partition'],p['training_rows'],p['predicted_ms'])
