from pathlib import Path
from dataclasses import replace
import json, gzip
from frontier.config import ReplicaConfig
from frontier.profiling.moe.inputs import read_routing_profile_inputs, SCHEMA_VERSION
from frontier.types import MeasurementType
from tests.integration.step5_pd.moe_curve_selection import read_demands, select_training, heldout_inputs, source_keys
from tests.integration.step5_pd.frontier_workload import MODEL, DEVICES
ROOT=Path("/data/ycfeng/tmp/d31_h20064_width64_20261031_01")
SUPPORT=Path("/data/ycfeng/tmp/d31_decode_support_20261031_01/h200_64/support01")
replica=ReplicaConfig(model_name=MODEL,device=DEVICES["H200"][0],network_device=DEVICES["H200"][1],attn_tensor_parallel_size=8,attn_dp=4,moe_tensor_parallel_size=1,moe_expert_parallel_size=32,moe_routing_distribution_type="position_cyclic",moe_all2all_backend="allgather_reducescatter")
items=read_routing_profile_inputs(SUPPORT/"decode_inputs.json")
widths, rows=read_demands(SUPPORT/"queries.jsonl.gz",items,"DECODE",MeasurementType.KERNEL_ONLY,replica)
demand=widths[64]
original_missing={"source_keys":sorted(demand.source_keys),"count_vectors":sorted(demand.required_counts)}
# A complete replacement of the single width avoids mixing source receipts.
by_id={item.moe_input_id:item for item in items}
demand.source_keys=set().union(*(source_keys(by_id[name]) for name in demand.input_counts))
demand.required_counts=set().union(*(set(v.values()) for v in demand.input_counts.values()))
demand.supported_counts.clear()
train,selection,domain=select_training(items,demand)
heldout,heldout_pairs,heldout_summary=heldout_inputs(items,train,demand,domain)
for split,selected in (("train",train),("heldout",heldout)):
 payload={"schema_version":SCHEMA_VERSION,"routing_runtime_path":"position_cyclic","purpose":"PLANNED_OPERATOR_SUPPLEMENT_ONLY","inputs":[item.to_json() for item in selected]}
 (ROOT/f"{split}_inputs.json").write_text(json.dumps(payload,indent=2)+"\n")
result={"purpose":"PLANNED_WIDTH64_REPLACEMENT_ONLY","previous_missing":original_missing,"selection":selection,"heldout":heldout_summary,"heldout_pairs":heldout_pairs,"train_inputs":len(train),"heldout_inputs":len(heldout),"width":64,"source_keys":sorted(demand.source_keys),"all_consumed_count_vectors":len(demand.required_counts),"original_query_count":rows,"cells":{"train":72*len(train),"heldout":72*len(heldout)},"reuses_other_widths":True,"mixed_source_receipts":False,"model_fit":False,"price_publication":False,"canonical_position_schedule":False}
(ROOT/"selection_summary.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
