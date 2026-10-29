"""Source inspection is an auxiliary soft gate, independent of native execution."""
from pathlib import Path
import hashlib,json,os
root=Path(__file__).resolve().parent
result={"status":"PASS","sources":{},"errors":[]}
try:
    expected=json.loads((root/"expected_image_sources.json").read_text())
    for name,digest in expected.items():
        path=Path("/usr/local/lib/python3.12/dist-packages")/name
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        result["sources"][name]={"expected":digest,"actual":actual,"match":actual==digest}
        if actual!=digest: result["status"]="UNVERIFIED"
except Exception as error:
    result["status"]="UNVERIFIED";result["errors"].append(repr(error))
result["environment_overrides"]={k:os.environ.get(k) for k in ("VLLM_USE_NCCL_SYMM_MEM","VLLM_BATCH_INVARIANT","VLLM_MOE_ROUTING_SIMULATION_STRATEGY")}
try:
    (root/("image_source_node_"+os.environ["NODE_RANK"]+".json")).write_text(json.dumps(result,indent=2)+"\n")
except Exception as error:
    result["status"]="UNVERIFIED";result["errors"].append(repr(error))
print("D31_IMAGE_SOURCE",result["status"],json.dumps(result["errors"]),flush=True)
