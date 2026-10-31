from pathlib import Path
from datetime import datetime,timezone
import json,os,re
from concurrent.futures import ThreadPoolExecutor
from steptron.utils.stepmind import get_rjob_client
root=Path("/data/ycfeng/tmp/d31_direct_profiling_20261031_01")
state=json.loads((root/"submission_state01.json").read_text())
client=get_rjob_client()
secrets=[os.environ.get("BRAINPP_ACCESS_KEY",""),os.environ.get("BRAINPP_SECRET_KEY","")]
def redact(text):
 for secret in secrets:
  if secret:text=text.replace(secret,"<REDACTED>")
 return re.sub(r"(https?://)[^\s/@]+:[^\s/@]+@",r"\1<REDACTED>@",text)
def read(record):
 name=record["job_name"];row={"job_name":name,"run_id":record["run_id"]}
 try:
  job=client.api.get_namespaced_custom_object(group=client.group,version=client.version,namespace=client.namespace,plural=client.plural,name=name,_request_timeout=25)
  row.update(phase=job.get("status",{}).get("phase"),creator=job["metadata"]["labels"].get("kubebrain.brainpp.cn/creator"),launcher_alive=Path("/proc/"+str(record["launcher_pid"])).exists(),replicas=[])
  assert row["creator"]=="i-fengyicheng"
  for obj in client.list([name],limit=1):
   for task in obj.spec.tasks.values():
    for replica in task.replicaStatus or []:
     response=client.logs_replica(replica.process_id,tail_lines=40);data=response.json()
     assert data.get("code")==200
     text=redact("\n".join(x.get("message",x.get("line","")) for x in data.get("data",[])))
     log=root/(name+"_current_tail03.log");log.write_text(text);log.chmod(0o600)
     row["replicas"].append({"name":replica.process_id,"state":str(replica.state),"log":str(log),"tail":text.splitlines()[-5:]})
 except Exception as error:row["error"]=redact(str(error))[:400]
 return row
with ThreadPoolExecutor(max_workers=2) as pool:
 rows=list(pool.map(read,[r for r in state["packages"] if "decode_kernel_only" in r["run_id"]]))
result={"queried_at_utc":datetime.now(timezone.utc).isoformat(),"source":"local personal StepMind Python API","jobs":rows}
out=root/"two_decode_current_snapshot03.json";out.write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
