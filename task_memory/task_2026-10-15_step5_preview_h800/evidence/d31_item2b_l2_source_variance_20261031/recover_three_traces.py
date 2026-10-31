"""Recover exactly the three selected files through personal-cloud SSH."""
import hashlib,json,shlex,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
OUT=Path(__file__).resolve().parent
LOCAL=Path("/data/ycfeng/tmp/d31_l2_source_variance_20261031_01")
LOCAL.mkdir(exist_ok=False)
selection=json.loads((OUT/"remote_selected_trace_hashes.json").read_text())
assert len(selection)==3

def recover(item):
    path=LOCAL/Path(item["path"]).name
    command=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=15","shai-ycfeng",
        "ulimit -Sv 31457280; "+shlex.join(["timeout","60s","cat","--",item["path"]])]
    error=OUT/(path.stem+"_recovery_stderr.txt")
    with path.open("xb") as target,error.open("wb") as stderr:
        completed=subprocess.run(command,stdout=target,stderr=stderr,timeout=60)
    assert completed.returncode==0,(path.name,completed.returncode)
    raw=path.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    assert digest==item["remote_sha256"] and len(raw)==item["bytes"]
    return {**item,"local_path":str(path),"local_sha256":digest,"recovery_exit":completed.returncode,
        "recovery_command":command,"restoration_cloud_path":item["path"].replace("/mnt/ws-jfs/","/mnt/codesign-exp/",1)}

with ThreadPoolExecutor(max_workers=3) as pool:
    recovered=list(pool.map(recover,selection))
(OUT/"recovered_trace_index.json").write_text(json.dumps(recovered,indent=2)+"\n")
print(json.dumps({"files":len(recovered),"bytes":sum(x["bytes"] for x in recovered),"all_local_remote_sha256_equal":True},indent=2))
