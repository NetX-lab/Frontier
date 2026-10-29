"""Submit the frozen four-invocation D31 recovery once; no schema extension."""
import argparse,hashlib,json,os
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument("--dry-run",action="store_true");args=parser.parse_args()
root=Path(__file__).resolve().parent
for relative,digest in json.loads((root/"sequence_sha256.json").read_text()).items():
    if hashlib.sha256((root/relative).read_bytes()).hexdigest()!=digest:
        raise ValueError("Frozen sequence changed: "+relative)
plan=json.loads((root/"sequence.json").read_text())
if args.dry_run:
    print(json.dumps(plan,indent=2));raise SystemExit(0)
if os.environ.get("STEPMIND_BACKEND")!="rjob": raise ValueError("Use the personal StepMind environment")
if any(not os.environ.get(k) for k in ("BRAINPP_ACCESS_KEY","BRAINPP_SECRET_KEY")):
    raise ValueError("Personal credentials must be initialized")
with (root/"submission_attempt.json").open("x") as stream:
    json.dump({"sequence":str(root)},stream)
os.chdir(plan["repository"]);os.environ["EXP_ID"]="d31-h200-dp4-burst-1029d"
from steptron.exp.base_exp import ResourceConfig
from steptron.utils.stepmind import spawn_tasks
workers=spawn_tasks(ResourceConfig(**plan["resources"]),command=plan["command"],
                    charged_group=plan["charged_group"],use_image=True,code_mount_point=plan["repository"])
print("JOB_ID",workers.rjob.meta.name,"FINAL_STATUS",workers.poll(),flush=True)
