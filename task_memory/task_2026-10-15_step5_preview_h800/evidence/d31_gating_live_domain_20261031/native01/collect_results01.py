"""Read the completed finite diagnostic from the authorized personal cloud."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib,json,subprocess
root=Path('/data/ycfeng/tmp/d31_gating_live_domain_20261031_01')
script=root/'inspect_results_remote01.py'
command=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','shai-ycfeng','timeout 60s python3 -']
start=datetime.now(timezone.utc).isoformat()
r=subprocess.run(command,input=script.read_text(),text=True,capture_output=True,timeout=75)
(root/'collection01_stderr.log').write_text(r.stderr)
(root/'collection01_command.json').write_text(json.dumps(dict(argv=command,script_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),started_at_utc=start,
    finished_at_utc=datetime.now(timezone.utc).isoformat(),exit_code=r.returncode),indent=2)+'\n')
if r.returncode: raise RuntimeError(r.stderr[:1200])
data=json.loads(r.stdout)
(root/'results01.json').write_text(r.stdout+'\n')
print('COLLECTED',len(data['observations']),'calls; qualified',sum(x['quality_pass'] for x in data['observations']))
