"""Collect small exact diagnostic evidence through personal cloud SSH reads."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,subprocess
root=Path('/data/ycfeng/tmp/d31_source_event_probe_20261031_02')
script=root/'inspect_event_results_remote01.py'
command=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','shai-ycfeng','timeout 60s python3 -']
start=datetime.now(timezone.utc).isoformat()
result=subprocess.run(command,input=script.read_text(),text=True,capture_output=True,timeout=75)
(root/'collection01_stderr.log').write_text(result.stderr)
(root/'collection01_command.json').write_text(json.dumps(dict(argv=command,script=str(script),script_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),started_at_utc=start,finished_at_utc=datetime.now(timezone.utc).isoformat(),exit_code=result.returncode,cloud_root='/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_source_event_probe_20261031_02'),indent=2)+'\n')
if result.returncode:raise RuntimeError(result.stderr[:1200])
data=json.loads(result.stdout);(root/'results01.json').write_text(result.stdout)
print('COLLECTED',len(data['observations']),'variants',len(data['trace_observations']),'traces')
for row in data['trace_observations']:
    for op,s in row['operators'].items():print(row['case'],row['variant'],row['order_index'],op,'CV='+format(s['duration']['cv'],'.2%'),'kernelCV='+format(s['paired_kernel']['cv'],'.2%'),'median_us='+format(s['duration']['median']*1000,'.3f'),'PASS='+str(s['quality_pass']))
