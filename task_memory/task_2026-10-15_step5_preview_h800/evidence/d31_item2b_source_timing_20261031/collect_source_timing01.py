from pathlib import Path
from datetime import datetime,timezone
import json,subprocess
root=Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01')
argv=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','shai-ycfeng','timeout 60s python3 -']
start=datetime.now(timezone.utc).isoformat()
r=subprocess.run(argv,input=(root/'inspect_source_timing_remote01.py').read_text(),text=True,capture_output=True,timeout=75)
(root/'source_timing01_stderr.log').write_text(r.stderr)
(root/'source_timing01_command.json').write_text(json.dumps({'argv':argv,'started_at_utc':start,'finished_at_utc':datetime.now(timezone.utc).isoformat(),'exit_code':r.returncode,'script':str(root/'inspect_source_timing_remote01.py')},indent=2)+'\n')
if r.returncode:raise RuntimeError(r.stderr[:2000])
x=json.loads(r.stdout);(root/'source_timing01.json').write_text(r.stdout)
for row in x['source_trace_observations']:
 print(row['run_id'].removeprefix('item2b_'),row['group'],row['source_lane'],row['operator'],'original_cv='+format(row['original_cv'],'.2%'),'kernel_cv='+format(row['traced_kernel_stats']['cv'],'.2%'),'first_us='+format(row['first_sample_ms']*1000,'.3f'),'rest_cv='+format(row['remaining_kernel_stats']['cv'],'.2%'),'gap_mean_us='+format(row['device_gap_stats']['mean']*1000,'.3f'))
