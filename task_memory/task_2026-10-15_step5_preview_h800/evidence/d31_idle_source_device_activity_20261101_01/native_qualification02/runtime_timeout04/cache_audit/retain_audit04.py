"""Retain final local logs and index only this task's evidence directory."""
import hashlib
import json
from pathlib import Path
import resource

resource.setrlimit(resource.RLIMIT_AS, (30 * 1024**3, 30 * 1024**3))
scratch = Path('/data/ycfeng/tmp/d31_11_timeout_20261101_04/cache_audit')
out = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/runtime_timeout04/cache_audit')
for name in ('summary04.log', 'retain_audit04.py'):
    with (out / name).open('xb') as stream:
        stream.write((scratch / name).read_bytes())
report = json.loads((out / 'verification_report04.json').read_bytes())
assert report['partial_cache_verdict'] == 'PASS'
for case in ('h200_32', 'h200_64'):
    result = report['cases'][case]
    assert result['normal_admission'] == 'TIMED_OUT' and result['actual_exit_code'] == 124
    assert result['files'] == result['deserialized'] == len(result['candidate_seed_names']) == 143
    assert result['malformed_unmatched_incomplete_pairs'] == 0
index = []
for path in sorted(out.rglob('*')):
    if not path.is_file():
        continue
    assert path.suffix != '.pkl'
    content = path.read_bytes()
    index.append(dict(path=str(path.relative_to(out)), bytes=len(content), sha256=hashlib.sha256(content).hexdigest()))
with (out / 'artifact_sha_index04.json').open('x') as stream:
    json.dump(index, stream, indent=2, sort_keys=True)
    stream.write('\n')
print(json.dumps(dict(task_id='D31.11-cold-timeout-cache04', artifact_files=len(index), artifact_index_sha256=hashlib.sha256((out / 'artifact_sha_index04.json').read_bytes()).hexdigest(), partial_cache='PASS', normal_admission='TIMED_OUT', original_pkls_copied=0), indent=2))
