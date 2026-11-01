"""Collect the small attribution diagnostic evidence through read-only personal cloud SSH reads."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, shlex, subprocess

root = Path('/data/ycfeng/tmp/d31_source_event_attribution_20261101_01')
remote = '/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_source_event_attribution_20261101_04'
local = root / 'results04'
names = ('worker.log', 'diagnostic/observations.json', 'diagnostic/attribution.json', 'diagnostic/COMPLETE')
ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'shai-ycfeng']
local.mkdir(exist_ok=True)
receipt = dict(started_at_utc=datetime.now(timezone.utc).isoformat(), remote=remote, files={})
listing = subprocess.run(ssh + ['timeout 60s find ' + shlex.quote(remote) + r' -type f -printf "%P\t%s\n"'],
                         text=True, capture_output=True, timeout=75)
receipt['listing'] = dict(returncode=listing.returncode, stderr=listing.stderr[-2000:],
                          files=[line.split('\t') for line in listing.stdout.splitlines()])
remote_hashes = subprocess.run(ssh + ['cd ' + shlex.quote(remote) + ' && timeout 60s sha256sum '
                                      + ' '.join(shlex.quote(n) for n in names)], text=True, capture_output=True, timeout=75)
expected = {line.split()[1]: line.split()[0] for line in remote_hashes.stdout.splitlines() if len(line.split()) == 2}
for name in names:
    result = subprocess.run(ssh + ['timeout 120s cat ' + shlex.quote(f'{remote}/{name}')], capture_output=True, timeout=135)
    entry = dict(returncode=result.returncode, stderr=result.stderr.decode(errors='replace')[-500:])
    if result.returncode == 0:
        target = local / Path(name).name
        target.write_bytes(result.stdout)
        digest = hashlib.sha256(result.stdout).hexdigest()
        entry.update(path=str(target), bytes=len(result.stdout), sha256=digest, remote_sha256=expected.get(name),
                     hash_match=expected.get(name) == digest)
    receipt['files'][name] = entry
receipt['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
(root / 'collection04.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps({name: {k: v for k, v in entry.items() if k in ('returncode', 'bytes', 'hash_match')}
                  for name, entry in receipt['files'].items()}))
print('remote files:', len(receipt['listing']['files']))
