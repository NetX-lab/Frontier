"""Recheck the complete existing personal archive without uploading local content."""
import datetime
import gzip
import json
import shlex
import subprocess
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent
PRIOR = EVIDENCE.parent / 'd31_storage_20261030'
ARCHIVE = '/mnt/ws-jfs/ycfeng/step5_archives/local_space_20261030_01/d31_item4_family_fidelity.tar.gz'
expected = '6721878d6761905deefec9a761623270f4ab47cf21d60da0374e7e60bea769c9'
with gzip.open(PRIOR / 'd31_item4_family_fidelity.manifest.json.gz', 'rt') as stream:
    manifest = json.load(stream)
payload = {'archive': ARCHIVE, 'archive_sha256': expected, 'manifest': manifest}
code = """import hashlib,json,sys,tarfile
from pathlib import Path
payload=json.load(sys.stdin)
archive=Path(payload['archive'])
assert str(archive).startswith('/mnt/ws-jfs/ycfeng/step5_archives/')
expected=payload['manifest']
def digest(stream):
 value=hashlib.sha256()
 for block in iter(lambda:stream.read(4*1024*1024),b''):
  value.update(block)
 return value.hexdigest()
with archive.open('rb') as stream:
 actual=digest(stream)
assert actual==payload['archive_sha256'], 'Archive SHA256 differs'
seen=set()
with tarfile.open(archive,'r|gz') as stream:
 for member in stream:
  if member.isdir():
   continue
  assert member.isfile(), member.name
  assert member.name in expected and member.name not in seen, member.name
  entry=expected[member.name]
  assert member.size==entry['bytes'], member.name
  with stream.extractfile(member) as source:
   assert digest(source)==entry['sha256'], member.name
  seen.add(member.name)
assert seen==set(expected), 'Archive inventory differs'
print(json.dumps({'archive':str(archive),'archive_sha256':actual,
 'compressed_bytes':archive.stat().st_size,'verified_members':len(seen),
 'verified_member_bytes':sum(row['bytes'] for row in expected.values()),
 'archive_sha256_matches':True,'all_member_sha256_match':True}))
"""
command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'shai-ycfeng',
           'ulimit -Sv 31457280; timeout 60s python3 -c ' + shlex.quote(code)]
(EVIDENCE / 'archive_verification_command.json').write_text(json.dumps(command, indent=2) + '\n')
result = subprocess.run(command, input=json.dumps(payload).encode(), capture_output=True, timeout=60)
(EVIDENCE / 'archive_verification_stdout.json').write_bytes(result.stdout)
(EVIDENCE / 'archive_verification_stderr.log').write_bytes(result.stderr)
assert result.returncode == 0, (result.returncode, result.stderr.decode(errors='replace'))
verified = json.loads(result.stdout)
assert verified['verified_members'] == len(manifest) == 1065
verified['verified_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
(EVIDENCE / 'archive_verification_receipt.json').write_text(json.dumps(verified, indent=2) + '\n')
print('REMOTE_ARCHIVE_VERIFIED', verified['verified_members'], verified['verified_member_bytes'])
