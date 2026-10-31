"""Reverify one existing personal archive before removing matching local duplicates."""
import datetime
import gzip
import json
import shlex
import subprocess
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent
PRIOR = EVIDENCE.parent / 'd31_storage_20261030'
ARCHIVE = '/mnt/ws-jfs/ycfeng/step5_archives/local_space_20261030_01/d31_item4_family_fidelity.tar.gz'
ROOTS = ['d31_fidelity_da', 'd31_fidelity_dbc2']
rows = []
for name in ROOTS:
    part = json.loads((EVIDENCE / ('archive_matches_' + name + '.json')).read_text())
    assert len(part) == 96 and not json.loads((EVIDENCE / ('unmatched_files_' + name + '.json')).read_text())
    rows.extend(part)
assert all(row['restoration']['archive'] == ARCHIVE for row in rows)
with gzip.open(PRIOR / 'd31_item4_family_fidelity.manifest.json.gz', 'rt') as stream:
    manifest = json.load(stream)
expected = rows[0]['restoration']['archive_sha256']
for row in rows:
    assert manifest[row['restoration']['member']]['sha256'] == row['sha256']
    assert manifest[row['restoration']['member']]['bytes'] == row['bytes']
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
verified['local_file_sha256_matches'] = len(rows)
verified['matched_local_bytes'] = sum(row['bytes'] for row in rows)
(EVIDENCE / 'archive_verification_receipt.json').write_text(json.dumps(verified, indent=2) + '\n')
index = {'written_before_delete': True, 'ssh_host': 'shai-ycfeng',
         'ssh_archive': ARCHIVE,
         'cloud_archive': ARCHIVE.replace('/mnt/ws-jfs/ycfeng', '/mnt/codesign-exp/ycfeng', 1),
         'archive_sha256': expected, 'verification': verified,
         'restoration_note': 'Extract only the recorded member into a new directory under /data/ycfeng/tmp; '
         'its archive path differs from the old local destination. No extraction into current trees.',
         'local_files': rows}
(EVIDENCE / 'restoration_index.json').write_text(json.dumps(index, indent=2) + '\n')
print('REMOTE_ARCHIVE_VERIFIED', verified['verified_members'], verified['verified_member_bytes'])
print('LOCAL_DUPLICATES_WITH_RESTORATION', len(rows), verified['matched_local_bytes'])
