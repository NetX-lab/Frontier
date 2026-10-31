"""Match inactive completed fidelity ledgers to verified prior archive contents."""
import gzip
import hashlib
import json
import stat
import sys
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent
PRIOR = EVIDENCE.parent / 'd31_storage_20261030'
ROOTS = {'d31_fidelity_da', 'd31_fidelity_dbc', 'd31_fidelity_dbc2',
         'd31_fidelity_dde', 'd31_fidelity_dfi', 'd31_fidelity_kvz', 'd31_fidelity_wave'}
selected_root = sys.argv[1]
assert selected_root in ROOTS and selected_root != 'd31_fidelity_dbc'
archives = sorted(json.loads((PRIOR / 'archive_index.json').read_text())['archives'], key=lambda row: row['compressed_bytes'])
lookup = {}
for archive in archives:
    name = Path(archive['source']).name
    with gzip.open(PRIOR / (name + '.manifest.json.gz'), 'rt') as stream:
        manifest = json.load(stream)
    for member, row in manifest.items():
        lookup.setdefault((row['bytes'], row['sha256']), []).append({
            'archive': archive['archive'], 'archive_sha256': archive['archive_sha256'],
            'member': member, 'sha256': row['sha256'], 'bytes': row['bytes']})
rows = json.loads((EVIDENCE / 'large_files.json').read_text())
matched = []
unmatched = []
for row in rows:
    if row['root'] != selected_root:
        continue
    path = Path(row['path'])
    if path.suffix != '.jsonl' or '/cases/' not in row['path'] or '/metrics/' not in row['path']:
        continue
    before = path.lstat()
    assert stat.S_ISREG(before.st_mode) and before.st_nlink == 1, str(path)
    assert before.st_size == row['bytes'] and before.st_mtime_ns == row['mtime_ns'], str(path)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    after = path.lstat()
    assert (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) == (
        after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns), str(path)
    row['sha256'] = digest.hexdigest()
    copies = lookup.get((row['bytes'], row['sha256']), [])
    if copies:
        row['restoration'] = copies[0]
        matched.append(row)
    else:
        unmatched.append(row)
(EVIDENCE / ('archive_matches_' + selected_root + '.json')).write_text(json.dumps(matched, indent=2) + '\n')
(EVIDENCE / ('unmatched_files_' + selected_root + '.json')).write_text(json.dumps(unmatched, indent=2) + '\n')
print('MATCHED', len(matched), sum(row['bytes'] for row in matched))
print('UNMATCHED', len(unmatched), sum(row['bytes'] for row in unmatched))
for archive in sorted({row['restoration']['archive'] for row in matched}):
    subset = [row for row in matched if row['restoration']['archive'] == archive]
    print(archive, len(subset), sum(row['bytes'] for row in subset))
