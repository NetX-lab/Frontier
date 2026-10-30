import hashlib, json, os, shlex, stat, subprocess, time
from pathlib import Path

LOCAL=Path('/data/ycfeng/tmp')
RECORD=LOCAL/'d31_storage_20261030'
REMOTE='/mnt/ws-jfs/ycfeng/step5_archives/local_space_20261030_02'
SOURCES=['d31_item2b_analysis_20261029']
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','shai-ycfeng']

def digest(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def remote(code, payload=None):
    return subprocess.run(SSH+['python3 -c '+shlex.quote(code)],input=payload,capture_output=True,check=True,timeout=1800).stdout

remote('from pathlib import Path; Path('+repr(REMOTE)+').mkdir(parents=True, exist_ok=False)')
for name in SOURCES:
    root=LOCAL/name
    manifest={}
    for d, dirs, files in os.walk(root):
        assert '.git' not in dirs and '.git' not in files
        for n in files:
            p=Path(d)/n; st=p.lstat(); assert stat.S_ISREG(st.st_mode), str(p)
            with p.open('rb') as f: sha=digest(f)
            manifest[str(p.relative_to(LOCAL))]={'bytes':st.st_size,'mtime_ns':st.st_mtime_ns,'sha256':sha,'allocated_bytes':st.st_blocks*512}
    raw=(json.dumps(manifest,indent=2)+'\n').encode()
    (RECORD/(name+'.manifest.json')).write_bytes(raw)
    remote('import sys; open('+repr(REMOTE+'/'+name+'.manifest.json')+', "xb").write(sys.stdin.buffer.read())',raw)
    print(name,'manifest',len(manifest),'files',sum(x['bytes'] for x in manifest.values()),'bytes',flush=True)
    archive=REMOTE+'/'+name+'.tar.gz'
    with (RECORD/(name+'.tar.stderr')).open('wb') as err:
        tar=subprocess.Popen(['tar','--hard-dereference','-cf','-','-C',str(LOCAL),name],stdout=subprocess.PIPE,stderr=err)
        zipproc=subprocess.Popen(['pigz','-p','4','-1'],stdin=tar.stdout,stdout=subprocess.PIPE,stderr=err)
        tar.stdout.close()
        upload=subprocess.Popen(SSH+['set -C; cat > '+shlex.quote(archive)],stdin=subprocess.PIPE,stderr=err)
        sha=hashlib.sha256(); size=0
        for b in iter(lambda:zipproc.stdout.read(4*1024*1024),b''):
            sha.update(b); size+=len(b); upload.stdin.write(b)
        upload.stdin.close()
        codes=[tar.wait(),zipproc.wait(),upload.wait()]
        assert codes==[0,0,0], codes
    print(name,'uploaded',size,'compressed bytes; verifying remote members',flush=True)
    code='''import hashlib,json,tarfile
from pathlib import Path
root=Path(REMOTE)
name=NAME
expected=json.loads((root/(name+'.manifest.json')).read_text())
archive=root/(name+'.tar.gz')
def digest(f):
 h=hashlib.sha256()
 for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
with archive.open('rb') as f: archive_sha=digest(f)
assert archive_sha==EXPECTED_SHA
seen=set()
with tarfile.open(archive,'r|gz') as tar:
 for member in tar:
  if member.isdir(): continue
  assert member.isfile(), member.name
  assert member.name in expected and member.name not in seen, member.name
  row=expected[member.name]
  assert member.size==row['bytes'], member.name
  with tar.extractfile(member) as f: actual=digest(f)
  assert actual==row['sha256'], member.name
  seen.add(member.name)
assert seen==set(expected)
result={'archive':str(archive),'archive_sha256':archive_sha,'compressed_bytes':archive.stat().st_size,'verified_files':len(seen),'verified_bytes':sum(r['bytes'] for r in expected.values()),'verification':'all member SHA256 values match the local manifest'}
(root/(name+'.verification.json')).write_text(json.dumps(result,indent=2)+'\\n')
print(json.dumps(result))
'''.replace('REMOTE',repr(REMOTE)).replace('NAME',repr(name)).replace('EXPECTED_SHA',repr(sha.hexdigest()))
    verified=json.loads(remote(code))
    assert verified['compressed_bytes']==size
    receipt={**verified,'source':str(root),'verified_at':time.time(),'removed':[]}
    receipt_path=RECORD/(name+'.receipt.json')
    receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
    for key,row in manifest.items():
        if row['bytes']<1048576 or Path(key).suffix != '.csv': continue
        p=LOCAL/key; st=p.stat()
        assert st.st_size==row['bytes'] and st.st_mtime_ns==row['mtime_ns'], str(p)
        with p.open('rb') as f: assert digest(f)==row['sha256'], str(p)
        subprocess.run(['rm','--',str(p)],check=True)
        receipt['removed'].append({'path':str(p),'bytes':row['bytes'],'allocated_bytes':row['allocated_bytes']})
    receipt.update(removed_bytes=sum(r['bytes'] for r in receipt['removed']),removed_allocated_bytes=sum(r['allocated_bytes'] for r in receipt['removed']),finished_at=time.time())
    receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
    (root/'OSS_ARCHIVE.json').write_text(json.dumps({k:v for k,v in receipt.items() if k!='removed'},indent=2)+'\n')
    print(name,'verified',verified['verified_files'],'files; removed',len(receipt['removed']),'large local files,',receipt['removed_bytes'],'bytes',flush=True)
print('Analysis archive verified; derived CSVs removed, fitted caches and result summaries retained.',flush=True)
