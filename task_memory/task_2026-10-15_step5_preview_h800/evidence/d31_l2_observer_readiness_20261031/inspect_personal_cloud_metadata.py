"""Inspect only personal-cloud directory metadata for existing observer facilities."""
import json,os,re
from pathlib import Path
ROOT=Path("/mnt/ws-jfs/ycfeng")
fixed=[ROOT,ROOT/"frontier",ROOT/"frontier/step5_profiling",ROOT/"frontier/step5_profiling/item2b_l2_linear_prefill_20261030_01",ROOT/"frontier/step5_profiling/item2b_l2_linear_decode_20261030_01"]
pattern=re.compile(r"nsys|nsight|cupti|nvprof|observer|profiling.*(tool|software)|^(tools|software|cuda|images|environments)$",re.I)
records=[];candidates=[]
for directory in fixed:
 try:
  entries=list(os.scandir(directory))
  hits=[]
  for entry in entries:
   if pattern.search(entry.name):
    stat=entry.stat(follow_symlinks=False)
    item={"path":entry.path,"is_dir":entry.is_dir(follow_symlinks=False),"is_symlink":entry.is_symlink(),"bytes":stat.st_size}
    hits.append(item)
    if directory in [ROOT,ROOT/"frontier"] and item["is_dir"]:candidates.append(Path(entry.path))
  records.append({"directory":str(directory),"entry_count":len(entries),"observer_name_hits":hits})
 except OSError as exc:records.append({"directory":str(directory),"error_type":type(exc).__name__,"error":str(exc)})
for directory in candidates[:8]:
 try:
  entries=list(os.scandir(directory));hits=[]
  for entry in entries:
   if pattern.search(entry.name):
    stat=entry.stat(follow_symlinks=False);hits.append({"path":entry.path,"is_dir":entry.is_dir(follow_symlinks=False),"is_symlink":entry.is_symlink(),"bytes":stat.st_size})
  records.append({"directory":str(directory),"entry_count":len(entries),"observer_name_hits":hits})
 except OSError as exc:records.append({"directory":str(directory),"error_type":type(exc).__name__,"error":str(exc)})
print(json.dumps({"scope":"Only exact personal-cloud directories and at most eight direct observer/tool directories; metadata only, no file contents, no recursion into unrelated job directories, no symlink traversal.","records":records,"directory_candidates_not_inspected":max(0,len(candidates)-8)},indent=2))
