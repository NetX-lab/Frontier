"""Read metadata only in the two authorized original L2 trace directories."""
import json
from pathlib import Path
ROOT = Path("/mnt/ws-jfs/ycfeng/frontier/step5_profiling")
result = {}
for role in ("prefill", "decode"):
    directory = ROOT / f"item2b_l2_linear_{role}_20261030_01" / "linear/compute/h200/stepfun-ai/Step-5-Preview/profiler_traces"
    files = []
    for path in directory.iterdir():
        if path.is_file() and path.name.startswith("profiler_trace_") and path.suffix == ".json":
            stat = path.stat()
            files.append({"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    files.sort(key=lambda item: (item["mtime_ns"], item["path"]))
    result[role] = {"directory": str(directory), "files": files,
        "unique_mtimes": len({item["mtime_ns"] for item in files}) == len(files)}
print(json.dumps(result, indent=2))
