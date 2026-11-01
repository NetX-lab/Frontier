"""Read-only: compare rewritten seed pickles with their sources and check MoE pair markers. No fit or predict."""
import hashlib, json, pickle, sys
from pathlib import Path
import numpy as np

ROOT = Path('/data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04')
case = sys.argv[1]
cache = ROOT / case / 'normal_init02/cache'
manifest = json.loads((ROOT / case / 'seed_manifest02.json').read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
ATOMIC = (str, bytes, int, float, bool, complex, type(None), np.generic)

def diff(a, b, path, seen, out):
    if len(out) >= 20 or (id(a), id(b)) in seen:
        return
    if type(a) is not type(b):
        out.append((path, f'type {type(a).__name__} vs {type(b).__name__}'))
        return
    if isinstance(a, ATOMIC) or isinstance(a, type):
        if not (a == b or (a != a and b != b)):
            out.append((path, f'value {a!r} vs {b!r}'[:160]))
        return
    seen.add((id(a), id(b)))
    if isinstance(a, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape:
            out.append((path, f'array {a.dtype}{a.shape} vs {b.dtype}{b.shape}'))
        elif a.dtype.names or a.dtype == object:
            for i, (x, y) in enumerate(zip(a.tolist(), b.tolist())):
                diff(x, y, f'{path}[{i}]', seen, out)
        elif a.tobytes() != b.tobytes():
            out.append((path, 'array bytes differ'))
    elif isinstance(a, dict):
        if list(a) != list(b):
            out.append((path, f'keys {sorted(map(str, set(a) ^ set(b)))[:6]} order_only={set(a) == set(b)}'))
        for k in a:
            if k in b:
                diff(a[k], b[k], f'{path}[{k!r}]', seen, out)
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            out.append((path, f'length {len(a)} vs {len(b)}'))
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f'{path}[{i}]', seen, out)
    elif isinstance(a, (set, frozenset)):
        if a != b:
            out.append((path, 'set differs'))
    elif hasattr(a, '__getstate__') and not hasattr(a, '__dict__'):
        diff(a.__getstate__(), b.__getstate__(), f'{path}<state>', seen, out)
    elif hasattr(a, '__dict__'):
        diff(vars(a), vars(b), f'{path}.', seen, out)
        reduced_a, reduced_b = a.__reduce_ex__(2), b.__reduce_ex__(2)
        if not vars(a):
            diff(list(reduced_a[1:]), list(reduced_b[1:]), f'{path}<reduce>', seen, out)
    else:
        reduced_a, reduced_b = a.__reduce_ex__(2), b.__reduce_ex__(2)
        diff(list(reduced_a[1:]), list(reduced_b[1:]), f'{path}<reduce>', seen, out)

rows = []
for item in manifest['copies']:
    path = cache / item['name']
    if sha(path) == item['sha256']:
        continue
    with open(item['source'], 'rb') as f:
        old = pickle.load(f)
    with open(path, 'rb') as f:
        new = pickle.load(f)
    out = []
    diff(old, new, 'model', set(), out)
    assert sha(item['source']) == item['sha256']
    rows.append(dict(name=item['name'], source_bytes=item['bytes'], current_bytes=path.stat().st_size, differences=out))

markers = []
for path in sorted(cache.glob('moe_*.pkl')):
    if '_kernel_count_' in path.name:
        continue
    with open(path, 'rb') as f:
        model = pickle.load(f)
    stem, key = path.stem.rsplit('_', 1)
    count = getattr(model, '_frontier_kernel_count_model', None)
    identity = getattr(model, '_frontier_measurement_identity', None)
    problems = []
    if model._frontier_model_hash != key:
        problems.append('duration hash')
    if not model._frontier_target_col.endswith('.median') and 'kernel_count' in model._frontier_target_col:
        problems.append('duration target')
    if not identity:
        problems.append('duration identity')
    if count is None:
        problems.append('count model missing')
    else:
        count_file = cache / f'{stem}_kernel_count_{count._frontier_model_hash}.pkl'
        if not count_file.exists():
            problems.append('count file missing')
        if not count._frontier_target_col.endswith('.kernel_count'):
            problems.append('count target')
        if list(count._frontier_feature_names) != list(model._frontier_feature_names):
            problems.append('feature names')
        if set(count._frontier_exact_lookup) != set(model._frontier_exact_lookup):
            problems.append('exact keys')
        if not getattr(count, '_frontier_measurement_identity', None):
            problems.append('count identity')
    markers.append(dict(name=path.name, problems=problems))

result = dict(case=case, rewritten=len(rows), rewritten_with_differences=sum(bool(r['differences']) for r in rows),
              byte_growth=sorted({r['current_bytes'] - r['source_bytes'] for r in rows})[:3] + sorted({r['current_bytes'] - r['source_bytes'] for r in rows})[-3:],
              moe_duration_models=len(markers), marker_problems=[m for m in markers if m['problems']], rewrites=rows)
(Path(__file__).parent / f'{case}_seed_rewrites05.json').write_text(json.dumps(result, indent=1, default=str) + '\n')
print(json.dumps({k: result[k] for k in ('case', 'rewritten', 'rewritten_with_differences', 'byte_growth', 'moe_duration_models', 'marker_problems')}, default=str)[:1500])
for r in rows:
    if r['differences']:
        print(r['name'], r['differences'][:6])
        break
