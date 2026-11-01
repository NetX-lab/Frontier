"""Measure per-call costs of exact-lookup set comparisons in cached Step-5 MoE models (read-only)."""
import pickle, sys, time
from pathlib import Path

cache = Path(sys.argv[1])
rows = []
for path in sorted(cache.glob('moe_*.pkl')):
    if path.name.endswith('_predictions.pkl'):
        continue
    with path.open('rb') as stream:
        obj = pickle.load(stream)
    model = obj[0] if isinstance(obj, tuple) else obj
    exact = getattr(model, '_frontier_exact_lookup', None)
    count = getattr(model, '_frontier_kernel_count_model', None)
    if not exact or count is None:
        continue
    start = time.perf_counter()
    for _ in range(20):
        same = set(count._frontier_exact_lookup) != set(exact)
    per_call = (time.perf_counter() - start) / 20
    rows.append((path.name, len(exact), per_call * 1e6))
rows.sort(key=lambda r: -r[2])
for name, size, micros in rows[:15]:
    print(f'{name:48s} keys={size:7d} set_compare_us={micros:9.1f}')
print('models', len(rows), 'max_keys', max(r[1] for r in rows), 'sum_us', round(sum(r[2] for r in rows), 1))
