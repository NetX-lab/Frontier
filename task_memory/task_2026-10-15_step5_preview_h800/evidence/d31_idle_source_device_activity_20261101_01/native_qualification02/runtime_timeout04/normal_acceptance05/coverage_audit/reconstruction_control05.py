"""Compare audit-reconstructed PREFILL demands with real retained H200_64 queries.

The retained packet predates the current cache generation, so model hashes are
excluded. Features, ordered counts, width, method, operator and layer must match.
"""
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, "/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd")
from position_coverage_support import ModelInventory, canonical, parse_inputs, predictor_for, semantic_demands, semantic_key

RETAINED = Path("/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_scheduler_geometry_20261101_01/runtime_complete01")
NORMAL = Path("/data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04/h200_64/normal_init02")


def rows(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream if line.strip()]


calls = [json.loads(line) for line in (NORMAL / 'fit_calls.jsonl').read_text().splitlines()]
loads = [{key: value for key, value in row.items() if key != 'completed_at_utc'} for row in calls]
inventory = ModelInventory(NORMAL / 'cache', loads, calls)
command = json.loads((RETAINED / 'command.json').read_text())
inputs = parse_inputs(json.load(gzip.open(RETAINED / 'prefill_inputs.json.gz', 'rt')))
forwards = rows(RETAINED / 'source_forwards.jsonl.gz')
queries = rows(RETAINED / 'operator_queries.jsonl.gz')
predictor = predictor_for(command, 'PREFILL', inventory.registry)
forward = next(row for row in forwards if row['role'] == 'PREFILL')
demands = list(semantic_demands(predictor, inputs[forward['input_index']], forward['graph_modes']))
errors = [row for row in demands if row.get('reconstruction_error')]
by_key = {}
for demand in demands:
    if not demand.get('reconstruction_error'):
        by_key.setdefault(semantic_key(demand), set()).update(demand['layer_ids'])
# Rows without a gathered width are ordinary operators, outside the MoE position join.
success = [row for row in queries if row.get('supported') is True and row['gathered_width'] is not None]
matched, unmatched = 0, []
for row in success:
    if row['layer_id'] in by_key.get(semantic_key(row), ()):
        matched += 1
    else:
        unmatched.append(dict(operator=row['operator'], layer_id=row['layer_id'], features=row['features'],
                              ordered_counts=(row['ordered_counts'] or [])[:4], gathered_width=row['gathered_width'],
                              method=row['method'], all_dummy=row['all_dummy']))
print(json.dumps(dict(forward_group=forward['forward_group_id'], graph_modes=forward['graph_modes'],
                      gathered=forward['gathered_physical_rows'], reconstructed_demands=len(demands),
                      reconstruction_errors=len(errors), retained_successes=len(success), matched=matched,
                      unmatched=len(unmatched), unmatched_examples=unmatched[:5]), indent=1)[:3000])
sys.exit(1 if unmatched or not success else 0)
