"""Check the actual first all-dummy DES against its component costs."""
import json
import math
from pathlib import Path

ROOT = Path('/data/ycfeng/tmp/d31_item4_20261029')
def read(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]
rows = read(ROOT / 'family_fix/actual_des02/components.jsonl')
before = read(ROOT / 'frontier/baseline_complete/components.jsonl')
ends = [r for r in rows if r['kind'] == 'stage_end' and r['ordinal'] == 1]
starts = [r for r in rows if r['kind'] == 'stage_start' and r['ordinal'] == 1]
attention = [r for r in rows if r['kind'] == 'attention' and r['ordinal'] == 1 and r['lane'] == 0]
old_attention = [r for r in before if r['kind'] == 'attention' and r['ordinal'] == 1 and r['lane'] == 0]
waves = [r for r in rows if r['kind'] == 'moe_wave' and all(s['ordinal'] == 1 for s in r['source'])]
assert len(ends) == len(starts) == 4
assert len(attention) == len(old_attention) == 92 and len(waves) == 88
assert any(r['kind'] == 'complete' for r in rows)
assert all(r['host_delay'] == 0 for r in starts)
assert all(r['descriptor']['forward_start_descriptor']['graph_mode'] == 'FULL' for r in starts)
assert all(r['measurement'] == 'MeasurementType.KERNEL_ONLY' for r in attention + waves)
for actual, old in zip(attention, old_attention):
    assert actual['layer'] == old['layer']
    assert actual['attention_component']['operator_times'] == old['attention_component']['operator_times']
dense = [r for r in rows if r['kind'] == 'dense_ffn' and r['lane'] == 0]
assert [r['layer'] for r in dense] == [0, 1, 2, 91]
assert all(r['measurement'] == 'MeasurementType.KERNEL_ONLY' for r in dense)
components = {'attention_scope': math.fsum(r['attention_ms'] for r in attention),
              'dense_ffn': math.fsum(r['post_attention_ms'] for r in dense)}
for phase in ('pre_dispatch', 'dispatch', 'routed_compute', 'combine', 'post_combine'):
    components[phase] = math.fsum(max(r['times_ms'][phase + '_times_ms']) for r in waves)
observed = ends[0]['exec_s'] * 1000
summed = math.fsum(components.values())
assert abs(observed - summed) < 1e-8, (observed, summed)
assert all(abs(r['exec_s'] * 1000 - observed) < 1e-8 for r in ends)
result = {'status': 'PASS', 'actual_stage_ms': observed, 'component_sum_ms': summed,
          'closure_error_ms': observed - summed, 'components_ms': components,
          'attention_roots_unchanged': len(attention), 'moe_waves': len(waves),
          'native_diagnostic_mean_ms': 32.091950,
          'native_signed_error_ms': observed - 32.091950,
          'native_relative_error': (observed - 32.091950) / 32.091950,
          'scope': 'First all-dummy DP4 FULL forward only; no E2E gate or routing acceptance'}
(ROOT / 'family_fix/actual_des_validation.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
