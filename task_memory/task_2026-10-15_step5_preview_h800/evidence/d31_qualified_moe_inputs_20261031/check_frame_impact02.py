"""Match planned whole-frame exclusions to original queries without crossing roles."""
from pathlib import Path
import gzip
import json

ROOT = Path(__file__).resolve().parent
admission = json.loads((ROOT / 'frame_admission02.json').read_text())
for case in ('h200_32', 'h200_64'):
    lost = {(result['role'], *key) for result in admission['results'] if result['case'] == case
            for key in result['source_keys_lost']}
    groups = {}
    with gzip.open(Path('/data/ycfeng/tmp/d31_decode_support_20261031_01') / case / 'support01/queries.jsonl.gz', 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            key = (row['role'], row['moe_input_id'], row['method'], tuple(row['graph_modes']))
            state = groups.setdefault(key, [True, False])
            state[0] &= row['supported']
            if row['scope'] == 'source_local':
                source = (row['role'], row['method'], row['moe_layer_ids'], row['gathered_physical_rows'],
                          row['operator'], row['source_physical_rows'], row['source_live_rows'], row['gating_context'])
                state[1] |= source in lost
    result = dict(case=case, additional_keys_from_frame_rejection=len(lost),
                  original_complete_groups=sum(x[0] for x in groups.values()),
                  groups_using_additional_missing_keys=sum(x[1] for x in groups.values()),
                  previously_complete_groups_lost=sum(x[0] and x[1] for x in groups.values()),
                  canonical_position_schedule=False, native_reruns=0, model_fits=0, support_queries=0,
                  supersedes='frame_impact01 omitted role from source-key matching')
    (ROOT / (case + '_frame_impact02.json')).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
