"""Inspect whole-frame CSV admission using completed observation reports only."""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import json
import sys

ROOT = Path('/data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_32/scripts')
result = []
for case in ('h200_32',):
    selected = Path('/data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_32/model_sources02') / case / 'model_sources.json'
    for source in json.loads(selected.read_text())['sources']:
        if sys.argv[1:] and source['run_id'] not in sys.argv[1:]:
            continue
        analysis = Path(source['summary']).parent
        collection = json.loads((analysis.parent / 'collection.json').read_text())
        command = collection['analysis_command']
        inputs_path = Path(command[command.index('--train-inputs') + 1])
        inputs = {x['moe_input_id']: x for x in json.loads(inputs_path.read_text())['inputs']}
        frames = defaultdict(list)
        with (analysis / 'observations.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                if row['split'] == 'train':
                    cell = tuple(row[x] for x in ('method', 'moe_input_id', 'moe_layer_ids',
                        'moe_frame_scope', 'moe_source_lane_id', 'moe_ep_rank'))
                    frames[cell].append(row)
        original_keys = set()
        retained_keys = set()
        removed_qualified = defaultdict(int)
        retained_cells = 0
        for cell, observations in frames.items():
            joint = all(row['admitted'] == 'True' for row in observations)
            retained_cells += joint
            item = inputs[cell[1]]
            if cell[3] != 'source_local':
                assert len(observations) == 1
                continue
            lane = item['source_frames'][int(float(cell[4]))]
            physical = lane['physical_rows']
            live = sum(lane['query_lens'])
            width = sum(f['physical_rows'] for f in item['source_frames'])
            for row in observations:
                key = (cell[0], cell[2], width, row['operator'], physical, live, lane['gating_runtime_context'])
                if row['admitted'] == 'True':
                    original_keys.add(key)
                    if joint:
                        retained_keys.add(key)
                    else:
                        removed_qualified[row['operator']] += 1
        result.append(dict(case=case, role=command[command.index('--role') + 1],
            run_id=source['run_id'], observations=str(analysis / 'observations.csv'),
            observation_sha256=hashlib.sha256((analysis / 'observations.csv').read_bytes()).hexdigest(),
            train_inputs=str(inputs_path), physical_cells=len(frames), joint_qualified_cells=retained_cells,
            joint_rejected_cells=len(frames)-retained_cells, original_qualified_source_keys=len(original_keys),
            joint_qualified_source_keys=len(retained_keys), source_keys_lost=sorted(original_keys-retained_keys),
            qualified_observations_removed_by_frame=dict(removed_qualified)))
out = dict(status='COMPLETE_READ_ONLY', purpose='PUBLIC_CSV_ADMISSION_PREPARATION',
           uses_original_quality_reports=True, native_reruns=0, model_fits=0, support_queries=0,
           publishes_csv=False, results=result)
(ROOT / 'frame_admission02.json').write_text(json.dumps(out, indent=2) + '\n')
for row in result:
    print(row['run_id'], 'joint', row['joint_qualified_cells'], '/', row['physical_cells'],
          'additional_missing_source_keys', len(row['source_keys_lost']))
