"""Freeze the reviewed H20064 DECODE selection without exporting raw CSV rows."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import pickle

OUT = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/qualified_inputs01/h20064_decode_preparation01')
EVIDENCE = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/scripts')
RUNS = (
    ('original', Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/results/item2b_h20064_decode_kernel_only_20261030_01')),
    ('width64', Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/results/item2b_h20064_decode_width64_20261031_01')),
)
TARGET = OUT.parent / 'h200_64/decode/moe_kernel_only.csv.gz'
EXPECTED = json.loads(Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/assembly_expected01.json').read_text())['new']
CONSUMER = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11b-rebuild/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_qualified_moe_inputs_20261031/verify_consumer01.py')


def record(path):
    content = path.read_bytes()
    return content, dict(path=str(path), sha256=hashlib.sha256(content).hexdigest())


def load_json(path):
    content, ref = record(path)
    return json.loads(content), ref


def partition_key(part):
    return (part['method'], part['operator'], part['moe_layer_ids'], int(part['gathered_physical_rows']))


def main():
    assert not TARGET.exists() and not (OUT / 'manifest.json').exists()
    spec = importlib.util.spec_from_file_location('existing_frame_export', EVIDENCE / 'export_qualified_frames01.py')
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    sources, partitions, failures, replaced = [], [], [], []
    global_cells, selected_train_ids, all_heldout_ids = set(), set(), set()
    total = Counter()
    for label, run in RUNS:
        collection, collection_ref = load_json(run / 'collection.json')
        assert collection['status'] == 'ANALYSIS_COMPLETE' and collection['analysis_exit_code'] == 0
        command = collection['analysis_command']
        assert command[command.index('--role') + 1] == 'DECODE'
        assert command[command.index('--expected-samples') + 1] == '20'
        assert float(command[command.index('--max-cv') + 1]) == 0.05
        analysis = run / 'analysis01'
        summary, summary_ref = load_json(analysis / 'summary.json')
        assert summary['quality_policy'] == EXPECTED['quality_policy']
        train, train_ref = load_json(Path(command[command.index('--train-inputs') + 1]))
        heldout, heldout_ref = load_json(Path(command[command.index('--heldout-inputs') + 1]))
        inputs = {x['moe_input_id']: x for x in train['inputs']}
        heldout_inputs = {x['moe_input_id']: x for x in heldout['inputs']}
        assert len(inputs) == len(train['inputs']) and not inputs.keys() & heldout_inputs.keys()
        all_heldout_ids.update(heldout_inputs)
        widths = {name: sum(x['physical_rows'] for x in item['source_frames']) for name, item in inputs.items()}
        chosen = lambda width: width != 64 if label == 'original' else width == 64
        content, observations_ref = record(analysis / 'observations.csv')
        groups = defaultdict(list)
        for row in csv.DictReader(io.StringIO(content.decode())):
            assert row['admitted'] in ('True', 'False')
            if row['admitted'] == 'False':
                failures.append(dict(source=label, generation=run.name, case='h200_64', role='DECODE', observation=row))
            if row['split'] == 'train':
                groups[exporter.cell(row, 'method')].append(row)
        expected_ops = defaultdict(set)
        for part in summary['partitions']:
            assert part['method'] == 'KERNEL_ONLY'
            expected_ops[(part['moe_layer_ids'], part['gathered_physical_rows'], part['measurement_identity']['physical_scope'])].add(part['operator'])
        retained, per_partition = [], defaultdict(Counter)
        counts, by_width = Counter(), defaultdict(Counter)
        for key, rows in groups.items():
            width = widths[key[1]]
            assert len(rows) == len({x['operator'] for x in rows})
            assert {x['operator'] for x in rows} == expected_ops[(key[2], width, key[3])]
            joint = all(x['admitted'] == 'True' for x in rows)
            counts['raw_physical_frames'] += 1
            if not chosen(width):
                counts['replaced_physical_frames'] += 1
                continue
            counters = dict(candidate_physical_frames=1, retained_physical_frames=int(joint),
                rejected_physical_frames=int(not joint), retained_observations=len(rows) * joint,
                quality_rejected_observations=sum(x['admitted'] == 'False' for x in rows),
                qualified_observations_removed=sum(x['admitted'] == 'True' for x in rows) * (not joint))
            counts.update(counters)
            by_width[width].update(counters)
            for row in rows:
                per_partition[(key[0], row['operator'], key[2], width)].update(
                    original_qualified_observations=int(row['admitted'] == 'True'), selected_observations=int(joint))
            if joint:
                assert key not in global_cells
                global_cells.add(key)
                selected_train_ids.add(key[1])
                retained.append(key)
        content, predictions_ref = record(analysis / 'heldout_predictions.csv')
        evaluations = defaultdict(list)
        for row in csv.DictReader(io.StringIO(content.decode())):
            key = partition_key(row)
            assert row['moe_input_id'] in heldout_inputs
            assert key[3] == sum(x['physical_rows'] for x in heldout_inputs[row['moe_input_id']]['source_frames'])
            evaluations[key].append(row)
        source_parts = []
        for index, part in enumerate(summary['partitions']):
            key = partition_key(part)
            if not chosen(key[3]):
                replaced.append(dict(key=key, source=label, summary_index=index))
                continue
            assert part['fitted'] and per_partition[key]['selected_observations'] > 0
            identity = part['measurement_identity']
            assert identity['native_source']['profile_generation'] == run.name
            assert json.loads(identity['selected_native_metadata'])['prediction_cluster_type'] == 'decode'
            assert identity['measurement_type'] == 'KERNEL_ONLY'
            rows = evaluations[key]
            assert len(rows) == part['heldout_rows'] and all(x['native_binding'] == part['native_binding'] for x in rows)
            cache = analysis / 'KERNEL_ONLY/cache' / (part['operator'] + '_' + part['model_hash'] + '.pkl')
            content, cache_ref = record(cache)
            model = pickle.loads(content)
            assert json.loads(model._frontier_measurement_identity) == identity
            assert model._frontier_model_hash == part['model_hash']
            layer_identity = model._frontier_layer_cache_identity
            del model, content
            entry = dict(case='h200_64', role='DECODE', key=key, source=label,
                generation=run.name, analysis_summary=summary_ref, summary_index=index,
                native_binding=part['native_binding'], measurement_identity=identity,
                selected_layer_cache_identity=layer_identity, baseline_model_cache=cache_ref,
                frozen_train_inputs=train_ref, frozen_heldout_inputs=heldout_ref,
                heldout_predictions=predictions_ref, quality_observations=observations_ref,
                counts=dict(per_partition[key]), heldout_rows=len(rows),
                heldout_quality_rejected=sum(x['observation_admitted'] == 'False' for x in rows),
                heldout_cells=[exporter.cell(x, 'method') for x in rows],
                heldout_pairing='Only this generation and partition; original width64 actuals are excluded',
                baseline_model_reused=False,
                reuse_requires_exact_observations_and_full_cache_identity=True)
            partitions.append(entry)
            source_parts.append(key)
        raw_train = [x for x in collection['files'] if '/train/moe/' in x['path'] and x['method'] == 'KERNEL_ONLY']
        raw_heldout = [x for x in collection['files'] if '/heldout/moe/' in x['path'] and x['method'] == 'KERNEL_ONLY']
        assert len(raw_train) == len(raw_heldout) == 1
        source = raw_train[0]
        assert Path(source['path']).stat().st_size == source['bytes'] and source['rows'] == len(groups)
        with Path(source['path']).open(newline='') as stream:
            header = next(csv.reader(stream))
        if sources:
            assert header == sources[0]['csv_header']
        sources.append(dict(name=label, generation=run.name, collection=collection_ref,
            summary=summary_ref, observations=observations_ref, train_inputs=train_ref,
            heldout_inputs=heldout_ref, heldout_predictions=predictions_ref,
            raw_train=source, raw_heldout=raw_heldout[0], csv_header=header,
            retained_physical_cells=retained, selected_partition_keys=source_parts,
            counts=dict(counts), counts_by_width=dict(by_width)))
        total.update(counts)
    assert not selected_train_ids & all_heldout_ids
    keys = {tuple(x['key']) for x in partitions}
    assert len(partitions) == len(keys) == EXPECTED['partitions']
    assert len(replaced) == EXPECTED['replaced_partitions'] and {tuple(x['key']) for x in replaced} == {tuple(x['key']) for x in partitions if x['source'] == 'width64'}
    assert len(global_cells) == total['retained_physical_frames'] == EXPECTED['retained_physical_frames']
    assert total['retained_observations'] == EXPECTED['retained_observations']
    assert sum(x['heldout_rows'] for x in partitions) == EXPECTED['heldout_rows']
    rejected = dict(status='PRESERVED_ORIGINAL_VERDICTS', observations=failures,
        counts=dict(Counter(x['observation']['split'] for x in failures)), quality_recomputed=False)
    with (OUT / 'quality_failures.json').open('x') as stream:
        json.dump(rejected, stream, separators=(',', ':'))
        stream.write('\n')
    manifest = dict(status='PREPARED_NOT_EXPORTED', case='h200_64', role='DECODE', method='KERNEL_ONLY',
        target=str(TARGET), sources=sources, partitions=partitions, replaced_partitions=replaced,
        counts=dict(total), quality_failures=record(OUT / 'quality_failures.json')[1],
        quality_policy=summary['quality_policy'],
        exporter_reference=record(EVIDENCE / 'export_qualified_frames01.py')[1],
        consumer_verifier=record(CONSUMER)[1],
        baseline_cache_policy='Identity references only; no original models reused or queried',
        heldout_rows_promoted=0, raw_csv_rows_scanned=0, raw_headers_only=True,
        original_fits=0, support_queries=0, native_runs=0, created_at_utc=datetime.now(timezone.utc).isoformat())
    with (OUT / 'manifest.json').open('x') as stream:
        json.dump(manifest, stream, separators=(',', ':'))
        stream.write('\n')
    print(json.dumps(dict(status=manifest['status'], counts=manifest['counts'],
        selected_partitions=len(partitions), selected_heldout_rows=sum(x['heldout_rows'] for x in partitions),
        selected_heldout_quality_rejected=sum(x['heldout_quality_rejected'] for x in partitions),
        all_preserved_quality_failures=rejected['counts']), indent=2))


if __name__ == '__main__':
    main()
