"""Torch-free reducer rejects ambiguous joins and inconsistent per-call work."""

import json

import pytest

from frontier.profiling.other_overhead.engine_step_ops.schema import (
    INPUT_SCOPE, SAMPLING_SCOPE, PREPARATION_COLUMNS, SAMPLING_COLUMNS,
    INPUT_PREPARATION_TABLE, LOGITS_PROCESSING_OFF, LOGITS_PROCESSING_ON, SAMPLING_TABLE,
)
from frontier.profiling.other_overhead.engine_step_ops import dsv4_tables
from frontier.profiling.other_overhead.engine_step_ops.dsv4_tables import SAMPLING_BRANCH_KERNEL, main, read_rows, reduce_replay_rows, write_table


@pytest.fixture(autouse=True)
def built_reports(monkeypatch):
    """The fixture writes the report rows by hand, so the reducer must not rebuild them."""
    built = []
    monkeypatch.setattr(dsv4_tables, "write_replay_report", built.append)
    return built


def fixture(tmp_path, *, bad_count=False, bad_sampling=False, missing=False, ambiguous=False,
            branch=LOGITS_PROCESSING_OFF, missing_sampling=False, partial_branch=False):
    descriptor = dict(zip(PREPARATION_COLUMNS, ('decode', 'FULL', 8, 8, 8, 0, 8, 8)))
    attention = tmp_path / 'attention.csv'
    descriptors = [descriptor | {'case_id': 'other' if missing else 'case'}]
    if ambiguous:
        descriptors.append(descriptor | {'case_id': 'case', 'padded_rows': 16})
    write_table(attention, descriptors)
    rows, records = [], []
    for name, kernels, copies in ((INPUT_SCOPE, 54, 7), (SAMPLING_SCOPE, 7, 2)):
        rows.append(dict(operator=name, row_role='cost', profile_method='record_function',
                         case_id='case', engine_index=0, row_id=name,
                         **{f'kernel_stats.{name}.median': 0.05, f'memcpy_stats.{name}.median': 0.01}))
        for step in range(2):
            if missing_sampling and name == SAMPLING_SCOPE and step == 1:
                continue
            for activity, count in (('kernel', kernels - int(bad_count and name == INPUT_SCOPE and step == 1)), ('memcpy', copies)):
                records.extend(dict(kind='interval', scope=name, activity=activity,
                                    case_id='case', step_index=step, name="fixture_kernel") for _ in range(count))
            if name == SAMPLING_SCOPE and branch == LOGITS_PROCESSING_ON and not (partial_branch and step == 1):
                records.append(dict(kind="interval", scope=name, activity="kernel",
                                    case_id="case", step_index=step, name=SAMPLING_BRANCH_KERNEL))
    # Validation rows never enter the exact tables.
    rows.append(dict(rows[0], row_role='validation'))
    for step in range(2):
        records.append(dict(kind='step', phase="decode", case_id='case', step_index=step,
                            requests=[{}] * (7 if bad_sampling else 8)))
    write_table(tmp_path / 'dsv4_raw_e0.runner.csv', rows)
    (tmp_path / 'dsv4_raw_e0.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records))
    return attention


def test_replay_cost_rows_join_and_activity_counts(tmp_path):
    attention = fixture(tmp_path)
    rows, inputs, comparisons = reduce_replay_rows(tmp_path, attention, 'fixture', LOGITS_PROCESSING_OFF)
    assert len(rows) == 2
    assert rows[0]['activity_count'] == 61 and rows[1]['activity_count'] == 9
    assert rows[0]['padded_rows'] == '8' and rows[1]['b'] == 8
    assert rows[1][SAMPLING_COLUMNS[0]] == LOGITS_PROCESSING_OFF
    assert rows[1]['run_tag'] == 'fixture' and rows[1]['case_id'] == 'case'
    assert all(row['row_role'] == 'cost' for row in rows)
    assert len(comparisons) == 2 and all(row['write_activity'] == 0 for row in comparisons)


def test_reducer_builds_the_replay_report_of_each_raw_file(tmp_path, built_reports):
    reduce_replay_rows(tmp_path, fixture(tmp_path), 'fixture', LOGITS_PROCESSING_OFF)
    assert built_reports == [tmp_path / 'dsv4_raw_e0.jsonl']


@pytest.mark.parametrize('option,match', [('bad_count', 'activity count varies.*case|activity count varies.*preparation'),
                                          ('bad_sampling', 'Sampling b disagrees'),
                                          ('missing', 'no attention descriptor'),
                                          ('ambiguous', 'more than one descriptor')])
def test_replay_rejects_unpriced_or_ambiguous_evidence(tmp_path, option, match):
    attention = fixture(tmp_path, **{option: True})
    with pytest.raises(ValueError, match=match):
        reduce_replay_rows(tmp_path, attention, 'fixture', LOGITS_PROCESSING_OFF)


@pytest.mark.parametrize('observed,declared', [
    (LOGITS_PROCESSING_OFF, LOGITS_PROCESSING_ON),
    (LOGITS_PROCESSING_ON, LOGITS_PROCESSING_OFF),
])
def test_declared_branch_mismatch_names_run_case_step(tmp_path, observed, declared):
    attention = fixture(tmp_path, branch=observed)
    with pytest.raises(ValueError, match='Run fixture, case case, step 0: declared needs_logits_processing'):
        reduce_replay_rows(tmp_path, attention, 'fixture', declared)


@pytest.mark.parametrize('option,match', [
    ('partial_branch', 'step 1: declared needs_logits_processing'),
    ('missing_sampling', 'step 1: missing sampling activity'),
])
def test_every_real_step_must_match_declared_branch(tmp_path, option, match):
    attention = fixture(tmp_path, branch=LOGITS_PROCESSING_ON, **{option: True})
    with pytest.raises(ValueError, match=match):
        reduce_replay_rows(tmp_path, attention, 'fixture', LOGITS_PROCESSING_ON)


def test_replay_command_joins_the_sampling_run_of_the_other_branch(tmp_path, capsys):
    import hashlib

    on, off = tmp_path / 'on', tmp_path / 'off'
    on.mkdir()
    off.mkdir()
    attention = fixture(on, branch=LOGITS_PROCESSING_ON)
    fixture(off, branch=LOGITS_PROCESSING_OFF)
    parent = tmp_path / 'parent_evidence.json'
    parent.write_text(json.dumps({
        'vllm_version_label': 'v0.28.0',
        'installed_vllm_version': '0.28.0',
        'runtime_versions': {'vllm': '0.28.0'},
        'declared_instrumentation': {'kind': 'cuda_event_hooks', 'hooks': ['replay']},
        'source_sha256': {
            str((on / 'dsv4_raw_e0.jsonl').resolve()): hashlib.sha256((on / 'dsv4_raw_e0.jsonl').read_bytes()).hexdigest(),
            str((on / 'dsv4_raw_e0.runner.csv').resolve()): hashlib.sha256((on / 'dsv4_raw_e0.runner.csv').read_bytes()).hexdigest(),
            str((off / 'dsv4_raw_e0.jsonl').resolve()): hashlib.sha256((off / 'dsv4_raw_e0.jsonl').read_bytes()).hexdigest(),
            str((off / 'dsv4_raw_e0.runner.csv').resolve()): hashlib.sha256((off / 'dsv4_raw_e0.runner.csv').read_bytes()).hexdigest(),
            str(attention.resolve()): hashlib.sha256(attention.read_bytes()).hexdigest(),
        },
    }))
    argv = ['replay', '--vllm_version', 'v0.28.0', '--raw_dir', str(on), '--run_tag', 'on', '--needs_logits_processing', '1',
            '--sampling_raw_dir', str(off), '--sampling_run_tag', 'off', '--sampling_needs_logits_processing', '0',
            '--attention_table', str(attention), '--output_dir', str(tmp_path / 'tables'),
            '--parent_evidence', str(parent)]
    assert main(argv) == 0
    preparation = read_rows(tmp_path / 'tables' / INPUT_PREPARATION_TABLE)
    sampling = read_rows(tmp_path / 'tables' / SAMPLING_TABLE)
    assert not set(SAMPLING_COLUMNS).intersection(preparation[0])
    assert not set(PREPARATION_COLUMNS).intersection(sampling[0])
    rows = preparation + sampling
    assert [row['operator'] for row in rows] == [INPUT_SCOPE, SAMPLING_SCOPE, SAMPLING_SCOPE]
    assert [row[SAMPLING_COLUMNS[0]] for row in rows[1:]] == ['1', '0']
    assert [row['run_tag'] for row in rows] == ['on', 'on', 'off']
    assert [int(row['activity_count']) for row in rows] == [61, 10, 9]
    from pathlib import Path
    from frontier.profiling.common.offline_provenance import sidecar_path_for
    from frontier.provenance import resolve_current_generation, resolve_logical_file_in_root

    assert sorted(path.name for path in (tmp_path / 'tables').iterdir()) == sorted([
        INPUT_PREPARATION_TABLE,
        sidecar_path_for(Path(INPUT_PREPARATION_TABLE)).name,
        SAMPLING_TABLE,
        sidecar_path_for(Path(SAMPLING_TABLE)).name,
        "current.engine_step_ops",
        "generations",
    ])
    resolved = resolve_current_generation(tmp_path / "tables", "engine_step_ops")
    assert resolved is not None
    manifest, manifest_file, _ = resolved
    assert INPUT_PREPARATION_TABLE in manifest.expected_files
    assert SAMPLING_TABLE in manifest.expected_files
    assert (manifest_file.parent / INPUT_PREPARATION_TABLE).is_file()
    assert (manifest_file.parent / SAMPLING_TABLE).is_file()
    assert resolve_logical_file_in_root(
        tmp_path / "tables", INPUT_PREPARATION_TABLE, producer_family="engine_step_ops"
    ).file_path.is_file()
    assert resolve_logical_file_in_root(
        tmp_path / "tables", SAMPLING_TABLE, producer_family="engine_step_ops"
    ).file_path.is_file()
    argv[argv.index('--sampling_needs_logits_processing') + 1] = '1'
    with pytest.raises(SystemExit):
        main(argv)
    assert 'must declare different' in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(argv[:argv.index('--sampling_run_tag')] + argv[argv.index('--attention_table'):])
    assert 'a sampling run needs' in capsys.readouterr().err
