"""Bind the one relocated collective CSV while preserving every inventory argument."""
import hashlib
import json
from pathlib import Path
import sys

from tests.integration.step5_pd import moe_curve_coverage as coverage

original_command = coverage.command


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(case, engine, trace, output, options, measured):
    expected = original_command(case, engine, trace, output, options, measured)
    stored_path = output / 'command.json'
    stored = json.loads(stored_path.read_text())
    flag = '--measured_cc_backend_config_summary_csv_path'
    position = expected.index(flag) + 1
    assert stored[position - 1] == flag and len(stored) == len(expected)
    differences = [i for i, (a,b) in enumerate(zip(stored[1:], expected[1:]), 1) if a != b]
    assert differences == [position], 'Inventory has differences beyond the one relocated collective CSV'
    before, after = Path(stored[position]), Path(expected[position])
    before_sha, after_sha = digest(before), digest(after)
    assert before_sha == after_sha, 'Relocated collective CSV contents differ'
    expected[position] = stored[position]
    assert stored[1:] == expected[1:], 'Inventory arguments still differ after exact file relocation'
    target = Path(sys.argv[sys.argv.index('--output-dir') + 1]).parent / 'command_relocation01.json'
    with target.open('x') as stream:
        json.dump(dict(status='PASS',case=case,original_command=str(stored_path),
            original_command_sha256=digest(stored_path),relocated_argument=flag,
            original_file=str(before),candidate_file=str(after),file_sha256=before_sha,
            all_other_arguments_identical=True,original_inventory_edited=False,
            query_builder='current cabcff41',old_gate_schema_queried=False),stream,indent=2)
        stream.write('\n')
    return expected


if __name__ == '__main__':
    coverage.command = command
    coverage.main()
