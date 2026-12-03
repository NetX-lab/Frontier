"""Check synthetic per-rank records and the probing lifecycle's timing shift."""

import gzip
import json

import pytest

from tests.integration.step5_pd import host_step_probe_records as probe


def process(path, dp, tp, records, host="node0"):
    header = {"kind": "header", "host": host, "dp_size": 1, "tp_size": 2, "dp_rank": dp, "tp_rank": tp}
    return {"path": path, "header": header, "records": records}


def test_a_role_needs_one_complete_process_per_engine_and_rank_on_one_node():
    step = {"kind": "step", "seq": 1}
    complete = {("decode", 0, tp): [process(f"p{tp}", 0, tp, [step])] for tp in range(2)}
    assert set(probe.role_processes(complete, "decode", 1, 2)) == {(0, 0), (0, 1)}
    with pytest.raises(ValueError, match="differ from DP1 x TP2"):
        probe.role_processes({("decode", 0, 0): complete["decode", 0, 0]}, "decode", 1, 2)
    with pytest.raises(ValueError, match="more than one process generation"):
        probe.role_processes(complete | {("decode", 0, 1): complete["decode", 0, 1] * 2}, "decode", 1, 2)
    failed = process("q", 0, 1, [step, {"kind": "error"}])
    with pytest.raises(ValueError, match="disabled itself"):
        probe.role_processes(complete | {("decode", 0, 1): [failed]}, "decode", 1, 2)
    # The force-killed workers write no `end` line; a file without one is complete up to its last step.
    ended = process("q", 0, 1, [step, {"kind": "end", "steps": 1}])
    assert set(probe.role_processes(complete | {("decode", 0, 1): [ended]}, "decode", 1, 2)) == {(0, 0), (0, 1)}
    for skipped in (process("q", 0, 1, [step, {"kind": "step", "seq": 3}]), process("q", 0, 1, [])):
        with pytest.raises(ValueError, match="q skips steps"):
            probe.role_processes(complete | {("decode", 0, 1): [skipped]}, "decode", 1, 2)
    elsewhere = process("q", 0, 1, [step], host="node1")
    with pytest.raises(ValueError, match="clocks are not comparable"):
        probe.role_processes(complete | {("decode", 0, 1): [elsewhere]}, "decode", 1, 2)


def summary(ttft, tpot):
    return {"repeat_metric_means": {"ttft_ms": ttft, "tpot_ms": tpot},
            "repeat_variation": {"ttft_ms": {"min": 907.0, "max": 915.0},
                                 "tpot_ms": {"min": 53.2, "max": 53.4}}}


def test_perturbation_compares_with_the_clean_repeat_range():
    clean = summary(912.0, 53.3)
    assert probe.perturbation(summary(919.0, 53.4), clean)["status"] == "PASS"
    result = probe.perturbation(summary(912.0, 53.6), clean)
    assert result["status"] == "PERTURBED"
    assert result["metrics"]["tpot_ms"]["within"] is False


def test_all_reduces_may_lack_participants_only_after_the_last_step_with_requests():
    def ranks(missing, last_dummy):
        def steps(dp, tp):
            return [{"kind": "step", "sync": {"ordinal": ordinal}, "dummy": dp == 1 or (last_dummy and ordinal == 4)}
                    for ordinal in range(1, 5) if (dp, tp, ordinal) != missing]
        return {(dp, tp): {"records": steps(dp, tp)} for dp in range(2) for tp in range(2)}

    _, complete, partial = probe.join_by_ordinal(ranks((1, 1, 4), True))
    assert complete == {1, 2, 3} and partial == {4}
    for missing in ((0, 1, 4), (1, 1, 4), (1, 0, 2)):
        with pytest.raises(ValueError, match=rf"All-reduces \[{missing[-1]}\] lack a participant"):
            probe.join_by_ordinal(ranks(missing, False))


def test_process_files_are_grouped_by_header_identity(tmp_path):
    folder = tmp_path / "node1/host_probe"
    folder.mkdir(parents=True)
    path = folder / "worker.jsonl.gz"
    header = {"kind": "header", "role": "decode", "dp_rank": 1, "tp_rank": 2}
    step = {"kind": "step", "seq": 1}
    with gzip.open(path, "wt") as stream:
        stream.write(json.dumps(header) + "\n" + json.dumps(step) + "\n")
    assert probe.read_processes(tmp_path) == {("decode", 1, 2): [
        {"header": header, "path": str(path), "records": [step]}]}
    with gzip.open(path, "wt") as stream:
        stream.write(json.dumps(step) + "\n")
    with pytest.raises(ValueError, match="does not start with its header"):
        probe.read_processes(tmp_path)


def test_distribution_handles_empty_and_single_step_windows():
    assert probe.distribution([]) == {"n": 0}
    assert probe.distribution([4.0]) == {"n": 1, "mean": 4, "p25": 4, "median": 4, "p75": 4, "min": 4, "max": 4}
