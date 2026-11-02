"""Diagnostic only: gate outcomes and price impact of the replays whose GPU sleep expired early.

Usage: python unheld_replay_diagnostic.py <dp4 collectives> <dp2 collectives> <runtime reference>
           <dp4 image receipt> <dp2 image receipt> <model config> <template> <output JSON>

The admission analyzer rejects a job when any rank of any replay reports
queue_held=False. This script reruns analyze_jobs with that one condition
lifted (the replays stay in, as the job exported them), writes no candidate
table, and reports for each unheld replay its outer total and exported
call values against the other 29 replays of the same case, pass and variant.
"""

from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

from tests.integration.step5_pd import decode_sequence_admission as admission

dp4, dp2, reference, receipt4, receipt2, model_config, template, output = map(Path, sys.argv[1:9])
jobs = {"dp4": dp4, "dp2": dp2}
unheld = []
original_iter = admission.iter_jsonl


def iter_marking_unheld(path: Path):
    for record in original_iter(path):
        if path.name == "sequence_measurements.jsonl":
            ranks = [r["rank"] for r in record["ranks"] if r["queue_held"] is not True]
            if ranks:
                unheld.append(dict(job=str(path.parent), case=record["case"], variant=record["variant"],
                                   **{"pass": record["pass"]}, replay=record["replay"], ranks=ranks))
                for r in record["ranks"]:
                    r["queue_held"] = True
        yield record


admission.iter_jsonl = iter_marking_unheld
result, _, _ = admission.analyze_jobs(
    jobs, admission.load_json(reference),
    {"dp4": admission.load_json(receipt4), "dp2": admission.load_json(receipt2)},
    model_config=model_config, template=template)
admission.iter_jsonl = original_iter

# Per unheld replay: its values against the other replays of the same key.
impact = []
for item in unheld:
    key = (item["case"], item["pass"], item["variant"])
    outer, calls, own = [], defaultdict(list), None
    for record in original_iter(Path(item["job"]) / "sequence_measurements.jsonl"):
        if (record["case"], record["pass"], record["variant"]) != key:
            continue
        total = max(r["outer_us"] for r in record["ranks"])
        values = record.get("statistics", {}).get("calls", {})
        if record["replay"] == item["replay"]:
            own = dict(outer_us=total, calls=values,
                       ranks=[{k: r[k] for k in ("rank", "enqueue_us", "queue_sleep_us", "outer_us")}
                              for r in record["ranks"] if r["rank"] in item["ranks"]],
                       median_rank_enqueue_us=statistics.median(r["enqueue_us"] for r in record["ranks"]))
        else:
            outer.append(total)
            for call, value in values.items():
                calls[call].append(value)
    def position(value, others):
        return dict(value=value, others_median=statistics.median(others), others_min=min(others),
                    others_max=max(others), rank_among_30=1 + sum(v < value for v in others))
    impact.append(dict(item, outer=position(own["outer_us"], outer), unheld_ranks=own["ranks"],
                       median_rank_enqueue_us=own["median_rank_enqueue_us"],
                       calls={call: position(value, calls[call]) for call, value in own["calls"].items()}))

summary = dict(diagnostic_only=True, note="queue_held condition lifted; not an admission result",
               unheld_replays=impact, admitted_if_lifted=result["admitted"],
               gates={name: dict(passed=gate["passed"], **{k: v for k, v in gate.items() if k != "passed"})
                      for name, gate in result["gates"].items()},
               sensitivity=result["sensitivity"])
output.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(dict(admitted_if_lifted=result["admitted"], unheld=len(unheld),
                      gates={name: gate["passed"] for name, gate in result["gates"].items()},
                      sensitivity=result["sensitivity"]), indent=2))
