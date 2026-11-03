"""Relate per-step dispatch synchronization terms to KV pulls and step inputs.

Diagnostic only. Reads the native outputs of ``dispatch_rail_structure.py`` and
prints two tables:

* ``pulls``: per step, whether the step overlaps a decode-side KV pull window,
  with the diffuse critical-rail excess, the remaining attention-phase wait and
  the remaining layer-0 wait. A step starting at ``s`` overlaps the pull
  ``[a, b]`` when ``a - step_period_s <= s - window_start <= b``.
* ``layer0``: per step, the late and early engine at layer 0, their interval
  difference, and per engine the number of kernels before the layer-0 dispatch,
  the previous step's context flag and the layer-0 interval.
"""

import argparse
import json
import statistics


def pull_table(steps, window_start_s, pulls, step_period_s):
    print(" ord rel_s in_pull diffuse_crit_excess att_wait_rest L0_rest n_stall n_late decode")
    rows = []
    for step in steps:
        rel = step["epoch_s"] - window_start_s
        dispatch = step["dispatch"]
        diffuse = dispatch["critical_rail_excess_ms"] - dispatch["critical_rail_excess_stall_layers_ms"]
        attention_rest = (dispatch["critical_wait_layers1_ms"]
                          - dispatch["critical_wait_layers1_late_launch_ms"]
                          - dispatch["critical_wait_layers1_stall_layers_ms"])
        layer0_rest = dispatch["critical_wait_layer0_ms"] - dispatch["critical_wait_layer0_late_launch_ms"]
        inside = any(start - step_period_s <= rel <= end for start, end in pulls)
        row = (step["ordinal"], round(rel, 3), inside, round(diffuse, 2), round(attention_rest, 2),
               round(layer0_rest, 2), len(dispatch["stalls"]), len(dispatch["late_launches"]),
               step["decode_requests"])
        rows.append(row)
        print(" ", *row)
    for flag in (True, False):
        chosen = [r for r in rows if r[2] == flag]
        if not chosen:
            continue
        print(f" in_pull={flag}: steps {len(chosen)}"
              f" mean diffuse {statistics.fmean(r[3] for r in chosen):.2f}"
              f" median {statistics.median(r[3] for r in chosen):.2f}"
              f" | att_rest mean {statistics.fmean(r[4] for r in chosen):.2f}"
              f" | L0_rest mean {statistics.fmean(r[5] for r in chosen):.2f}"
              f" | steps with stall {sum(1 for r in chosen if r[6])}"
              f" | with late launch {sum(1 for r in chosen if r[7])}")


def layer0_table(steps):
    print(" ord late early late-early(ms) busy idle | kernels_before_dispatch per dp"
          " | prev_ctx per dp | interval_ms per dp")
    more, fewer, same = [], [], []
    for step in steps:
        layer0 = step["layer0"]
        if not layer0:
            continue
        engines = layer0["engines"]
        kernels = [e["kernels_before_dispatch"] for e in engines]
        context = [e["previous_step_context"] for e in engines]
        intervals = [round(e["interval_us"] / 1000, 2) for e in engines]
        late, early = layer0["late_engine"], layer0["early_engine"]
        difference = layer0["late_minus_early_us"] / 1000
        if kernels[late] > kernels[early]:
            more.append(difference)
        elif kernels[late] < kernels[early]:
            fewer.append(difference)
        else:
            same.append(difference)
        print(f"  {step['ordinal']:2d} {late} {early} {difference:5.2f}"
              f" {layer0['late_minus_early_busy_us'] / 1000:5.2f} {layer0['late_minus_early_idle_us'] / 1000:5.2f}"
              f" | {kernels} | {context} | {intervals}")
    mean = lambda values: statistics.fmean(values) if values else float("nan")
    print(f" late engine has more prep kernels: {len(more)} (mean late-early {mean(more):.2f} ms);"
          f" fewer: {len(fewer)}; same: {len(same)} (mean {mean(same):.2f} ms)")


def parse_pull(text):
    start, end = text.split(":")
    return float(start), float(end)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rails_json", help="native output of dispatch_rail_structure.py")
    parser.add_argument("--window-start-s", type=float, required=True,
                        help="epoch seconds of the trace window start")
    parser.add_argument("--pull", type=parse_pull, action="append", required=True,
                        help="KV pull window start:end in seconds from the window start")
    parser.add_argument("--step-period-s", type=float, required=True,
                        help="traced step period, used to count steps that start before a pull")
    args = parser.parse_args()
    with open(args.rails_json) as handle:
        steps = json.load(handle)["steps"]
    print("---- pulls", args.pull)
    pull_table(steps, args.window_start_s, args.pull, args.step_period_s)
    print("---- layer0")
    layer0_table(steps)


if __name__ == "__main__":
    main()
