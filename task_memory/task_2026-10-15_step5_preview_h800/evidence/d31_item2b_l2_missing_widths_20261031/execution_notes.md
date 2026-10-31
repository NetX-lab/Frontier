## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Record bounded read/mapping commands and preserved initial errors. |

## Executed commands

The successful fixed-purpose mapping command is reproduced in the dated design. It uses `ulimit -Sv 31457280`, `timeout 60s`, `/data/ycfeng/envs/frontier-py310/bin/python -B`, and `map_frozen_gaps.py`; outputs are `mapping_attempt02_stdout.json` and `mapping_attempt02_stderr.txt`. Exit 0, empty stderr. No simulation or estimator is imported or executed by this script.

The initial invocation used the same shell/Python limits and the initial script, retained as `mapping_attempt01.py`; its output is `mapping_stdout.json` / `mapping_stderr.txt`, exit 1. It assumed D graph FULL selected KERNEL_ONLY and omitted PIECEWISE width40/48 demand. The original complete AssertionError is in mapping_stderr.txt. The original review's F004 and observed_source_widths.json establish D KERNEL_ONLY family membership; source graph labels remain independently recorded. The corrected mapping exits 0 without any runtime query replay.

A preliminary inline Python schema read used stdlib csv at its default field limit and failed while reading the first original DECODE CSV row. Its complete emitted traceback was:

```text
Traceback (most recent call last):
  File "<stdin>", line 16, in <module>
  File "/usr/lib/python3.10/csv.py", line 111, in __next__
    row = next(self.reader)
_csv.Error: field larger than field limit (131072)
```

The mapped original native-facts field is 166405 characters; csv.field_size_limit(16 * 1024 * 1024) permits this exact evidence read while the command retains its memory/time limits. This adjusts reader configuration only.

Other reads use Python json/csv/gzip APIs scoped to the exact input paths in input_index.json. Source snippets are retained in inspected_source_excerpts.json. Exact local linear trace-directory existence checks and retained MoE evidence projection are in diagnostic_coverage.json and related_gating_trace_evidence.json. No SSH, credentials, platform, GPU, source/cache mutation or shared-record write occurs.
