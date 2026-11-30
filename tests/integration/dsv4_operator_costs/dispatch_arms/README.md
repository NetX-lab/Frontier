Run the report from the repository root after copying a complete H200 attempt locally. EP16 and EP32 can be reported separately or together. Each argument is the parent of `clean/`, `isolated/` and `tuning/`.

```sh
PYTHONPATH="$PWD" python tests/integration/dsv4_operator_costs/dispatch_arms/report.py \
  /path/to/h200_ep16_01 /path/to/h200_ep32_01 --output dispatch_report.json
```

The report reads `plan.json`, `measurements.jsonl` and `kernels.jsonl` for each regime, plus the rank-zero `nccl.<host>.<pid>.log` from `tuning/`. Keep that log byte-for-byte intact: each tuning measurement and kernel record contains the filename and half-open byte range recorded around that case. No GPU or job client is needed. The tool checks the cases, pass coverage, settings, dtypes and geometry against the corresponding packaged run before writing a new JSON file.

Within each entry of `runs`:

- `passes` gives the settings and the gather predicate evidence from **rank zero** at startup. If the settings leave the symmetric branch possible, the path is unverified.
- `pass_rows` gives times in microseconds for one topology, ordered DP lane vector, capture mode, arm, regime and pass. A sample is one repeat across the EP group, regardless of the number of calls in that repeat. Kernel names and per-rank counts are from the separate profiler sweep of that regime.
- `scenarios` gives the median and range of the three pass last-entry medians. For the two native controls, `historical_control` compares the same scenario and regime with the shipped H200 rows (1-based CSV line numbers, including the header). `serving_lookup` separately shows the backend price, curve key, largest input and, when applicable, ordered per-lane SP rows. The experimental arms have no serving price. The isolated all-one vector is diagnostic only.
- `whole_operation_contrasts` gives signed differences between matched scenario measurements: grouped minus packed, grouped minus hidden, and hidden gather minus hidden reduce-scatter.
- `tuning` gives the measurement and profiler spans separately. Each host invocation is listed in submission order and identifies its phase. Tasks within an invocation are in NCCL's printed order; operation and bytes identify them. `matched` means the expected host submissions reconciled, including alignment AllReduces. Mixed Broadcast does not print ordinary tuples and has `channel_evidence: unobserved`; its profiled kernel names are retained. Captured replays print no new host task. A missing, extra or wrong tuple makes the **entire affected span** unobserved, even when its prefix appeared to match. The next recorded span has its own boundary. If rank zero found no NCCL file at a boundary, the record explicitly carries a null offset and the report marks that span unobserved.

The `method` field records the historical preparation and queue-check differences and the limits of the comparisons. Channel assignments do not show overlap in time. A difference between whole operations is not a measurement of a ring step.
