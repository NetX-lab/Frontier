# Test report: Item 5 collective experiment preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Verify profiler observation fields and record environment limits before the GPU experiment. |

## Change and expected result

Retain per-rank kernel and graph-launch start/end times from the existing untimed profiler
pass. New evidence faults must remain nonblocking. Into-output calls retain their actual
native branch even without a full profile manifest. Timed replay, simulator pricing and
existing kernel fields remain unchanged. Experiment design review: Hypatia, Proceed; implementation review: No findings.

## Environment and commands

Main worktree, baseline `00ac4064`; `PYTHONPATH=$PWD`, `PYTHONDONTWRITEBYTECODE=1`,
`TMPDIR=/data/ycfeng/tmp`, `ulimit -v 31457280`; commands use `timeout 60s`.
Main interpreter: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, 3.10.6.

```bash
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -m pytest tests/unit/test_collective_benchmark_helpers.py tests/unit/test_vllm_forward_collectives.py --basetemp /data/ycfeng/tmp/d31_pytest/item5_collective_focused01 -p no:cacheprovider -p no:logging -q
```

Expected: the existing capture is reused; no timing method is called in the profiler pass;
inactive ranks gather empty evidence; absent time-range fields are retained as an auxiliary
error; selected into-output API observes its branch without changing timed replay.
Actual: **221 passed in 0.81 s**. PASS.

An initial broader command included `tests/unit/test_collectives_increment11.py`: 225 passed,
two failed because the runtime environment has no Torch. The same extra tests cannot run in
`frontier-py310` (also no Torch). The existing `distillm-py310` has Torch but lacks pandas,
so that file fails collection there. No dependency was installed or environment modified.
These unrelated existing dtype/byte-accounting checks are unavailable in the selected local
environments; they do not establish a regression in the changed profiler code.

A direct FunctionEvent API check using `/data/ycfeng/envs/distillm-py310/bin/python`
(Python 3.10.20, Torch 2.1.2+cu121) constructed a CUDA event with `start_us=15.0`,
`end_us=22.0` and observed exactly those `time_range` fields. PASS for this local API only;
the pinned image's Torch 2.13 native API is verified by the forthcoming run, with auxiliary
failure isolation. Logs: `/data/ycfeng/tmp/d31_item5_20261029/pytest_collective_{timeline01,timeline02,torch01,focused01}.log`.

## Limits and next step

No simulation module or prediction input changed; no G/E rerun yet. The simulator fidelity
matrix is not repeated for this profiler-only observation change; previous 77/77 remains the
latest simulator evidence. Prepare fresh four-job stages in a clean checkout, verify sources
and dry-run the same-allocation command, then submit through Pi. Native timing, CV and the
burst hypothesis are unverified.
