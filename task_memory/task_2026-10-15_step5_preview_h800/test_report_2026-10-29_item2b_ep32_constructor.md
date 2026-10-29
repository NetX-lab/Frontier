# D31 Item2b EP32 constructor correction

## Modification History

| Date (UTC) | Change |
| --- | --- |
| 2026-10-29 | Reproduce native guard failure on CPU; verify minimal correction and ordinary review. |

## Result

PASS for source/CPU recovery. MoEWrapper accepts the same reviewed Step routed
group/MoE-TP1/EP16-or-32 scope as main.py. The original `_02` job failed because
its actual constructor still rejected EP32; no timing rows were produced.
Only the existing guard and error message changed in production. Operator scopes,
quantization, routing computation and sample collection are unchanged.

The actual constructor executes ModelConfig, routed contract and FP8/BF16
selection. Tests replace GPU component construction, availability probes and
allocation only; they do not bypass MoEWrapper.__init__. The focused baseline
at90aa529b passes both EP16 cases and fails both EP32 cases with the exact worker
ValueError. Candidate5650e2af passes all71 affected producer/input/L2 checks in
41.05s, including all four constructor cases. Ordinary review has0 findings.

## Commands and environment

Both runs use clean `/data/ycfeng/Frontier/.worktrees/step5-d31-c-public-20261029`.
Baseline source90aa529b, candidate5650e2af. Exact two-file identity is retained in
`evidence/d31_item2b_ep32_constructor_20261029/source_identity.json`.
Python: `/data/ycfeng/envs/oneshot-opd-py312/bin/python`,3.12.13,
Torch2.13.0+cu130, pytest9.1.1. No GPU was used. The existing test namespace wrapper
was copied with its checkout root changed to Path.cwd(); installed package `tests`
otherwise shadows this repository's namespace. It changes no source or behavior.

All commands use `ulimit -v 31457280`, `TMPDIR=/data/ycfeng/tmp`,
`PYTHONPATH=$PWD`, `PYTHONDONTWRITEBYTECODE=1`, and OMP/OpenBLAS/MKL threads=1.

```bash
timeout 180s /data/ycfeng/envs/oneshot-opd-py312/bin/python -B /data/ycfeng/tmp/d31_item2b_c_20261029/run_pytest.py tests/unit/test_step5_moe_profiling.py -q -k position_wrapper_constructor --basetemp /data/ycfeng/tmp/d31_pytest/item2b_ep32_constructor_baseline02 -p no:cacheprovider -p no:logging

timeout 240s /data/ycfeng/envs/oneshot-opd-py312/bin/python -B /data/ycfeng/tmp/d31_item2b_c_20261029/run_pytest.py tests/unit/test_step5_moe_profiling.py tests/unit/test_moe_routing_input_contract.py tests/unit/test_profiling_l2_eviction.py -q --basetemp /data/ycfeng/tmp/d31_pytest/item2b_ep32_constructor_fixed -p no:cacheprovider -p no:logging
```

| Check | Expected | Actual | Verdict |
| --- | --- | --- | --- |
| Original constructor | EP16 initializes; EP32 repeats worker rejection | 2 passed/2 failed,13.15s | Reproduced |
| Affected regression | Constructor, producer contracts and eviction remain valid | 71 passed,41.05s | PASS |
| Ordinary review | Restore approved scope only | 0 findings | PASS |
| Simulator fidelity | Preserve verified C77/77 and519/519 cache identity | No simulator change since de385ec7; only profiler constructor/test changed | Prior evidence retained |

A first attempt used runtime Python3.10, which lacks Torch, and failed four
imports before reaching initialization. It is not baseline evidence. Profiling
tests retain the existing optional-Torch skip convention, but the successful
71-case run has no skips. Fourteen existing Torch deprecation warnings remain. The retained baseline log
strips trailing whitespace only; the original remains in scratch.
No new fidelity run was justified: MoEWrapper is only imported by the producer,
and no simulator source/input changed after the completed C comparison.

## Next and limits

Build a fresh `_03` stage from committed clean source; verify its source, inputs,
resources and all four producer dry runs, then submit once through Pi. The failed
`_02` stage remains immutable. Actual native CUDA scopes/counts/CV/held-out accuracy
and canonical coverage remain unverified. No timing admitted or G/E claim follows
from the constructor regression. D31.10 and the existing no-price/cadence decisions
remain in force.
