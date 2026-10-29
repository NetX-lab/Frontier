# D31 Item2b offline dependency repair and stage04

## Modification History

| Date (UTC) | Change |
| --- | --- |
| 2026-10-29 | Record the sole stage04 submission and resume exact-job collection; no source or measurement change. |
| 2026-10-29 | Verify persistent dependency repair in the pinned image and freeze a distinct stage04. |

## Result

PASS for CPU environment and stage preparation. Stage03 failed when the first
gathered-expert cell imported step5_cost, which eagerly initializes the predictor
package. The previous offline_site lacked fasteners and the sklearn/SciPy
dependency chain. The exact pinned image plus old offline_site reproduces
`ModuleNotFoundError: No module named 'fasteners'` on the CPU host.

A new offline_site contains the previous files and eight supplemental packages,
pinned to versions already used by the Frontier runtime: fasteners0.20,
scikit-learn1.7.2, SciPy1.15.3, joblib1.6.0, threadpoolctl3.7.0, ddsketch3.0.1,
plotly7.1.0 and narwhals2.26.0. Compiled wheels target Python3.12.
No source, operator scopes, timers, routing inputs, sample loops or old stage
was changed. This environment repair needs no new simulator fidelity run;
the existing C77/77 result remains the applicable source evidence.

Same-image CPU checks pass with Python3.12.3, NumPy2.2.6 and Torch2.13.0+cu130
from the image. The checks import both the actual gathered-feature path and
position_moe_operator_facts, validate all supplemental runtime requirements,
call the feature function, solve an interior/exterior count-domain example,
and fit/query sklearn. These are synthetic CPU checks, not GPU measurements.

Stage04 uses the existing clean source16d83e797ec6f8d6c2041f97455a94a1e8f3212e
at `/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7`. All7733 files
and the shell/worker syntax pass verification. Four actual CLI dry runs pass
with864/864 training and288/288 held-out cells:2304 total. Train and held-out
JSONs are byte-identical to stage03. The added worker preflight imports both
predictor paths before any producer begins; dependencies are supplied locally
and no worker installation is required.

## Commands and evidence

Repair scratch: `/data/ycfeng/tmp/d31_item2b_env_20261029`.
New stage root: `/data/ycfeng/tmp/step5_item2b_curves_20261029_04`.
Image: `hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee`.
Evidence: `evidence/d31_item2b_env_20261029/`. The retained build/verify scripts
contain the exact stage paths, input construction, source bindings and argv.

All local commands used ulimit -v31457280; TMPDIR and caches were under
/data/ycfeng/tmp. Docker had network disabled,2 CPUs and8GiB memory.
The successful probe ran in the pinned image with source/dependencies/scripts
mounted read-only, PYTHONPATH=/profile:/deps, VLLM_TARGET_DEVICE=cpu, bytecode
disabled and OMP/OpenBLAS/MKL threads1. Docker entrypoint timeout used
`-k 3s 50s python3 -u -B /checks/probe_imports02.py`, with an outer65s timeout
and5s kill-after. The probe's exact retained code and output establish all
assertions. Baseline used the old stage/offline_site and failed as expected.

```bash
/data/ycfeng/toolchain/bin/uv pip install --python /data/ycfeng/envs/oneshot-opd-py312/bin/python --no-deps --only-binary :all: --target /data/ycfeng/tmp/d31_item2b_env_20261029/offline_site --index-url http://mirrors.i.basemind.com/pypi/simple/ -r /data/ycfeng/tmp/d31_item2b_env_20261029/requirements.txt
timeout 180s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/step5_item2b_curves_20261029_04/build_stage.py
timeout 180s /data/ycfeng/envs/oneshot-opd-py312/bin/python -B /data/ycfeng/tmp/step5_item2b_curves_20261029_04/verify_stage.py
```

The first two installation commands failed before any installation because
the two project interpreters have no pip. Existing uv installed the complete
pinned package set once; neither interpreter was modified. A first overly
broad CPU probe also imported GPU-native profiler modules; it emitted a
missing vllm._C_AVX512 warning and remained in D state past the client timeout.
A precise strace attachment was denied. Only that local CPU Docker container
was killed; no RJob or GPU launcher was operated on. The replacement probe
checks the two actual dependency paths implicated by the failure without
importing the unavailable CPU native extension. Native GPU execution remains
the next verification step.

## Acceptance and next action

Stage04 was submitted once through Pi as `exp-1030-042456-955638` (platform creation 2026-10-29T20:24:57Z). It uses 1 H200, non-preemptible, step_main, 8 CPUs and32000Mi; launcher3425084 and Pi56087 remain active. Collect this exact job without rebuilding or resubmitting. Source16d83e79 and both input JSONs remain frozen.
Cloud output is `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_curves_decode_dp4_20261029_04`.
Keep the source and all prior failed stages frozen. Source/CPU readiness does
not admit timing. Collect the exact worker identity, all four CSVs and terminal
state, then evaluate CV<=5%, paired integral counts, empty-local/all-dummy
partitions and held-out accuracy using only admitted training rows. No
whole-step prediction or new pricing follows from this repair.
