# H200 attention and routed-expert measurement sweep

`plans/job.json` runs six small checks and 26 full settings on one H200 with vLLM 0.10.2. `plans/settings.json` records the old CSV checksums, old and new row counts, feature ranges, fold counts and the fold file for each setting. The 26 input files list the calls and ranks; `folds-*.csv` register their train/blind membership. No measured GPU times are included in these plans.

## Sizes and folds

All six E2E scenarios have a 4,096-token sequence limit, at most 64 requests and 16,384 new tokens per scheduled batch. The [registration](registration.md) gives the H200 census, call kinds, ranges, split counts, per-setting learning curves and seconds for **every invocation**. The old tables contain 292,318 attention and MoE rows. Six linear tables are outside the comparison. Ten of the 26 proposed settings have no old table at the same TP and EP.

The generator selects points that are farthest from the already selected points in normalized `log(1 + work)` and call kind. For attention it uses the seven work counts, a deterministic pool of per-request lengths within the gate limits, and mandatory smallest calls and extrema. For MoE it uses the checked-in token grid at that model and TP, balanced and skewed assignments, plus concentrated and padding-boundary routes at maximum N. The curves use the same distance rule on available old identities. A fixed blind 20% of old identities is held out throughout each curve; more training points never change the blind set. The fits use ticket 01's exact lookup, fixed forest (250 trees, depth 16, minimum split 2) and per-unit-time fit with a learned ratio. EP>1 uses the delivered two-feature forest. These are curves on old geometries: their errors cannot establish accuracy on the new calls.

Choose the smallest budget whose family median error is within 0.3 percentage points of the best larger budget. Allow for a nominal 80% training fraction. This gives 480 attention calls per setting and 160 general MoE routes. The 235B model adds the 54 fixed ticket 02 routes at both TP sizes: 32 balanced calibration, eight hot alternatives, 12 blind examples including the matched-padding pair, and two probes. Their assignment recipes and historical labels are in the plan. The ticket 04 verdict uses its own registered identity folds. The tiny model has only 16 experts and cannot express global IDs 32–127; it uses its own balanced and skewed routes at all three EP sizes. All EP sizes at a TP use the same global assignments. EP1 measures rank 0; EP2 and EP4 measure the lowest rank with most routed rows and the highest rank with fewest. This gives distinct ranks even for a tie. An empty local lane still executes the domain part of the operator.

Seed **0** fixes a draw keyed by identity, independent of file order. `random_80` and `random_20` use the same draw with different cutoffs; `above` trains through a maximum per-request length of 2,048 for attention or 8,192 routed tokens **before** top-k for MoE. The frozen-only `frozen_above` trains through the median distinct frozen token count (192). `1` is train, `0` blind. Attention identity hashes all three ordered lists; two layouts with equal work counts can be different identities. A MoE identity combines route ID, EP and token count. Old balanced rows share the cyclic route identity; old uniform rows use their distribution and recorded seed at the same EP and N. Gating contexts and rank rows of one identity share a fold. These are not independent samples in the random hold-out. The compare command rejects a nonzero overlap, missing lane, mismatched block count, short or failed publication.

## Reproduce on CPU

Run from the worktree root. Use a new scratch directory for generated files. The Python environment must include the simulator's test dependencies. None of these commands loads GPU kernels.

```bash
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=2
py=/data/ycfeng/envs/frontier-py310/bin/python
suite=tests/comparison/calibration/measurement_sweep
: "${TMPDIR:?set TMPDIR to a writable scratch directory}"
"$py" "$suite/generate.py" --output "$TMPDIR/registration"
diff -qr "$suite/plans" "$TMPDIR/registration"
"$py" "$suite/compare.py" --output "$TMPDIR/old-verdict.json"
```

`learning_curves.json` is the record the registration chose its budgets from, and `generate.py` reads it. It was computed while the grouped GEMM was fitted on two work counts. Since `c95f0b97` the fit adds `active_local_experts` when the trained rows separate it, so `learning_curves.py` now gives other `moe_grouped_gemm` points for `Qwen3-235B-A22B` TP 8 EP 1 and `Qwen3-30B-A3B-tiny` TP 1 EP 1, and their medians would choose a grouped GEMM budget of 256 instead of 128. Run `learning_curves.py` in a checkout of `c95f0b97~1` to reproduce the stored file; it is byte-identical there.

The old-only run scores 104 reference groups for D20 and 36 old shuffling diagnostic groups (32 equal or better, 34 pass ticket 04). All three entries say `no switch`, `status: awaiting measurements`; none is a physical verdict. Old CUDA-event attention already has repeat counts and spread. The script uses them when available and reports `null` for missing evidence rather than assuming zero noise.

## Submit once, after committing the registration

The lead runs this from the personal `i-fengyicheng` StepMind environment via `/ds4-exec`. The existing submitter accepts the H200 tag, charged group and archived image unchanged. Its default image and GPU tag are different, so both overrides matter. Keep the submitting process alive. Use a fresh run tag for the authorized run and create the evidence parent **as the submitting user**. The runner rejects an existing destination. The `timeout` covers all per-invocation caps, environment setup and publication; it is not a prediction of elapsed time.

```bash
cd /data/ycfeng/Frontier/.worktrees/operator-cost-models
suite=tests/comparison/calibration/measurement_sweep
run_tag=operator-sweep-h200-t06-v1
evidence=task_memory/task_2026-11-25_operator_features_and_roofline/evidence/measurement_sweep
mkdir -p "$evidence/runs"
mkdir "$evidence/runs/$run_tag"
source /data/ycfeng/Frontier/task_memory/task_2026-09-24_s43_pp_empty_schedule_admission/calibration/j1_profiling/launcher/rjob_env.sh >/dev/null 2>&1
"$STEPMIND_PYTHON" -u tests/comparison/step5_profiling/submit_profiling_job.py \
  --job-tag "$run_tag" --gpus 1 --cpus 8 --mem-gb 64 --timeout-seconds 17872 \
  --gpu-tag H200 --charged-group step_main \
  --image artifactory.stepfun-inc.com/docker-public/vllm/vllm-openai:v0.10.2 \
  "bash $PWD/$suite/worker.sh $run_tag"
```

The archived launcher and its environment are under task `task_2026-09-27_pr_stack_vllm_e2e_accuracy_gate/calibration/e2e_profiling/launcher/`. Verify the returned RJob's creator, mount, GPU, terminal state and publication. The vLLM 0.10.2 image has no `nvidia-smi`: the GPU evidence is the device list that the runner's `torch` probe writes to `manifest.json`. The submitter prints `FINAL_STATUS` and exits 0 after polling; its exit code alone is insufficient evidence that profiling succeeded. The worker checks that `/mnt/codesign-exp/ycfeng` is present, and the plan requires exactly one device named `NVIDIA H200`.

The runner works in the worker-local directory `/tmp/frontier_profiling/$run_tag/run`, publishes a full copy to `/mnt/codesign-exp/ycfeng/frontier/profiling/h200/operator-cost-models/archive/$run_tag`, and publishes tables, logs, plan, manifest and `COMPLETE` to `$evidence/runs/$run_tag/result`. Raw Kineto traces are published to the cloud archive only. In each publication, the CSV is `out/<invocation>/compute/h200/<model>/{attention,moe}[_kernel_only].csv`; each log is `logs/<invocation>.log`. Inspect `manifest.json` and `COMPLETE` (`status=0`) at **both** destinations. All path names and output counts are fixed before submission.

The estimated **4,197 s (69 min 57 s)** covers the 32 invocations, including 202 s for six smoke checks. Startup outside those invocations, queueing and publication are additional. For each setting `reference_runs.json` identifies the archived run, elapsed seconds and rows. The original receipts are `INVOCATION` lines in `/data/ycfeng/tmp/e2e_gate/profiling/<log>/worker.log`; the combined attention CSV is the measured row count. Use the larger of (a) old wall seconds/row, multiplied by 5 for attention kernel traces or 8 for MoE kernel traces (one for event runs), and (b) mean sum of measured operator medians in seconds times the new repeat count. Allow 30 s per process; when borrowing a reference at a larger EP multiply the row estimate by the ratio of source EP to target EP. `job.json` preserves both inputs, the borrowed EP and each timeout. These allowances reflect trace parsing and changed repetition counts, not measurements of this code. First-run imports/JIT, allocation at large N, the copy of the traces to the cloud archive and the actual tuned kernel can dominate them. The smoke rows check pure and mixed FlashInfer, repeated attribution, masked local blocks, and the zero-load lane before the full sweeps.

## Tables kept in the repository

The run `operator-sweep-h200-t06-v2` measured the 26 full settings. Its rows are kept beside the tables the sweep was designed against, under `data/profiling/vllm/v0.10.2/compute/h200/<model>/`, in files whose names end in `_v2`:

| Model | `attention_v2.csv`, `attention_kernel_only_v2.csv` | `moe_v2.csv`, `moe_kernel_only_v2.csv` |
| --- | --- | --- |
| `Qwen3-235B-A22B` | 960 rows each; TP 2, 8 | 2,140 rows each; TP 1, 8; EP 1, 2, 4 |
| `Qwen3-30B-A3B-tiny` | 480 rows each; TP 1 | 800 rows each; TP 1; EP 1, 2, 4 |
| `llama2_7b_dense_example` | 480 rows each; TP 1 | none |

Each file is the row-wise concatenation of that model's published per-setting tables of the same kind, in plan order, 9,720 rows in total. The 28 rows of the six small checks are not included. `tables.REFERENCE_TABLES` names the four tables the plans and learning curves are derived from, so the `_v2` files do not change `generate.py`, `learning_curves.py` or `compare.py`. The simulator reads a `_v2` file only when an input-file flag names it.

## Plans from the scheduler's limits alone

`limit_plans.py` writes a sweep file for one profiler invocation from the limits of the scheduler that will be simulated. It reads no measured table, no gate scenario and no earlier run, so it also serves a model or device without any table.

```bash
"$py" "$suite/limit_plans.py" --output "$TMPDIR/attention.json" attention \
  --max_model_len 4096 --max_num_seqs 64 --max_num_batched_tokens 16384
"$py" "$suite/limit_plans.py" --output "$TMPDIR/routed_experts.json" routed_experts \
  --num_experts 128 --experts_per_token 8 --max_routed_tokens 16384 --expert_parallel_size 2
```

The attention file goes to `frontier.profiling.attention.main --sweep_file`, the routed-expert file to `frontier.profiling.moe.main --routing_input_file` with `--profiled_ep_rank extremes`.

- **Attention, 480 rows.** Each kind of call has a fixed number of rows, selected by the same farthest-point rule inside the kind: 64 decode-only calls of equal context, 64 decode-only calls of unequal context, 64 prefill calls of one request, 64 prefill calls of several requests, and 224 calls with prefill and decode requests. One selection over all kinds leaves decode-only calls with 14 of 480 rows, because their work varies in three counts only. Equal and unequal decode contexts are separate kinds: a table that holds only one of them cannot tell the summed context from the longest context.
- **Routed experts, 160 routes.** Token sizes are every size up to 16, then eight sizes per doubling up to the limit (96 sizes for 16,384 tokens); the routes are the balanced and skewed assignments of the registered plans plus the concentrated and the padding-boundary route at the limit. Above expert parallel size 1 each route is measured on the hottest and the coldest rank.

No table measured from such a file exists yet. The registered plans in `plans/` are not generated by this module and do not change.

## Routed-expert tables in two L2 cache states

For the ordinary MoE routes in this sweep, `record_function` keeps the L2 cache. Small operators run back to back in a decode step, so their weights are usually still in L2. `cuda_event` reads twice the L2 size before each timed call; with L2 kept, the event interval would also include the host's launch gap. The checked-in default tables predate the eviction read.

`l2_cache_states.py` generates the historical `l2_cache_state_plans/` job. At the registered revision (`fe3050e0`), it measured the same calls back to back on one H200:

- `<setting>-l2_evicted` ran `frontier.profiling.moe.main`, which then evicted for both methods.
- `<setting>-l2_kept` ran `profile_moe_keeping_l2_cache.py`, which replaces the eviction read with a counted no-op. It still does so for `cuda_event`. For an ordinary `record_function` run, the profiler now requests no eviction, so the script reports zero skipped evictions and exits with an error after profiling. The script needs `--disable_ray --num_gpus 1` so all calls use the replacement in the same process.

Each setting's route file is the registered one plus routes at 24 small token counts (every count up to 16, then 20 to 64 in the steps of the decode CUDA graph capture sizes), where the registered plans hold one to four rows per count: balanced and skewed assignments at every count, strided assignments (`stride-1`, `stride-2`, `stride-4`) that vary the active experts at one count, and split assignments (`split-r1`, `split-r2`, `split-r4`) that put part of a token's choices on a second rank at EP2 and EP4. The same global assignments are used at every EP. The job holds 4 small checks and 36 settings, 21,984 rows.

```bash
"$py" "$suite/l2_cache_states.py" --output "$TMPDIR/l2_cache_states"
diff -qr "$suite/l2_cache_state_plans" "$TMPDIR/l2_cache_states"
```

To repeat the two-state measurement, use the profiler and plan from `fe3050e0`. Submit it like the registered job, with the plan directory as the worker's second argument: `"bash $PWD/$suite/worker.sh $run_tag l2_cache_state_plans"`. `measured.publication` and `compare.py` read the registered job only; they do not read this publication.

The run `operator-sweep-h200-d38-v1` measured this job in 40 invocations. Its rows are kept under `data/profiling/vllm/v0.10.2/compute/h200/<model>/` in files named by the cache state:

| Model | `moe_v3_l2_evicted.csv`, `moe_v3_l2_kept.csv`, `moe_kernel_only_v3_l2_evicted.csv`, `moe_kernel_only_v3_l2_kept.csv` |
| --- | --- |
| `Qwen3-235B-A22B` | 3,840 rows each; TP 1, 8; EP 1, 2, 4 |
| `Qwen3-30B-A3B-tiny` | 1,650 rows each; TP 1; EP 1, 2, 4 |

Each file is the row-wise concatenation of that model's per-setting tables of the same kind and state, in plan order. The 24 rows of the four small checks are not included. Like the `_v2` files, these files are not read by `generate.py`, `learning_curves.py`, `compare.py` or any default input.

## Grouped GEMM on lanes with one to three active experts

`grouped_gemm_lane_plans/job.json` measures one- and two-token routes for `Qwen3-235B-A22B` (TP 1 and 8) and `Qwen3-30B-A3B-tiny` (TP 1), each at EP 2 and 4. Every active-expert count from one to three occurs on a measured hottest or coldest rank in at least four distinct routes per token count. At two tokens, a lane with `a` active experts receives every row count from `a` to `2a`: for example, two rows can hit the same expert twice or two different experts. The ordinary MoE profiler runs the same routes with `cuda_event` (evicts L2) and `record_function` (keeps L2).

```bash
"$py" "$suite/grouped_gemm_lanes.py" --output "$TMPDIR/grouped_gemm_lanes"
diff -qr "$suite/grouped_gemm_lane_plans" "$TMPDIR/grouped_gemm_lanes"
```

Submit on one H200 as above, with `"bash $PWD/$suite/worker.sh $run_tag grouped_gemm_lane_plans"`. The job estimates 679 s for two small checks (8 rows) and twelve full settings (576 rows), before setup and publication.

The run `operator-lanes-h200-d56-v1` measured this job. Its twelve full settings are kept under `data/profiling/vllm/v0.10.2/compute/h200/<model>/` as `moe_v3_lanes_l2_evicted.csv` (`cuda_event`) and `moe_kernel_only_v3_lanes_l2_kept.csv` (`record_function`): 192 rows each for `Qwen3-235B-A22B` and 96 rows each for `Qwen3-30B-A3B-tiny`. Each file is the row-wise concatenation of that model's per-setting tables of the same kind, in plan order, without the 8 rows of the two small checks. No default input reads them. Trained only on the `_v3` table of the same setting and cache state, the grouped GEMM fit misses the 584 measured rows by a median 5.5%, and by 27.7% on lanes with one active expert. With the rest of the run's rows added to its training, it misses each held-out half by a median 0.7%.

## Linear operators without an H200 table

`linear_operator_plans/job.json` measures the kernel-only linear-operator table of `Step2Mini-tiny` and `Phi-tiny-MoE-instruct` on one H200: TP 1, 2, 4 and 8 at 21 token counts from 1 to 4,096, 84 rows per model. These two models hold the operators that no checked-in H200 table measures (`attn_inter_norm`, `attn_wq_proj`, `mtp_fusion_proj`, `lm_head_linear` and `add`). `tests/comparison/calibration/roofline_against_measured.py` compares the roofline work model with these rows. Submit it like the registered job, with the plan directory as the worker's second argument: `"bash $PWD/$suite/worker.sh $run_tag linear_operator_plans"`.

The run `operator-linear-h200-d44-v1` measured this job. Its two tables are kept as `data/profiling/vllm/v0.10.2/compute/h200/<model>/linear_op_kernel_only_v3_l2_evicted.csv`, 84 rows each; the name records that the linear profiler ran its untimed L2 eviction read before each observation. No default input reads them.

## Compare the published tables

On the CPU worktree, using the same `py`, `suite`, `evidence` and `run_tag` as above (reset `PYTHONPATH=$PWD` after the submitter environment):

```bash
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=2
py=/data/ycfeng/envs/frontier-py310/bin/python
"$py" "$suite/compare.py" --measured-dir "$evidence/runs/$run_tag/result" \
  --output "$evidence/runs/$run_tag/verdict.json"
```

`comparisons` holds the three `switch`/`no switch` results. `settings` reports row counts, blind rank pairs, train/blind overlap, group sizes and identities, baseline and candidate median absolute percentage errors, lost predictions, and repeat spread (median population standard deviation in ms and median per-row range as a percentage of its median). The same blind rows are used for both estimators. Checked-in tables without known uniform lane padding stay on the old two-feature path for the *table* comparison, so changing features is judged separately.

1. **Old against new:** train on each table's registered training identities and predict both blind tables. A kernel must answer every query answered by the baseline and match or beat its median error in more than half of judged groups with baseline answers. Report the within-0.3-point count separately. The overall result requires all three kernels to pass. There is no cross-table verdict where no old setting exists.
2. **Shuffling:** compare the forest on the load-imbalance set with the delivered model on the new measurements: a time per domain routed row whose ratio also reads the load-imbalance set. Every judged group must be within 0.3 points inside the measured range and strictly better outside it, with ticket 04's rounding policy.
3. **EP lanes:** on the 54 frozen routes at EP2 and EP4, score the old two-feature forest and the lane-work fit by physical rank, hottest/coldest role and the actually slower lane per identity. Ties on measured time select the smaller rank. Apply ticket 04's inside/outside criterion; additionally, the slower-lane error must not increase. The maximum across two *predicted* lane times is a separate diagnostic. The published structural coefficients apply only to tiny TP1/EP2 kernel-only and do not decide a switch.
