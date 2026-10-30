# Item 2b original H20064 source inventory — October 30, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-30 | Preserve the original terminal source inventory, exact linear shape reuse and the dependent CPU supplement continuation. |

## Result and limits

The original H20064 source02 run completed with exit0 in tool session26050. It contains128 formal requests,917,504 total tokens,131,072 output tokens and4,512 forwards. Its5 PREFILL/3,481 DECODE unique source inputs supply the next actual operator coverage check. No inventory was restarted and the only coverage collector remains the original process.

The two existing L2 linear packages cover every H20064 local linear width. No additional L2 package is needed for these shapes; native timing and CV remain unverified. Source remains clean16d83e797ec6f8d6c2041f97455a94a1e8f3212e. There is no core, table, price, routing or formal G/E change. Reuse77/77 fidelity and519/519 cache equality; do not rerun them.

This is a balanced-priced source inventory. It records planned position-cyclic source counts for later operator demand, and cannot prove the future position-priced schedule or routing acceptance. Its request metrics remain diagnostic. G w01_q2 still passes8/14 rows at10%; E w01_q2 remains exploratory with14/14 and maximum error5.36%. Finite BF16 active held-out timing error12.6176% remains visible.

## Original scenario and outputs

Source checkout: `/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7`.
Original source directory: `/data/ycfeng/tmp/d31_inventory_20261030/h200_64_source02`.
Original stdout: `h200_64_source02.log` in the inventory root.
Original options: `/data/ycfeng/tmp/step5_d31_profiles_20261026/options05/predictor_options_h200_64_host.json`.
Original cache reused: `/data/ycfeng/tmp/d31_inventory_20261030/h200_64_source01/cache`.

| Forward class | Observed forwards |
| --- | ---: |
| DECODE FULL | 3,360 |
| DECODE PIECEWISE | 128 |
| PREFILL FULL dummy | 896 |
| PREFILL NONE real | 128 |
| Total | 4,512 |

The four real PREFILL source placements occur32 times each. Local rows are6128 on the real lane and1 on the other three lanes. Observed DECODE local physical widths are1/2/4/8/16/24/32. Width and graph-mode forward totals both equal4,512.

The original collection used the unchanged `run_inventory.sh`. Its case/cache arguments are retained from the original process, and the full actual Frontier argv is `frontier_command.json` in the evidence directory. The original top-level shell start timestamp was not separately captured; the source's elapsed time and original log are retained. The source process was not repeated to create a new receipt.

```bash
bash /data/ycfeng/tmp/d31_inventory_20261030/run_inventory.sh h200_64 source02 /data/ycfeng/tmp/d31_inventory_20261030/h200_64_source01/cache
```

The wrapper sets PYTHONPATH=<clean16d83e79>,TMPDIR=/data/ycfeng/tmp,PYTHONDONTWRITEBYTECODE=1,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,WANDB_DISABLED=true,VIDUR_DISABLE_WANDB=1; ulimit-v31457280 and timeout36000s. Python is `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`,version3.10.6.

## Linear shape reuse

| Role | Actual H20064 required local widths | Existing L2 widths, both cuda_event and record_function | Missing |
| --- | --- | --- | --- |
| PREFILL | 1,6128 | 1,6128 | 0 |
| DECODE | 1,2,4,8,16,24,32 | 1,2,4,8,16,24,32,40,48 | 0 |

Both existing plans use attn_tp8,ffn_tp8,moe_tp1 and the same H200/source/model. This check inspects the actual producer arguments and compares shape sets; it does not execute another producer or admit an observation. Reuse receipt: `linear_shape_reuse01.json`.

The first ad hoc reader assumed a command/argv field and failed with KeyError:argv before any stage write. Actual L2 manifests use arguments. Inspection established this cause; the corrected reader passed once. The original failure receipt is retained. No frozen stage, profile row or source code changed.

```bash
ulimit -v 8388608
timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_h20064_supplement_20261030_01/check_linear_reuse01.py
```

## Coverage dependency and actual supplement continuation

At collection time,the sole collectorPID2759170 is running its original H20064 coverage childPID2013904. `h200_64_coverage01_receipt.json` and `h200_64_coverage01/coverage_summary.json` do not yet exist. The hash-bound coverage script remains af0138d3923ab28a35e3741c694c6a56733a9aad2f20739ca9775d9dec343b49. Do not repeat or edit it.

One dependent CPU continuation runs in tool session90070,PID2130621,root `/data/ycfeng/tmp/d31_h20064_supplement_20261030_01`. It waits for the existing successful terminal coverage receipt, then runs the committed selector and existing stager only for recorded missing P CUDA_EVENT/P KERNEL_ONLY/D KERNEL_ONLY families. New stage names and cloud output generations carry item2b_h20064_<label>_20261030_01. Each necessary stage uses1 non-preemptible H200/step_main and the unchanged pinned image/source/native/offline dependencies. This CPU continuation performs no platform call. It stops a failed auxiliary branch with evidence and does not affect the original collector or other sessions.

```bash
cd /data/ycfeng/Frontier/.worktrees/step5-preview
ulimit -v 25165824
timeout 7200s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_h20064_supplement_20261030_01/run_actual_supplements01.py > /data/ycfeng/tmp/d31_h20064_supplement_20261030_01/run_actual_supplements01.log 2>&1
```

Inspect its existing continuation_state.json,stage_commands.json and per-label commands before taking any action. Do not create a second continuation or restart the original inventories/collector. Stage verification and actual dry-run counts remain pending; only their successful current outputs may expand the GPU package list. The existing verified five-package Pi list remains unchanged and unsubmitted.

## Verification

| Check | Expectation | Actual | Status |
| --- | --- | --- | --- |
| Original terminal source | Successful original process | session26050 exit0;PID2247895 gone | PASS |
| Request/token admission | Complete canonical source demand | 128 /917,504 total /131,072 output | PASS |
| Forward conservation | Width and graph totals match | 4,512/4,512;5P+3,481D unique inputs | PASS |
| Source provenance | Clean current source and current options | clean16d83e79 and original options05/cache | PASS |
| L2 local shape coverage | All actual widths in existing plans | Both roles and both methods covered;0 missing | PASS for shapes |
| Parent archive | Retained bytes equal original files | 11 file hashes match | PASS |
| Original H20064 coverage | Complete original summary/receipt | Running; no terminal summary yet | PENDING |
| Required H20064 stages | Select actual gaps,verify,new dry runs | Existing dependent continuation waits | PENDING |
| Native observations / new G/E | Count/sample/CV and actual position schedule first | No GPU call,new observation or formal rerun | PENDING |

Evidence: `evidence/d31_item2b_h20064_source_20261030/`. It includes original summary/Frontier argv/log/wrapper,terminal receipt,linear reuse/failure records,process snapshot and continuation launch/script/state. Parent collection used ulimit-v8388608 and timeout60s. No core tests,fits,old dry runs or old inventories were repeated.

## Remaining acceptance

Collect complete original H20064 coverage and the dependent stage results. Preserve missing non-exact active held-out limits. Restore current Pi openai login after its existing HTTP400invalid_grant before any GPU operation; do not retry refresh or replace account/provider. The current five packages are already authorized and need no additional approval. Once new H20064 stages pass,add only those exact necessary packages to the once-only Pi submission list. Native source/device/timing/count/sample/CV<=5%,held-out support,new input generation and actual position-schedule coverage precede routing and cleanG/E. Keep cadence-off,B unchanged,queue2 and all six deferred topics.
