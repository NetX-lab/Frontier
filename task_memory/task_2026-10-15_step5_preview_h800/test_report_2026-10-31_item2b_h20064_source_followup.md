# Item 2b H20064 active source follow-up — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Complete native fitting and actual PREFILL support: 372/420 queries, four rejected dummy-source keys, with the full original-versus-follow-up comparison retained. |
| 2026-10-31 | Run the one reviewed original-producer source follow-up, preserve native216-row collection and continue unchanged model/support evaluation. |

## Result and reviewed scope

The sole job `exp-1031-124700-710254` completed with launcher exit0. The dedicated collector confirms platform Succeeded and obtains72 original training rows and144 evaluation-only held-out rows. Both cloud/local CSV SHA256 checks match. Native fitting and the existing-schedule support check are complete. Support is **372/420**, with **four unique CUDA_EVENT dummy-source gaps**; the support verdict remains **INSUFFICIENT_EVIDENCE**. Job completion alone does not admit an input bundle.

Source timing outcome reviewR002 permits this one unchanged H20064 active CUDA_EVENT follow-up because both original diagnostic baselines qualify for the selected BF16 active scope. It does not qualify sibling dummy lanes, the FP8 group, gathered experts or any held-out reading by assertion. Both H20032 source-followup stages remain withheld. No timer implementation, event scheme, source input, sample clipping, threshold, producer API or core is changed.

Use the already verified stage `/data/ycfeng/tmp/d31_prefill_source_followup_20261031_01/stages/h20064_prefill_cuda_event_source_followup_20261031_01/stage`, from `ready_packages02.json`. Its CPU builds, verification and two exact CLI dry runs are complete in `11e632be` and are not repeated. Source is clean16d83e79; manifest SHA256 is `7de891447f4540d518ed3db618a11f7bd63eb6fb0b9a44730377a22a8430cf0a`. Train and held-out JSON bytes match the original respective files. This follow-up has one training input and two held-out inputs,72/144 physical cells, with no held-out promotion.

## Execution and evidence

Local root: `/data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01`. Commands run from the main worktree with `ulimit -Sv31457280`, temporary files under `/data/ycfeng/tmp`, bytecode disabled and existing personal StepMind credentials. The prefix is shell syntax in recorded scripts; credentials are never printed. Preflight uses the exact original `positiveTags` field and suffix-aware EXP_ID matching; it verifies two original task H200 active, one requested and no duplicate or previous local submission.

```bash
python3 -u -B /data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01/launch_packages01.py
timeout 21600s /data/ycfeng/tmp/stepmind-env/bin/python -u -B /data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01/collect_completed01.py
```

Supervisor session6039/PID2069981, child launcherPID2069983; dedicated collector session12046/PID2071785. This collector does not replace the original decode collector1468449. The existing frozen submit script selects one non-preemptible H200 onstep_main, personal creatori-fengyicheng, pinned imagef037d958 and exact current-host NFS source. Startup snapshot04:48:08Z passes all platform identities; later04:50:17Z verifies actual worker NVIDIAH200 and torch2.13.0+cu130. The collector independently verifies the terminal platform before collecting; no stop or duplicate is issued.

Cloud artifacts remain under `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_h20064_prefill_cuda_event_source_followup_20261031_01`; SSH reads only the corresponding `/mnt/ws-jfs/ycfeng` directory. Local CSVs and fitted models remain needed by later input integration. Raw profiler traces are not downloaded. Training CSV SHA256`95f0db8fc9265d16263654c4319b64fecedd23934deb974501d0e754fc2e4acd`; held-out`9250e3181bafa273512d8e2d55aae21505eae704b4c281451bc96cb6cd4a9acd`.

Unchanged analysis uses the verified `moe_curve_analysis.py`, runtime Python3.10.6 at `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, clean16d83e79, one BLAS/OMP thread, four training jobs, timeout7200s and isolated cache. Every observed field and CV<=0.05 check remains. After fitting, `check_prefill_support03.py` selects the new CUDA_EVENT models and original qualified H20064 KERNEL_ONLY models, querying the original balanced source inventory once. It does not assert complete position-priced schedule support.

Durable evidence: `evidence/d31_item2b_h20064_source_followup_20261031/`, including selected exact scripts, ready package, preflight, submission, platform snapshots and collection receipt. Completed numerical and support findings follow below; the original producer, fits and support check are not repeated.

## Completed numerical evaluation and support

The dedicated analysis completed at **2026-10-31T04:54:22Z**, exit 0. The already completed support check writes **2026-10-31T04:55:18Z** and exits 0 in the preceding session; its domain verdict is INSUFFICIENT_EVIDENCE. Its retained invocation is `check_prefill_support03.py h200_64`, using the runtime Python and clean checkout above. The command's original shell environment prefix is not retained as a standalone receipt; this continuation reads its script, log and output, and does not claim to replay that invocation.

| CUDA_EVENT result | Original H20064 collection | Follow-up collection |
| --- | ---: | ---: |
| Physical CSV rows, train + evaluation-only held-out | 72 + 144 | 72 + 144 |
| Training quality passes / observations | 69/84 | 70/84 |
| Held-out quality passes / observations | 138/168 | 141/168 |
| All quality passes / observations | 207/252 | 211/252 |
| Supported held-out queries | 142/168 | 144/168 |
| Supported and quality-passing held-out queries | 136/168 | 141/168 |
| Maximum relative duration error in that qualified population | 1.9224% | 7.150439% |
| Predicted-versus-actual kernel-count mismatches | 0 | 0 |

The qualified populations differ between these independent profile generations. The follow-up is not a paired demonstration of uniformly better accuracy: one previously qualifying FP8 quantization training observation now fails, while the total training quality increases from 69 to 70; maximum qualified held-out error increases. All 41 rejected follow-up observations fail CV only and stay rejected. No held-out row enters training; no sample is clipped. The existing summary reports zero non-exact-count or estimated-active held-out predictions, so unseen active-count accuracy remains unverified.

The follow-up's largest qualified error is FP8 `moe_gating_routing_topk`, group 3–87, source lane 2 in evaluation-only `h200_64_prefill_00004_heldout_source_order`: predicted **0.04843199998 ms**, actual **0.04520000145 ms**, absolute error **0.00323199853 ms**, relative error **7.150439%**, with actual/predicted count **12/12**. These are individual operator readings, not a new E2E calibration result.

The unchanged runtime support checker selects the follow-up CUDA_EVENT models plus the original KERNEL_ONLY models and queries all five original PREFILL input/mode entries. Support moves from **368/420 to 372/420**. FP8 and BF16 source initialization now pass for both measurement families; the previous BF16 paired gating failure is resolved in this finite check. Four CUDA_EVENT keys remain missing: FP8/BF16 gating linear and routing top-k at physical/live source rows **1/0**, `standalone_legacy`, gathered width **6131**, active global input `h200_64_prefill_00000`. The missing-query list deduplicates equivalent sibling dummy lanes; it must not be read as just four failed individual forward calls. No KERNEL_ONLY gap remains in this PREFILL check.

The raw training observations for these dummy lanes remain CV-rejected. A successful active source pair does not qualify the dummy keys. This closes the single authorized unchanged H20064 follow-up and leaves the persistent dummy-source measurement problem explicit. The independent Codex outcome review in `review_2026-10-31_item2b_h20064_source_followup.md` accepts the 70 training observations and 141 validation observations as partial evidence, keeps all 41 failures and withholds publication. Another identical full-source retry is not justified.

The read-only continuation command is:

```bash
ulimit -Sv 31457280
timeout 60s python3 -B /data/ycfeng/tmp/d31_h20064_source_followup_record_20261031_01/read_results01.py
```

It derives the table from both existing observations/held-out CSVs and retains the exact follow-up summaries, rows, support/missing output and complete comparison in `evidence/d31_item2b_h20064_source_followup_20261031/`. It does not invoke a producer, fit, support query, GPU operation or regression test. The original decode snapshot at **04:57:59Z** confirms both original task jobs Running, with their launchers alive and native training progress **5689/12456** (H20032) and **6121/11520** (H20064). Their existing supervisor and collector remain unchanged.

## Limits

Per-observation quality and finite held-out evaluation are complete; all four native-source initialization groups pass. Complete input support, decode coverage, actual position-priced schedule coverage and production admission remain pending. No new profiling input is published and no routing or G/E result is accepted. The earlier finite BF16 active error12.6176% remains visible. The two original decode jobs and unique collector stay protected; D31.10, queue2, cadence off, collectiveB unchanged, six deferred topics and completed77/77 plus519/519 remain.
