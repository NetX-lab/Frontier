"""Render the CPU transport report from retained comparison/verification evidence."""
import argparse
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
TASK=HERE.parents[1]
LABELS={'fp8_dispatch':'FP8 dispatch','bf16_dispatch':'BF16 dispatch','combine':'Combine','tp_all_reduce':'Matched TP8 all-reduce'}
COUNTS={'fp8_dispatch':85,'bf16_dispatch':3,'combine':88,'tp_all_reduce':272}


def stat(s):
    if not s or not s.get('n'):
        return 'N/A; n=0'
    return f"{s['mean_us']:.6f} / {s['median_us']:.6f} [{s['p10_us']:.6f}, {s['p90_us']:.6f}]; n={s['n']}"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    x=json.loads((HERE/'comparison.json').read_text())
    y=json.loads((HERE/'p1_control_kernels.json').read_text())
    v=json.loads((HERE/'verification.json').read_text())
    lines=[]
    def put(text=''):lines.append(text)
    put('## Modification History\n\n| Date | Change |\n| --- | --- |\n| 2026-11-07 | Created CPU-only common-estimator comparison: G DP4 b16; E DP2 b8/b16 and t040 b24; P1 control timelines, sequence diagnostics, explicit source bridge, closure, classification and admission limits. |')
    put('\n# D31.13 transport estimator comparison')
    put('\n## 1. Assignment, outcome and settled decisions')
    put('**CPU analysis implemented; no confirmed category-(c) price error is established.** The final verifier has 576 PASS and one task-record snapshot FAIL caused by the concurrent progress update described in section 8; the analysis inputs and numerical checks pass. No claim of a completely unchanged shared task directory is made. G dispatch and combine reproduce the audit. The common shortest-peer TP estimator differs slightly from the audit’s latest-entering TP-rank duration. P1’s sequence kernels can be compared with native kernels. P1’s retained five-call control timelines support a further comparison for DP, and a provisional chronological-ordinal comparison for overlapping TP kernels. The original price acquisition has no durations. Its estimator and replay-context parts therefore remain non-identifiable individually; their measured sum and the reason are reported below. A four-part P1 diagnostic bridge closes every difference numerically, with its acquisition and profiling limits exposed.')
    put('Working root: `/data/ycfeng/Frontier/.worktrees/step5-preview`. Allowed deliverables: new scripts/small outputs in `task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_13_transport_estimator/` and this new report. Private scratch holds regenerated compact E exports. This executor edited no existing task record, report, review, follow-up script, simulator source, profile CSV or frozen worktree. The brief identifies HEAD `4a436e2d` and pre-existing lead edits to requirements/plan; no Git operation was used to change or verify that claim. All actual analysis-input hashes are verified; the initial progress.md preservation hash differs after a concurrent cleanup-task update, recorded separately below. Claude retains review, acceptance, commits and records.')
    put('YC’s same-payload/same-price principle remains settled (`requirements.md:1578-1599` and the adopted CPU-only scope at `requirements.md:1609-1615`; `plan.md:1418,1426`). Option 4’s last-entry price statistic is retained. All descriptive kernel means below are diagnostics, not replacement medians or proposed admitted prices. No GPU operation, simulation, new measurement, price/routing change or modeling term was performed.')
    put('\n## 2. Sources, estimators and boundaries')
    put('All time tables are µs per call unless stated as ms per step. A statistics cell is **mean / median [p10, p90]; n**. Quantiles use the existing benchmark nearest-index reducer. Means are the central values for native/P1 kernel comparisons, exactly as follow-up 3; medians of per-row event medians remain the current price. Pooled per-call samples and independent replay/step counts are distinguished; thousands of layers are not thousands of independent passes.')
    put('The common estimator is the mean of individual-call minimum peer kernel durations: DP peers on each of eight rails, then equally over rails/layers/complete steps; TP peers within each engine, then equally over engines and matched calls/steps. `dispatch_rail_structure.py:76-119` supplies the existing rail table; `native_decode_critical_path.py:30-93` supplies classification and complete, one-to-one, non-mixed step matching. FP8/BF16 positions come from `evidence/d31_13_dp4_wait_decomposition/dp_wait_decomposition.py:197-200` and the model config, preserving 85/3/88 calls. The embedding reduction is excluded from the matched 272 TP reductions, as is the terminal logits gather. The P1 sequence itself contains 273 TP reductions.')
    put('Current price C0: the original five-call graph, per-rank CUDA-event replay interval divided by five, minimum within each group/repeat, median over those samples, then the backend median of payload-matched row medians. Source: `vllm_collective_benchmark.py:202-212,224-279,555-593`; loader selection/fitting: `measured_cc_backend.py:147-234,260-280`. The original `kernels.jsonl` has names/counts only; the acquisition’s event-free K5 is unavailable. This is an inspected raw-schema fact, not an assumption based on current source: current `vllm_collective_benchmark.py:735-758` now records timelines, while the older raw file does not.')
    put('P1 control C1 uses the same event statistic on 3 passes × 30 repeats, eight concurrent DP rails. Its `kernels.jsonl` additionally contains one five-call profiled replay per scenario/call site. P1 sequence Kseq uses five event-free-graph profiled replays, all labeled pass 2, not three profiled passes. Control and sequence reuse the same issue buffers (`decode_sequence_runner.py:98-113`), but profile separate executions. Sequence gaps use GPU spin sleeps rather than native compute (`decode_sequence_runner.py:118-140`). Its plain graph is profiled without in-graph timing events (`decode_sequence_runner.py:194-208`).')
    put('The P1 combine control’s recorded API is `reduce_scatterv_into_output`, while the original acquisition records ordinary `reduce_scatterv`; both show the BF16 RING_LL kernel family and identical row bytes. The diagnostic adapter matches their transport payloads while retaining `native_api_op` in every source row. This is not proof that their buffer/allocation policy caused a deterministic time difference. P1 source rows and timings remain unadmitted.')
    put('DP4 b16 payloads per rank: FP8 dispatch input/output 68608/274432 B, BF16 132096/528384 B, combine 524288/131072 B; matched TP8 131072 B. DP2 b16: dispatch output halves (137216/264192 B), combine input halves (262144 B), same TP bytes. DP2 b8 halves the b16 sizes. DP2 b24 is 1.5× its b16 sizes. Raw row locators and geometry are retained in `comparison.json:original,p1_controls,prices` and `p1_control_kernels.json:controls`; native tensor-per-call receipts remain incomplete, as already recorded in the audit section 6.')
    put('\n## 3. G: DP4 b16 like-for-like comparison')
    put('Native t036: 27 complete groups, 108 engine-steps, useful loads 9–10 per engine. Native t048: 23 groups, 92 engine-steps, 12–13 per engine. All belong to b16. G’s original and P1 event sources have three DP rows per collective (3 passes), 720 group-repeat samples per DP collective. TP event prices pool all matching graph call sites; exact counts appear below. Native/P1 kernel central values use the common estimator.')
    put('\n| Collective; calls/step | Native t036 statistics | Native t048 statistics | Current C0 | Δ t036/step ms | Δ t048/step ms |\n| --- | --- | --- | --- | --- | --- |')
    for key,label in LABELS.items():
        a=x['splits']['t036_b16'][key];b=x['splits']['t048_b16'][key]
        n1=x['native']['t036']['width_buckets']['16']['calls'][key]['kernel_shortest_peer']
        n2=x['native']['t048']['width_buckets']['16']['calls'][key]['kernel_shortest_peer']
        put(f"| {label}; {COUNTS[key]} | {stat(n1)} | {stat(n2)} | {a['current_price_us']:.6f} | {a['native_minus_current_ms']:+.6f} | {b['native_minus_current_ms']:+.6f} |")
    benchmark_table(put,x,y,'dp4','16')
    put('Dispatch totals close to the audit: **+0.957058 / +1.138379 ms** (FP8 plus BF16). Combine: **+0.733936 / +0.664905 ms**. The audit TP gaps **−0.233363 / −0.235393 ms** use latest-entering TP-rank kernels; their common-minimum counterparts are **−0.242826 / −0.244174 ms**. The explicit rank-selection adjustments are **−0.009463 / −0.008781 ms**. The subtraction of embedding/logits is retained, so this does not reinstate the broader TP-ending subtotal. These adjustments are descriptive residual accounting, category (a), and do not reopen the price statistic.')
    put('\n## 4. E: DP2, load selection and like-for-like comparison')
    dist=x['e_load_distribution']
    put(f"The retained untraced E host-probe distribution contains {dist['engine_steps']} engine-steps, mean {dist['mean_requests']:.3f} requests, median {dist['quantiles_requests']['0.5']}, mode {dist['mode_requests']}, p10/p90 {dist['quantiles_requests']['0.1']}/{dist['quantiles_requests']['0.9']}. Load selection weights each engine-step once. t016 (8–10 requests) is the closest available window to the median/mean and includes the median’s b16 width. Its 26 matched groups split into 23 b16 groups and three b8 groups. The b16 comparison does not pool b8 into b16. This is a typical-width comparison, not an exact 11-request trace or a ge10 workload weighting model.")
    put('t040 (about 20–21 requests) is an additional higher-load check. Actual E server config logs list capture sizes `[1,2,4,8,16,24,32,40,…,256]` and `data_parallel_size=2` (`comparison.json:native_capture_receipt`, server.log line 20). Thus t040 pads to **24**, not 32. `progress.md:2013-2015` identifies the three native load windows. t088 at about 42 requests (the retained progress description) is outside the P1 maximum width 32 and is not used. No DP4 number is transferred to E.')
    for window,width,title in [('e_t016','16','Typical-width E t016, b16'),('e_t016','8','Separate lower-width E t016, b8'),('e_t040','24','Higher-load E t040, b24')]:
        put(f'\n### {title}')
        rows=x['native'][window]['width_buckets'][width]
        put(f"Complete groups: {rows['replicas']}; engine-steps: {rows['replicas']*2}. Per-call statistics and signed differences:")
        put('\n| Collective | Native statistics | P1 sequence common kernel statistics | Current C0 | Native − current ms/step |\n| --- | --- | --- | --- | --- |')
        for key,label in LABELS.items():
            r=x['splits'][f'{window}_b{width}'][key]
            seq=x['p1_sequence']['dp2']['cases'][f'graph_decode_b{width}']['calls'][key]['kernel_shortest_peer']
            put(f"| {label} | {stat(rows['calls'][key]['kernel_shortest_peer'])} | {stat(seq)} | {r['current_price_us']:.6f} | {r['native_minus_current_ms']:+.6f} |")
        if width in ('8','16','24'):
            benchmark_table(put,x,y,'dp2',width)
        else:
            put('The lower-width original/P1 control event and kernel statistics are retained separately in `comparison.json:original.dp2.8,p1_controls.dp2.8` and `p1_control_kernels.json:controls.dp2.8`; they are included in the split table below.')
    put('At E b24, the original measurement has **no exact b24 source row**, so no per-call event or kernel sample is fabricated. C0 is the existing backend’s log-log interpolation between admitted b16 and b32 row-median points. The endpoint source rows/statistics are in `comparison.json:prices.dp2.24.*.interpolation`, not a median of pooled endpoints. P1 has exact b24 controls and sequence kernels, so those support the common estimator at b24. E b16 transport plus matched TP is about −0.838 ms/step; it is not a full-workload TPOT prediction.')
    put('\n## 5. Split, closure and what remains identifiable')
    put('For the original acquisition, write N=native common kernel mean, C0=current price, K5⁰=its unavailable event-free callwise peer-minimum five-call kernel mean, and Kseq=P1 sequence kernel mean. The requested true three-part split is: estimator **K5⁰−C0**, replay/context **Kseq−K5⁰**, remaining **N−Kseq**. Scale each by calls/1000. Since K5⁰ is absent, the first two parts cannot be separated; zero cannot be assigned to either. Their measured combined amount and remaining amount are:')
    put('\n| Window/width | Collective | Estimator + context ms | Remaining same-estimator ms | Total ms | Closure error ms |\n| --- | --- | --- | --- | --- | --- |')
    for window,rows in x['splits'].items():
        for key,r in rows.items():
            put(f"| {window} | {LABELS[key]} | {r['estimator_plus_context_ms']:+.6f} | {r['remaining_same_estimator_ms']:+.6f} | {r['native_minus_current_ms']:+.6f} | {r['closure_error_ms']:.3g} |")
    put('P1’s own control provides K5¹ and C1. Keeping the acquisition difference visible yields a useful four-part numerical bridge: **N−C0 = (C1−C0) + (K5¹−C1) + (Kseq−K5¹) + (N−Kseq)**. For TP, C1/K5¹ use the embedding issue reused by all P1 TP sequence positions; the all-call-site pooled event/kernel statistics are also retained. The raw-to-original gap is not silently attributed to an estimator.')
    put('\n| Window/width | Collective | Acquisition C1−C0 ms | P1 estimator K5¹−C1 ms | P1 context Kseq−K5¹ ms | Remaining N−Kseq ms | Total ms | Closure ms |\n| --- | --- | --- | --- | --- | --- | --- | --- |')
    for window,rows in y['splits'].items():
        for key,r in rows.items():
            p=r['parts_ms']
            put(f"| {window} | {LABELS[key]} | {p['acquisition_bridge']:+.6f} | {p['p1_estimator']:+.6f} | {p['p1_replay_context']:+.6f} | {p['native_minus_p1_sequence']:+.6f} | {r['native_minus_current_ms']:+.6f} | {r['closure_error_ms']:.3g} |")
    put('All numerical splits close well inside 0.01 ms/step. **They are not causal estimates of the original price’s three components.** The P1 control is profiled once per scenario/call site, while C1 covers separate unprofiled repeats. Its DP4 b16 combine kernel mean 195.250900 µs and profiled rank-span/5 mean 214.244525 µs differ substantially from the unprofiled event price 132.704002 µs. That rules out interpreting their subtraction as a clean timing-boundary correction. P1 control FP8 has a 403.911 µs maximum among only 40 peer-minimum call samples. The control/sequence contrast contains profiler/replay variation as well as context.')
    put('**TP control caveat:** every rank’s five-call timeline overlaps (128 negative adjacent gaps at DP4, 64 at DP2). The retained control timeline has no graph-node/correlation identifier for matching overlapping calls across peers. Its chronological-ordinal peer minima are therefore provisional, shown with †. An aggregate rank-span/5 is clock-local and does not require that ordinal mapping: DP4 b16 mean 6.841600 µs, DP2 b16 6.915200 µs, near sequence means 6.834994/7.013501. This is compatible with a replay/timing effect, but one profiled acquisition and missing original K5 do not establish a deterministic price correction. The overlapping control kernels are not sequential native compute-separated per-call durations.')
    put('The remaining N−Kseq is measured under the same kernel statistic, but native real compute and P1 spin are different contexts. At G, it sums to about **+0.330 / +0.441 ms/step** across dispatch, combine and matched TP, with opposing collective signs. No statement that a difference persists under the same estimator **and exact native context** is supported. Native/P1 source receipt differences and profile perturbation remain unresolved.')
    put('\n## 6. Exclusive classification and candidate decision')
    put('\n| Part | Exact category | Evidence and consequence |\n| --- | --- | --- |')
    put('| Original estimator K5⁰−C0, every collective/width | unresolved | Original raw kernel identities contain no duration; individual amount unavailable. |')
    put('| Original replay-context Kseq−K5⁰, every collective/width | unresolved | Missing K5⁰; native compute is not P1 spin. |')
    put('| Original remaining N−Kseq, every collective/width | unresolved | Common kernel statistic exists; exact context, native tensor/buffer/effective-environment receipts and repeat stability do not. |')
    put('| P1 acquisition bridge C1−C0, every collective/width | unresolved | Same event estimator, different acquisition/date; combine API/buffer policy differs. E b24 C0 is interpolated. |')
    put('| P1 estimator K5¹−C1, every collective/width | unresolved | Distinct profiled/unprofiled executions; one control profile only; TP ordinal matching provisional. |')
    put('| P1 replay/context Kseq−K5¹, every collective/width | unresolved | Diagnostic numerical contrast, one vs five separate profiles, plus TP overlap/matching and spin context. |')
    put('| P1 remaining N−Kseq, every collective/width | unresolved | Same statistic, native context and repeat/rail effects are not controlled. |')
    put('| Identified rare stall excess within native transport | (a) residual | >1 ms above own-rail median, changing ranks/rails, retained follow-up-3 events. This subset is already inside the totals. |')
    put('| Audit latest-entering TP rank → shortest TP peer reconciliation | (a) residual | Measured rank-selection difference, explicit bridge; no source price adjustment. |')
    put('No transport part is established as category (b), and none is category (c). Earlier native-specific routing allocations remain outside this assignment. A category-(c) claim requires reproducibility across passes, repeats, ranks and rails, following payload/configuration rather than rare events, and consistency at DP2 where available. Thousands of correlated layer samples cannot replace missing profiled passes. DP4 and DP2 P1 control contrasts reverse sign for DP operations at b16; TP’s control timeline overlaps and lacks peer-call receipts; native dispatch contains identified tails. Payload agreement/kernel-family agreement alone does not meet that test.')
    put('\n| Already-included native residual subset | t036 ms/step | t048 ms/step |\n| --- | --- | --- |')
    for call in ('dispatch','combine'):
        put(f"| {call}: stall excess above own-rail median | {y['native_stall_transport_residuals']['t036'][call]['above_own_rail_median_ms_per_step']:.6f} | {y['native_stall_transport_residuals']['t048'][call]['above_own_rail_median_ms_per_step']:.6f} |")
    put('These residual subsets use 16/12 dispatch stalls and 3/3 combine stalls. They must not be added to the split or replaced by follow-up 3’s larger critical-rail/peer-wait allocations. The old end-alignment uncertainty (dispatch about ±0.35 ms/step, combine arrival-order deviations about ±1.2 µs/call) remains an interpretation limit (`test_report_2026-11-02_dp4_dp_wait_decomposition.md`, Verification limits). Taking shortest durations does not need clock alignment, but interpreting them as pure transfer relies on end behavior. No rank/rail-specific modeling is proposed.')
    put('Event repeat/rail stability is observed separately from kernel-profile reproducibility. The ranges below are descriptive means under the same event minimum reducer; they do not substitute a new price statistic. Kernel profiles cannot supply a three-pass range because only one control profile and sequence pass 2 were retained. Rank-level event distributions remain in the JSON; rank-dependent skew is not a price correction.')
    put('\n| Source, geometry b16 | Collective | Mean over each pass, min–max µs | Mean over each rail/TP group, min–max µs |')
    put('| --- | --- | --- | --- |')
    for source,label in [('original','Original'),('p1_controls','P1 control')]:
        for dp in ('dp4','dp2'):
            for key in LABELS:
                row=x[source][dp]['16']['calls'][key]
                passes=[r['mean_us'] for r in row['by_pass'].values()]
                groups=[r['mean_us'] for r in row['by_group'].values()]
                put(f"| {label} {dp} | {LABELS[key]} | {min(passes):.6f}–{max(passes):.6f} | {min(groups):.6f}–{max(groups):.6f} |")
    put('**No candidate corrected price is established.** Therefore there are no admitted or proposed category-(c) source rows/statistic/admission limits to hand off, and the conditional R4 sensitivity decision table is **not applicable**. No nonzero projection is made. Measured ge10 baselines remain separate: G TPOT mean **−16.38%**; E TPOT mean **−9.51%** (passes 0.1), E TPOT p50 **−10.48%** and E2E p50 **−10.27%** (both fail 0.1). This diagnostic neither repairs those gates nor predicts their change. A workload-weighted projection would need explicit request/step/critical-path weights and unchanged-scheduling assumptions; none is supplied by these trace windows.')
    put('\n## 7. P1 admission limits applied to each diagnostic quantity')
    put('\n| Failed gate | What was measured | Effect on this comparison |\n| --- | --- | --- |')
    put('| A1 CV | 43/126 timed per-call rows exceed 5% (DP4 14, DP2 29) | Applies directly to event-bracket repeat prices. Does not prove each kernel minimum has that CV; those have only five sequence profiles and one control profile. Cross-pass kernel reproducibility remains unavailable. |')
    put('| A2 graph perturbation | Timed/plain +3.9–11.5%; profiled/plain +3.2–9.9% | Timed graph includes six external events per MoE layer; plain profile does not. Removing event bracketing avoids that specific perturbation for kernel durations, but Kineto/CUPTI profiling still perturbs the replay. Control/sequence kernel comparisons are diagnostic. |')
    put('| A4 preflight/runtime | Runtime/image match, preflight fails 27/32 DP4 and 16/16 DP2 ranks; queue-held issues on three timed replays | A failed event-offset preflight does not directly alter a duration read from a kernel’s start/end timestamps. It prevents admission of timed event quantities. Unprofiled C1 uses separate control timing/queue checks, not an exception that admits P1 sequence prices. |')
    put('| A5 timed/profiled attribution | 35/42 per-call comparisons fail, timed values about 6–10 µs higher | Those critical-rank numbers are neither shortest-peer transport nor event-free kernel prices. This report recomputes both event-minimum diagnostics and kernel minima and never imports 183.0/134.6/161.4 µs as transport. A5 does not disappear under the new estimator. |')
    put('A3 kernel identity, A6 critical-rank-rule agreement and A7 tested spin sensitivity passed in the prior admission, but do not validate shortest-peer cross-pass prices, TP overlapping control ordinal matching or an original-source estimator correction. The prior 183.0/134.6/161.4 µs DP4 b16 values use the P1 critical-rank selection and include synchronization on that selected rank; they must not be compared with shortest-peer native transport. Admission facts: `test_report_2026-11-02_p1_decode_sequence_admission.md:7-11,65-103`; execution boundaries: `decode_sequence_runner.py:118-140,194-208,322-340`. P1 remains **NOT ADMITTED**, consistent with YC’s November 2 closure.')
    put('Recomputed P1 timed single-call **event-minimum** diagnostics are also retained, not confused with kernels. They use 3×30=90 independent timed replays per width, averaging min(a1−a0) or min(r1−r0) over DP peers and rail/layer positions:')
    put('\n| Geometry/width | Collective | Timed event statistics | Event-free sequence kernel statistics |\n| --- | --- | --- | --- |')
    for dp,width in [('dp4','16'),('dp2','8'),('dp2','16'),('dp2','24')]:
        for key in ('fp8_dispatch','bf16_dispatch','combine'):
            timed=x['p1_timed'][dp][f'graph_decode_b{width}']['calls'][key]
            kernel=x['p1_sequence'][dp]['cases'][f'graph_decode_b{width}']['calls'][key]
            put(f"| {dp} b{width} | {LABELS[key]} | {stat(timed['event_shortest_peer'])} | {stat(kernel['kernel_shortest_peer'])} |")
    put('\n## 8. Verification, exact commands and observed results')
    put('Commands ran from the working root, CPU only, with `PYTHONDONTWRITEBYTECODE=1`, `-B`, explicit interpreters and timeouts. No dependency installation or GPU initialization was needed. Exact reproducible commands:')
    put('''\n```bash
T=task_memory/task_2026-10-15_step5_preview_h800
S=$T/evidence/d31_13_transport_estimator
O=/data/ycfeng/tmp/codex-implement/bdb1247b-848e-49f6-b0a0-c9cc42d63518/scratch
R=/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python
P=/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python
N=/data/ycfeng/tmp/step5_d31_devtl_20261026/h200_32_devtl01/stage/evidence/nodes
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" timeout 900s "$R" -B /data/ycfeng/tmp/d31_diag/critpath/extract.py "$N" load_t016 "$O/e_t016.json.gz" > "$S/extract_e_t016.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" timeout 900s "$R" -B /data/ycfeng/tmp/d31_diag/critpath/extract.py "$N" load_t040 "$O/e_t040.json.gz" > "$S/extract_e_t040.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" timeout 1200s "$R" -B "$S/compare_transport.py" --native-e "$O/e_t016.json.gz" --output "$S/comparison.json" > "$S/comparison.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" timeout 600s "$R" -B "$S/extend_e_window.py" --comparison "$S/comparison.json" --native-e "$O/e_t040.json.gz" > "$S/extend_e_window.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" timeout 120s "$P" -B "$S/control_kernels.py" --comparison "$S/comparison.json" --output "$S/p1_control_kernels.json" > "$S/control_kernels.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" timeout 120s "$P" -B "$S/verify_comparison.py" --comparison "$S/comparison.json" --control "$S/p1_control_kernels.json" --output "$S/verification.json" > "$S/verification.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 timeout 120s "$P" -B "$S/render_report.py" --output "$T/test_report_2026-11-07_transport_estimator.md" > "$S/render_report.log" 2>&1
```''')
    put(f'Executed acceptance verifier: **{v["passed"]} PASS, {v["failed"]} FAIL**, CPython {v["python"].split()[0]}. Expected/actual: reproduce G 27/23 complete groups and rail transport totals (error below 1e−9 ms); E t016 26 groups with distinct b8/b16 buckets and E t040 27 b24 groups; logged native capture grid and b24 interpolation endpoints independently reproduced; five profiled P1 sequence replays per case in pass 2; one profiled control replay per call site; 85/3/88/272 sample counts; raw original row medians reproduced independently by the existing reducer under Python 3.12; loader/current CSV price equivalence; numerical closures ≤0.01 ms/step; analysis-source hashes unchanged, compact evidence below 50 MB, and all pre-existing task files retained. The one FAIL is the initial progress.md snapshot hash, described separately below. Each check and actual value is in `verification.json`. The verifier’s PASS is arithmetic/integrity only, not scientific admission or calibration.')
    put('Trace extraction: both commands exit 0, 16 rank files per window, 29 extracted forward records per rank. Comparison/control/extension commands exit 0; the report renderer exits 0 with the report path and byte count recorded in render_report.log. Existing non-monotone-curve warnings are retained in the loader logs; no curve or price was changed to remove them. Initial exploration found no `python` on PATH and an incorrect guessed backend filename; explicit designated interpreters and the actual filename resolved those read-only queries. No failed query is counted as a check. The first complete comparison was refined when P1 control timelines and its into-output API were inspected; these new-file-only corrections preserve the source acquisitions.')
    put('One intermediate rerun recorded **577 PASS / 1 inventory FAIL** because `codex_implement_cleanup_inventory.md` appeared after the initial snapshot (mtime 2026-11-07 13:56:28 HKT, 5668 bytes). That file is an unrelated cleanup assignment and was neither created nor edited by this executor. Its writer is not independently identified. The failed receipt/log are preserved as `verification_inventory_fail.json/.log`. The verifier now records concurrent task additions as observations while still checking original input hashes and retention of all pre-existing task files; it does not delete, adopt or silently add an unrelated document to the baseline. The later final rerun has no arithmetic or actual analysis-input failure; it does have the separate progress.md snapshot failure described next.')
    for receipt in v.get('concurrent_task_additions',[]):
        put(f"Concurrent addition observed and left untouched: `{receipt['path']}`, SHA-256 `{receipt['sha256']}`.")
    put('The final verifier records **FAIL** for `preserved:progress.md`: its bytes changed concurrently at 2026-11-07 13:56:49 HKT. The current Modification History row and lines 5081–5086 describe the unrelated queued cleanup task. This executor neither wrote nor reverted that record. The file’s writer is not independently identified; the content and timestamps support the inference of a concurrent lead update. This is a shared-task-record snapshot mismatch, not a numerical or analysis-input failure. Original `requirements.md`, `plan.md`, previous reports, source/profile files, frozen inputs and every actual input in comparison.json retain their captured hashes. Claude should audit the concurrent progress/cleanup edits when accepting the scope receipt; the executor cannot restore a task record within its write authorization.')
    for check in v['checks']:
        if check['status']=='FAIL':
            put(f"Final failed check `{check['name']}`: `{check['actual']}`.")
    put('Full simulator/fidelity/50-scenario runtime tests, G/E calibration reruns, native GPU checks and recollection are **NOT_RUN** and outside this diagnostic assignment. Prior A1–A7 admissions, cloud manifests and ge10 baselines are **inspected retained evidence**, not rerun checks. E raw files were read in place; the existing reader regenerated compact exports only in private scratch. Frozen worktrees and large raw files were not copied or modified.')
    put('\nRaw source locators below use 1-based JSONL lines. O4/O2 denote the original DP4/DP2 directories, P4/P2 the P1 DP4/DP2 directories. The current CSV files are read-only snapshots under `step5-d31-13-payload/data/profiling/network/h200_dgx/step5_tp8_dp{4,2}/summary.csv`. Every selected current CSV line, JSONL row, scenario, pass, payload and group-rank list is retained in the JSON evidence.')
    for tag,path in [('O4',x['original']['dp4']['16']['source']),('O2',x['original']['dp2']['16']['source']),('P4',x['p1_controls']['dp4']['16']['source']),('P2',x['p1_controls']['dp2']['16']['source'])]:
        put(f"{tag}: `{path}`.")
    put('\n| Source/width | Collective | measurements.jsonl lines | kernels.jsonl duration lines (P1 only) |')
    put('| --- | --- | --- | --- |')
    for source,prefix in [('original','O'),('p1_controls','P')]:
        for dp,widths in x[source].items():
            for width,record in widths.items():
                for key in LABELS:
                    rows=record['calls'].get(key,{}).get('source_rows',[])
                    refs=', '.join(str(r['jsonl_line']) for r in rows) or 'none at this width'
                    timed='unavailable: identities only'
                    if source=='p1_controls':
                        timed=', '.join(str(c['kernel_jsonl_line']) for c in y['controls'][dp][width][key]['pooled_call_sites'])
                    put(f"| {prefix}{dp[-1]} b{width} | {LABELS[key]} | {refs} | {timed} |")
    put('Sequence native/P1 locators: native complete groups and decoded loads are in `comparison.json:native.*.width_buckets.*.replica_rows`; P1 `sequence_profiled.jsonl` line numbers, replay and pass are in `comparison.json:p1_sequence.*.cases.*.replica_rows`. The raw P1 control timeline field is `per_rank_timeline` with start_us/end_us and no graph-node/correlation ID; the original profiling field is `per_rank_events` containing strings. These inspected schema differences supply the non-identifiability evidence. Neither schema is inferred solely from current source.')
    put('\n## 9. Changes, observations, remaining decisions and review handoff')
    put('New files under S: `compare_transport.py` (native/P1 common estimator, original/control event statistics and existing loader prices); `extend_e_window.py` (additional E t040 b24 and explicit current interpolation/native capture receipt); `control_kernels.py` (retained P1 control timelines, provisional TP correspondence, four-part bridge and already-contained residual subset); `verify_comparison.py` (independent existing-reducer reproduction, input integrity, sample and signed closure checks); `render_report.py` (this report from JSON). Outputs: `comparison.json`, `p1_control_kernels.json`, `verification.json`, `scope_before.json`, retained `verification_inventory_fail.json` and eight logs: `comparison.log`, `control_kernels.log`, `extend_e_window.log`, `extract_e_t016.log`, `extract_e_t040.log`, `verification.log`, `verification_inventory_fail.log`, `render_report.log`. This report is the only new task-directory document written by this executor. No existing follow-up script needed a parameter or was edited. This executor made no edits to requirements/plan/progress, previous reports/reviews, the position-routing task, `.pi/`, `.cortexkit/`, attention census, source/profiles or frozen worktrees. The shared progress record changed concurrently, with its snapshot FAIL retained. `scope_before.json` captures the preserved hashes and task-file inventory; no Git commit or task-record update was performed.')
    put('**Observations:** original durations are absent; P1 control durations exist; P1 control TP kernels overlap; event prices and profiled control kernels differ materially; P1 sequence/native transport can be compared using the same kernel reducer; G and E retain signed, opposite collective effects; E t040 is b24 and the original price is interpolated. **Inferences not established:** whether original timing-boundary/amortization explains its price gaps; whether profiling or actual replay context causes P1 control/sequence differences; whether native real compute changes communication transport; whether buffer/configuration differences have a deterministic effect.')
    put('Existing-data review can further inspect native effective runtime/buffer receipts and the P1 control graph’s call dependencies. Missing original profiled duration/correlation receipts and unprofiled compute-separated per-call controls cannot be reconstructed from event averages. To resolve causality, Claude should propose a paired repeated control/sequence/native-context measurement with explicit call correspondence, payload/buffer/runtime receipts, profiler perturbation checks and DP2/DP4 replication. **Any GPU run or recollection needs YC approval.** Any resulting profile/price change or new modeling term needs YC’s separate decision. Hardware/cluster instability residuals remain unmodeled even if further RCA explains them.')
    put('Claude should inspect the common reducer and matched TP exclusion, the capture-width/load choice (especially E b24 interpolation), the P1 API adapter and same-buffer limitation, original vs P1 raw schema, overlapping TP control chronology, all signed source/estimator/context/remaining rows and the exact category labels. Rerun the bounded verification/render commands; recreate E compact exports with the recorded reader only if scratch is unavailable. The scientific parts left unresolved are part of the delivered evidence finding, not a silent assignment omission. Claude must review the concurrent task-record drift as well as the scientific findings. Final acceptance remains with Claude.')
    # Keep Markdown table rows adjacent while separating prose paragraphs.
    rendered=[]
    previous_table=False
    for text in lines:
        text=text.strip('\n')
        if rendered:
            rendered.append('\n' if text.startswith('|') and previous_table else '\n\n')
        rendered.append(text)
        previous_table=bool(text) and text.splitlines()[-1].startswith('|')
    args.output.write_text(''.join(rendered)+'\n')
    print(f'wrote {args.output}; {args.output.stat().st_size} bytes')


def benchmark_table(put,x,y,dp,width):
    windows = [('t036', 't036'), ('t048', 't048')] if dp == 'dp4' else [('e_t016' if width in ('8','16') else 'e_t040', 'E')]
    def differences(key, central):
        if central is None:
            return ' | '.join('N/A' for _ in windows)
        return ' | '.join(f"{(x['native'][w]['width_buckets'][width]['calls'][key]['kernel_shortest_peer']['mean_us']-central)*COUNTS[key]/1000:+.6f}" for w,_ in windows)
    def row(label,key,source,statistics,coverage,central):
        put(f"| {label} | {source} | {statistics} | {coverage} | {differences(key,central)} |")
    put('\nBenchmark statistics at the same payload (mean / median [p10,p90]; n). Signed differences are native common-kernel mean minus the source central value, scaled by calls/1000. Event-source differences mix timing bases and are shown for the explicit bridge; only kernel rows apply the common estimator. Event central values use the retained hierarchical row-median price, not the displayed pooled sample mean:')
    extra=' | '.join(f'Native {label} − source ms/step' for _,label in windows)
    put(f'\n| Collective | Source/statistic | Statistics µs | Independent coverage | {extra} |')
    put('| --- | --- | --- | --- |' + ' --- |'*len(windows))
    for key,label in LABELS.items():
        price=x['prices'][dp][width][key]
        if 'interpolation' in price:
            a=price['interpolation']['lower'];b=price['interpolation']['upper']
            row(label,key,'Current C0 interpolation endpoints',f"b16 {stat(a['row_medians'])}; b32 {stat(b['row_medians'])}; price {price['price_us']:.6f}",'No b24 row',price['price_us'])
        else:
            row(label,key,'Current C0 source-row medians',f"{stat(price['row_medians'])}; price {price['price_us']:.6f}",f"{len(price['source_rows'])} rows",price['price_us'])
        original=x['original'][dp][width]['calls'].get(key,{})
        row(label,key,'Original event min(group,repeat), 5-call average',stat(original.get('event_shortest_group_repeat')),'3 passes × 30 repeats when rows exist; kernels unavailable',original.get('hierarchical_price_us'))
        c=x['p1_controls'][dp][width]['calls'][key]
        row(label,key,'P1 control event min(group,repeat), 5-call average',f"{stat(c['event_shortest_group_repeat'])}; row-median price {c['hierarchical_price_us']:.6f}",'3 passes × 30 repeats',c['hierarchical_price_us'])
        p=y['controls'][dp][width][key]['matched_sequence_issue']
        row(label,key,f"P1 five-call control common kernel{' †' if key=='tp_all_reduce' else ''}",stat(p['kernel_shortest_peer']),f"One profile; {p['rank_durations_count']} rank-kernels; matched issue {p['call']}",p['kernel_shortest_peer']['mean_us'])
        seq=x['p1_sequence'][dp]['cases'][f'graph_decode_b{width}']['calls'][key]['kernel_shortest_peer']
        row(label,key,'P1 decode-sequence common kernel',stat(seq),f"Five profiles in pass 2; 8 rails or {int(dp[-1])} TP groups",seq['mean_us'])
    put('P1 TP control pooled call-site values (each site is one separate profile; † means chronological peer correspondence remains provisional). The bridge uses embedding event/kernel values, because the sequence reuses that issue; the event row above pools matching sites:')
    put('\n| TP control call site | Common kernel statistics † |')
    put('| --- | --- |')
    for c in y['controls'][dp][width]['tp_all_reduce']['pooled_call_sites']:
        put(f"| {c['call']} | {stat(c['kernel_shortest_peer'])} |")


if __name__=='__main__':
    main()
