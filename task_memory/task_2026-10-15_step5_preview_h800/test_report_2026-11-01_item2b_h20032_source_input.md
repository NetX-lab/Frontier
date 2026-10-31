# D31 H20032 paired-source input design and feasibility

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Accept the exact input replacement design after ordinary review; defer the unsupported observation without changing qualification. |

## Result

The exact H20032 compatible-input target is documented and independently reviewed. It remains a missing input, with no constructor repair or newly admitted timing. The target is PREFILL / KERNEL_ONLY / layer88-90 / gathered width2, source physical1/live0 and standalone_legacy. FP32 `moe_gating_linear` and `moe_gating_routing_topk` must come from a qualified source frame. A new complete source/gathered native cohort must replace the selected incomplete cohort, because retaining the old one still fails construction and two complete gathered bindings at this width are ambiguous. Preserve all historical data and unaffected cohorts.

The retained diagnosis attributes the source absence to original gating CV12.3261% and9.0872%, both exceeding5%; top-k alone passed but was excluded with its whole frame. No raw data or model was reread for this design. Precise partition localization is inferred from saved metadata and constructor order, since failure locals were not captured.

## Checks and evidence

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Ordinary Codex design review | Exact source identity, full native pairing, unchanged CV/whole-frame rules and honest diagnostic rationale | Epicurus accepts cohort replacement; two P2 documentation findings | PASS after corrections |
| F001 exact operator name | Existing `moe_gating_routing_topk` identity | Wrong shorter name replaced; no alias/registry edit | PASS |
| F002 evidence attribution | Router findings distinguished from linear-operator analogy | Router retains late single-kernel outliers; missing eviction/launch/concurrent timestamps explicit | PASS |
| Complete all-context capture route | Executable capture with native profiler and sufficient association/precision | Local nsys absent; locked worker versions/coexistence unverified; inspected public docs do not establish the required complete activity coverage | UNVERIFIED; diagnostic DEFER |
| Production source qualification | Fresh complete native cohort, within-run CV≤5%, paired-source/curve support | No new measurement or source input | NOT RUN / WITHHELD |
| Corrected H20064 runtime | Consume original session20575 actual result | At2026-10-31T22:30:42Z,120loads, process alive/one thread, no completed constructor or rejection | IN PROGRESS |

Design: `design_2026-11-01_item2b_h20032_source_input.md`. Exact raw review, source diagnosis/metadata, readiness and finding resolution are retained in `evidence/d31_scheduler_geometry_20261101_01/`: `review_h20032_source_supplement_design01.md`, `diagnose_h20032_paired_source01.md`, `h20032_paired_source_metadata01.json`, `h20032_design_readiness01.json`, `h20032_design_resolution01.json`.

Local inspection used standard-library Python3.10.6 (`python3`), exact-path `shutil.which("nsys")` and directory checks, plus `rg`/text reads. Two official NVIDIA pages were fetched through `curl --noproxy '*' --fail --silent --show-error --max-time 20 <URL> -o <path>`; both returned0. Exact URLs, files and SHA values are in readiness01. Public documentation describes capabilities, not the pinned worker's installation or usable permissions. Raw documentation stays under `/data/ycfeng/tmp/d31_scheduler_geometry_20261101_01/`; it is not copied into the repository.

Parent resolution checked the corrected operator identifier, explicit router-versus-linear distinction and exactly-one gathered binding in the maintained design. No second review, source change, test suite, initializer, fitting, support query, dataset audit, GPU submission or old diagnostic rerun followed. Existing scheduler checks79passed/1skip and77/77 fidelity belong to commit89eb7307 and are not new qualification for this input plan.

## Disposition and next action

The proposed foreign-context observation is deferred. It does not justify a profiler infrastructure project, a weaker substitute observable, unchanged retries or a qualification threshold change. The original H20064 CUDA_EVENT conditional design concerns another exact input and remains separate. Preserve the H20032 source gap until a cause-supported compatible measurement method exists.

Consume the existing corrected H20064 Frontier runtime, then act on its reached query rejection or complete result. Compatible inputs and full actual position coverage still precede routing review and cleanG/E. G remainsw01_q2,8/14 at10%; E14/14,max5.36%,exploratory. D31.10 forbids per-step prediction tables throughout.
