# D31.11b numerical admission and clean604 cache confirmation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Confirm candidate numerical admission; verify four exact KO keys and all receipt partitions; correct the runtime-reuse claim for changed input-path configuration. |

Task ID: `D31.11b-admission-cache-confirm02`. Analyzer: `custom/gpt-6.1-sol-sys-ptu`. CPU, no-fit, read-only verification; writes are limited to the assigned scratch and this isolated evidence directory.

## Decisions

1. **Numerical admission: CONFIRM**, for the four selected Cause-B KERNEL_ONLY datasets/models as candidate measurement inputs. This does not admit a routing switch or clean G/E.
   - The decided R2 policy is unchanged: CV = exact std / mean ≤ 0.05, or one kernel with median < 0.010 ms and exact std ≤ 0.001 ms (`requirements.md:110–117`). All 781 newly admitted raw operator observations satisfy the second branch with 20 samples. Independently reread counts: 712 train / 69 heldout; selected exports contain 567 new train observations in 561 physical cells and 55 new heldout observations. Training std max is 0.548575 µs; median max is 9.120 µs.
   - All four clean604 `load_case` calls pass: 7 + 63 + 7 + 49 partitions, 2,058 heldout observations, zero pairing errors, training/heldout ID overlap or promotion. The current loader requires `quality_policy` (`tests/integration/step5_pd/moe_qualified_models.py:153–204`); use these rebuild receipts, not older qualified names lacking that field. Retained exports have 36 / 12,456 / 72 / 11,808 physical cells. The retained missing-key receipt records 19/19 Cause-B keys restored, Cause-A 0/10 changed; these are measured-input key checks, not global actual-position coverage.
   - Independent saved-row arithmetic confirms maximum relative errors H32P 1.515823%, H32D 4.470881%, H64P 2.596544%, H64D 9.090909%, with zero count mismatches. H64D's increased maximum (previous 7.347796%) is explicit: quantize actual 2.112 µs, prediction 2.304 µs, absolute error 0.192 µs. Do not change a threshold or conceal this witness.
2. **Exact B cache reuse under clean604: CONFIRM WITH CHANGES.** The code transition is inert for KO, and the four actual sampled keys match saved B artifacts exactly **under the B fit's original hash-relevant configuration**. Reject an unconditional promise of exact reuse under a new combined-input configuration.
   - `step5_moe_pricing.py:17–30` returns median and unchanged frame/facts with `{}` for KO. `step5.py:550–580` preserves KO feature/native/role identity. All four samples independently reproduce the canonical full measurement identity, selected-layer identity, selected frame, features, target, duration/count filenames and persisted companion markers. Eight inspected pkl SHA values are unchanged. The existing marker validator passes (`prediction_model_registry.py:756–767`).
   - **Concrete configuration counterexample:** `_get_hash_relevant_config` includes both `moe_input_file` and `moe_kernel_only_input_file` (`prediction_model_registry.py:72–82,128–166`). B uses `options05/predictor_options_h200_{32,64}_host.json`; existing `d31_input_integration_20261031_01/<case>/predictor_options02.json:8–9` changes those two paths. Holding the selected frame/identity fixed, all four duration hashes change. This is a configuration miss, not a clean604 KO pricing change.
   - The earlier 93 paired hash hits were rebuilt-analysis seed loads, not 93 prior-qualified byte copies. The 33 paired new fits were H64D rebuild fits, not clean604 transition fits. Duration hits were reserialized after support/count pairing; count hits preserved seed bytes. The report's 674 unchanged seed SHA values describe origins. Those distinctions remain required (`test_report_2026-11-01_d31_11b_rebuild.md:75–86`, `recovery01/cache_verification03.json`).

## Actual key results

All samples are source-local `moe_gating_linear`, group `88-90`, feature `num_tokens`, target `time_stats.moe_gating_linear.median`. The count hash also includes the existing `fit_rows=active_launches` marker.

| Family | Width | Rows | B duration hash = clean604 | Count hash = clean604 | Same frame with prior normal-init options02 |
| --- | ---: | ---: | --- | --- | --- |
| H20032 PREFILL | 2 | 2 | `54b8f54d` | `47257137` | `4680de73`, miss |
| H20032 DECODE | 2 | 24 | `4d3b7f4f` | `8585db76` | `bf6aab29`, miss |
| H20064 PREFILL | 4 | 4 | `13d21183` | `99fb5b17` | `be6307b8`, miss |
| H20064 DECODE | 64 | 136 | `58a20668` | `3df536c5` | `afb28c95`, miss |

The exact receipt, shard, options, duration/count pkl paths and SHA values are in `result02.json`. Shard row indices were restored from the export receipt's retained cell sequence because `df.to_json()` participates in the key; no whole raw CSV was hydrated. Shard index reconstruction follows the inspected exporters' retained order (`export_qualified_frames01.py:65–86`, `export_assembly.py:64–91`).

## Smallest complete next action for the primary

1. Amend the seam note's section 3/5/7: code compatibility is confirmed; exact runtime reuse also requires identical hash configuration and selected-frame content. Preserve the corrections already assigned to the primary: clean604 worktree rather than dirty main; actual-position Frontier execution is CPU, not a GPU submission. Eight-digit hashes are expected distinct, never mathematically collision-free.
2. Freeze the actual combined A/B runtime command, predictor options and selected inputs before claiming a warm hit. Compare expected KO keys against the saved selected B names under that exact configuration. A new MoE path changes KO keys even when only the CUDA_EVENT input changes. Do not relabel a hash, mutate protected origins, overwrite old merged inputs, or add a compatibility mechanism to force a hit.
3. Reuse only actually matching B files through the existing normal-init cache mechanism; if the intended configuration moves keys, copies are seeds that miss and normal init fits them. Record this as an expected configuration refit rather than promising `seeded_KO_refit=0` for the old B names. This session did not authorize or execute such fits. Fresh clean604 Cause-A CE caches must be separately numerically admitted; no fb55acce Cause-A CE pkl may seed current prices.
4. After normal initialization, actual-position coverage must independently resolve the 19 B and 10 A keys plus every reached group. Then analyzer routing confirmation precedes clean G/E. None of those later gates is closed here.

## Verification and limits

- Worktree: `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify`, HEAD `604385e0447c5d8bbe177ca941439f8b5b8b9a93`; empty Git status before/after. Collective-sim pin `3dac53c544e546574cb6e8078cd14053d0916113`.
- Environment: Python 3.10.6; numpy 2.2.6, pandas 2.3.3, scipy 1.15.3, sklearn 1.7.2. `-B`, single-thread OMP/OpenBLAS/MKL/NumExpr, 30 GiB address-space limit, 60 s key-check deadline.
- Exact command: `bash /data/ycfeng/tmp/d31_11b_admission_cache_confirm_20261101_01/run03.sh`, from the worktree above. Expected exact keys/markers, all `load_case` guards, no fit/write; actual PASS, exit 0, 7.480 s, peak RSS 363,260 KiB. Four selected shards only, zero raw CSV hydration, estimator creation 0, fits 0, cache writes 0.
- Additional command: `timeout 30s env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp/d31_11b_admission_cache_confirm_20261101_01 /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_11b_admission_cache_confirm_20261101_01/verify_heldout03.py` under `ulimit -v 31457280`. Expected reconciliation of 2,058 saved rows/counts and 19/0 key receipt; actual PASS, exit 0, 0.057 s; see `numerical_check03.json`.
- Preserved environment failures: system scope `systemd-run --scope -p MemoryMax=30G` returned exit 1, `Interactive authentication required`, before Python ran. The user-scope availability probe `systemd-run --user --scope -p MemoryMax=30G /usr/bin/true` returned exit 1, `Failed to connect to bus: No such file or directory`. No more scope retries; the small-shard run used the enforced address-space cap. Cgroup enforcement is unavailable, not claimed verified.
- An archive-stage row-count assertion expected 132 for the H64D sample, but the already saved verifier result reports 136. The table was corrected to 136; no dataset/cache check was rerun. The failed archive attempt had copied all 15 files but had not yet written its index; final indexing verifies those existing copies rather than overwriting them.
- The current loader and marker validation were executed; normal `_fit_single_model` / manager initialization were not. Four actual partitions were rehashed, not all 126. Raw-stat/SHA verification and all-pair cache preservation are prior retained B evidence, not repeated observations here. No GPU/platform/cloud/SSH action, workload/support/runtime wave, production/test edit, commit or publication occurred.

**Still UNVERIFIED:** exact combined-config runtime warm loads, global actual-position coverage, Cause-A numerical admission, routing switch, clean G/E and E2E acceptance.
