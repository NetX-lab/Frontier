# Item 2b L2 linear stage verification — October 30, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-30 | Preserve the original package checks, actual dry runs and zero-submission Pi failure. |

## Result and limits

Both frozen L2 linear packages passed their original source and resource checks and four actual CPU dry runs. The two methods cover 44 planned CSV rows. No native timing row exists or is admitted. Pi exited before tools/GPU; the remaining blocker is HTTP400 invalid_grant for the current openai OAuth login.

Source is clean16d83e797ec6f8d6c2041f97455a94a1e8f3212e in `/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7`. Packages reuse reviewed L2 code and existing profile owners. No simulator source, profiling table, predictor option or routing policy changed. Retained77/77 and519/519 were not rerun; there is no new G/E calibration result.

## Inputs and planned outputs

| Role | Frozen stage | Actual source widths | Rows per method | Total planned |
| --- | --- | --- | --- | --- |
| PREFILL | `/data/ycfeng/tmp/d31_l2_linear_20261030_01/prefill/stage` | 1,6128 | 4 | 8 |
| DECODE | `/data/ycfeng/tmp/d31_l2_linear_20261030_01/decode/stage` | 1,2,4,8,16,24,32,40,48 | 18 | 36 |

Each package is one H200,replica1,eight CPUs,32000Mi,step_main,preemptible=false. Both use cuda_event/record_function and existing TP8 local operator plans with required replicated TP1 rows. No distributed collective, serving or whole-step command is included.

Widths come from completed H20032 source02:128 requests,917504 total/131072 output tokens,4992 forwards. This is balanced-schedule demand; H20064 and the later position-priced schedule remain separate requirements.

Pinned image: `hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee`. Existing routing source listing and53 serving pins are bound; CPU source binding does not establish the unexecuted GPU identity. Future cloud outputs:

- `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_l2_linear_prefill_20261030_01`
- `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_l2_linear_decode_20261030_01`

## Verification

| Check | Expectation | Actual | Status |
| --- | --- | --- | --- |
| Frozen source/resources | Correct source,image,mount and file set | Original7730 payload hashes per role pass; both manifest hashes still match | PASS |
| Actual producer dry runs | Plans,widths,methods and counts match | Four exit0 children;4/4/18/18 planned rows | PASS |
| Worker commands | Two linear producers per package with revisions | Original equality,shell syntax,workload checks pass | PASS |
| Actual GPU submission | Exact one-time task job | Both invocations exit1;0 tools/0 platform operations/no receipts | BLOCKED |
| Native samples/count/CV | Positive observations,valid counts,CV <=5% | Uncollected | PENDING |
| New G/E | Admitted inputs and clean comparison | Not run | PENDING |

Original scripts are `build_stage.py` and `verify_stage.py` under the scratch root. Exact copies,plans,logs and receipts are in evidence/d31_item2b_l2_linear_20261030. Original builder shell argv was not separately captured; complete producer child argv/environment are recorded below and in verification.json. No original dry run was repeated in this continuation.

CPU Python: `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`, Python3.10.6. Environment: PYTHONPATH=<stage>,PYTHONDONTWRITEBYTECODE=1,TMPDIR=/data/ycfeng/tmp,VLLM_TARGET_DEVICE=cpu,OMP/OpenBLAS/MKL threads1,FRONTIER_STEP5_PROFILE_MANIFEST=<stage>/manifest.json,VLLM_MOE_ROUTING_SIMULATION_STRATEGY=position_cyclic,VLLM_MOE_SKIP_PADDING=1. The unchanged offline_site targets worker Python3.12; its prior same-image check was reused.

## Original producer commands

```bash
cd /data/ycfeng/tmp/d31_l2_linear_20261030_01/prefill/stage
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m frontier.profiling.linear_op.main --disable_ray --num_gpus 1 --models stepfun-ai/Step-5-Preview --num_tokens_list 1 6128 --max_tokens 6128 --num_tensor_parallel_workers 8 --attn_tp 8 --ffn_tp 8 --moe_tp 1 --precision BF16 --profile_method cuda_event --device h200 --output_dir /mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_l2_linear_prefill_20261030_01/linear --yes --source_revision 16d83e797ec6f8d6c2041f97455a94a1e8f3212e --model_config_revision 16d83e797ec6f8d6c2041f97455a94a1e8f3212e --dry_run
```

```bash
cd /data/ycfeng/tmp/d31_l2_linear_20261030_01/prefill/stage
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m frontier.profiling.linear_op.main --disable_ray --num_gpus 1 --models stepfun-ai/Step-5-Preview --num_tokens_list 1 6128 --max_tokens 6128 --num_tensor_parallel_workers 8 --attn_tp 8 --ffn_tp 8 --moe_tp 1 --precision BF16 --profile_method record_function --device h200 --output_dir /mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_l2_linear_prefill_20261030_01/linear --yes --source_revision 16d83e797ec6f8d6c2041f97455a94a1e8f3212e --model_config_revision 16d83e797ec6f8d6c2041f97455a94a1e8f3212e --dry_run
```

```bash
cd /data/ycfeng/tmp/d31_l2_linear_20261030_01/decode/stage
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m frontier.profiling.linear_op.main --disable_ray --num_gpus 1 --models stepfun-ai/Step-5-Preview --num_tokens_list 1 2 4 8 16 24 32 40 48 --max_tokens 48 --num_tensor_parallel_workers 8 --attn_tp 8 --ffn_tp 8 --moe_tp 1 --precision BF16 --profile_method cuda_event --device h200 --output_dir /mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_l2_linear_decode_20261030_01/linear --yes --source_revision 16d83e797ec6f8d6c2041f97455a94a1e8f3212e --model_config_revision 16d83e797ec6f8d6c2041f97455a94a1e8f3212e --dry_run
```

```bash
cd /data/ycfeng/tmp/d31_l2_linear_20261030_01/decode/stage
/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B -m frontier.profiling.linear_op.main --disable_ray --num_gpus 1 --models stepfun-ai/Step-5-Preview --num_tokens_list 1 2 4 8 16 24 32 40 48 --max_tokens 48 --num_tensor_parallel_workers 8 --attn_tp 8 --ffn_tp 8 --moe_tp 1 --precision BF16 --profile_method record_function --device h200 --output_dir /mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_l2_linear_decode_20261030_01/linear --yes --source_revision 16d83e797ec6f8d6c2041f97455a94a1e8f3212e --model_config_revision 16d83e797ec6f8d6c2041f97455a94a1e8f3212e --dry_run
```

## Failed checks and Pi recovery

The original verifier referenced the removed oneshot-opd-py312 Python. The runtime Python3.10 verifier then completed all four children but compared ascending expected tokens with the CLI's descending order. Final verification collected the original outputs and checked actual plans; both failed logs and first CPU310 verifier remain retained.

Original Pi01a18c5e-dcbe-7424-aa7c-28e6ca3d74ab,tool37033 exited1 before any tool. Bounded public Node fetch reproduced UND_ERR_CONNECT_TIMEOUT with the original environment and HTTP403/TLS success through the same configured route with NODE_USE_ENV_PROXY=1. Same-session resume in tool4085 used only that process-local setting:

```bash
env NODE_USE_ENV_PROXY=1 /data/ycfeng/codex-home/npm-global/bin/pi --print \
  --session /data/ycfeng/tmp/d31_l2_linear_20261030_01/pi_sessions/2026-10-30T10-33-09-566Z_01a18c5e-dcbe-7424-aa7c-28e6ca3d74ab.jsonl \
  --session-dir /data/ycfeng/tmp/d31_l2_linear_20261030_01/pi_sessions \
  @/data/ycfeng/tmp/d31_l2_linear_20261030_01/pi_resume_proxy01.md \
  > /data/ycfeng/tmp/d31_l2_linear_20261030_01/pi_resume_proxy01.log 2>&1
```

Resume exited1 with HTTP400 invalid_grant,still0 tools/0 platform operations. Existing Pi and OCX OpenAI entries are expired. No credential values,raw stores,API environment or public cookies are archived; no shared configuration changed. Restore existing Pi openai login,then resume this same session with duplicate checks and the exact packages. Stop refresh retries.

Parent collection verified 23 retained file hashes, parsed 14 JSON records, checked six maintained documents and four checkpoint sections, and passed the task whitespace and clean-source checks. It used ulimit-v8388608/timeout60s and did not rerun fidelity. Receipt: evidence/d31_item2b_l2_linear_20261030/parent_collection_checks.json.

The first documentation-recorder creation failed with an unclosed triple-quoted string before creating a file or changing documents. A single quoted shell heredoc resolved that local writer error. No measurement or source check was repeated.

## Next acceptance

Pi collects exact job terminal/source/image/device identity,CSVs,metadata and logs. Admit actual samples only with positive durations,valid operator counts and within-run CV <=5%. New table generation and demand support precede cleanG/E. Keep cadence-off,B unchanged,queue2 and D31.10 operator-derived pricing.
