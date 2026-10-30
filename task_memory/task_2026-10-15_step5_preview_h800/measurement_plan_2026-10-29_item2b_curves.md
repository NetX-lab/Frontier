# D31 Item2b A3/D: first finite H200 operator measurement stage

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-30 | Mark the original stage04 execution as terminal and finite evaluation complete; retain its recipe as history and continue actual input coverage. |
| 2026-10-29 | Record the sole stage04 submission and resume exact-job collection; no source or measurement change. |
| 2026-10-29 | Verified fresh_03 from16d83e79 and sole Pi job exp-1030-040958-272607; actual results pending. |
| 2026-10-29 | Original _02 failed before timing at EP32 constructor; recover source on CPU before a fresh _03 stage. |
| 2026-10-29 | Record actual frozen _02 stage and sole queued job; preserve the original recipe below. |
| 2026-10-29 | Initial draft from inspected source, approved design, and existing profile examples. Limit the first submission to one DECODE TP8/DP4/EP32 package; retain the larger grid only as later coverage. |

## Current continuation — 2026-10-30

Stage04 is terminal and fully collected: `exp-1030-042456-955638` Succeeded at2026-10-29T20:50:12Z, container/launcher/Pi exited0;2,304 physical cells and10/10 cloud/local files verified. Finite numerical evaluation is complete with seven KERNEL_ONLY partitions and336/336 supported held-out queries. This task has no active GPU job. The original H20032/H20064 source02 inventories are running and one collector will enumerate actual support gaps; required supplements use a new stage after those tuples are available. No price or routing switch is admitted. Reports: `test_report_2026-10-30_item2b_native_curves.md` and `test_report_2026-10-30_item2b_source_support.md`.

Everything below preserves the first finite package's historical recipe and earlier execution records; do not rebuild or resubmit it.

## Execution update — 2026-10-29 UTC (historical)

Stage04 was submitted once through Pi as `exp-1030-042456-955638` (platform creation 2026-10-29T20:24:57Z). It uses 1 H200, non-preemptible, step_main, 8 CPUs and32000Mi; launcher3425084 and Pi56087 remain active. Collect this exact job without rebuilding or resubmitting. Source16d83e79 and both input JSONs remain frozen.
Stages `_02` and `_03` are fully collected failures (zero persisted rows). CPU image dependency repair and stage04 verification are complete; see test_report_2026-10-29_item2b_env.md. Recipe and admission criteria below remain unchanged.
The following `_02` paragraph preserves the original failure context.

The parent froze this recipe at clean source `a0833acf` in
`/data/ycfeng/Frontier/.worktrees/step5-d31-curves-a0833ac`, built and verified
`/data/ycfeng/tmp/step5_item2b_curves_20261029_02/stage`, and submitted once through
Pi as `exp-1030-033947-735249`. All four CLI dry runs pass (2,304 cells).
The job failed before its first timing row because MoEWrapper retained an EP16-only guard. Terminal artifacts and8/8 RCA reads are collected;0/2304 rows. CPU constructor repair and review precede a new `_03` stage; the recipe and admission criteria below remain unchanged. Actual run/output suffix is
`_02`, superseding the draft `_01` paths below. Build uses runtime Python3.10;
verification uses oneshot Python3.12 for the bundled offline dependencies.
See `test_report_2026-10-29_item2b_curves_stage.md` for commands and evidence.
The remaining sections preserve the drafted input recipe and coverage limits.

## Status and boundary

**Draft for the parent to implement and freeze after the source commit. No package has been staged or submitted by this document task.** The runtime review is closed. This draft adds no core API, measurement, coefficient, test run, qualification campaign, or runner change.

The governing contract is `design_2026-10-29_item2b.md:200–418`, with focused package composition allowed at lines 465–474; D31.5 and D31.10 remain in force. This is a first operator measurement stage, not canonical workload coverage or permission to switch the runner. CPU input construction and work counts are planning evidence, not GPU latency acceptance.

## First submission: exactly one topology and role

| Field | First-stage value |
| --- | --- |
| Measurement role / device | DECODE / H200 |
| Serving geometry represented | Attention TP8, DP4, MoE TP1, EP32, PP1 |
| Source physical widths / gathered width | `(16,16,16,16)` / `64`, for every input |
| Source ordering / gating context | Contiguous source lanes `0,1,2,3`; `standalone_legacy` |
| Routing / coverage | `position_cyclic` / explicit `operator_curves` on every input |
| Layer groups | `3–87` FP8, representative layer 3; `88–90` BF16, representative layer 88 |
| Experts / top-k | 352 / 8; 11 local experts per EP rank |
| Measurement families | `cuda_event` → `CUDA_EVENT`; `record_function` → `KERNEL_ONLY` |
| Actual allocation proposed | One isolated H200, 8 CPUs, 32 GiB host memory, `step_main`, non-preemptible |
| Package time limit | 14,400 seconds, inherited from the existing H200 plan; a cap, not a completion estimate |
| Producer commands | Four MoE invocations: training and held-out, each with both methods |
| Excluded from first package | Linear, attention, collectives, serving/E2E runs, and all other widths/topologies/roles |

The single-GPU producer represents every source and EP owner sequentially. It does not execute a distributed 32-GPU serving topology or measure communication. The existing CLI accepts exactly EP `[32]`, MoE TP `[1]`, and four explicit source frames for this topology; it must not receive `[16,32]`.

## Exact input recipe

Let **A = 6160** and **B = 6161**. Every live request has `query_len=1`; its context is A or B. Every source has 16 physical rows. Live entries occupy its prefix and padding occupies its suffix, as implemented by `source_frame_tensors`. An empty source has empty query/context arrays, not a live token at logical position zero.

Training contains **12 inputs**:

| Input ID suffix | Live rows per source | Context construction | Purpose |
| --- | --- | --- | --- |
| `vertex_a` | `(16,16,16,16)` | Every request at A | First measured candidate vertex |
| `vertex_b` | `(16,16,16,16)` | Every request at B | Second measured candidate vertex |
| `pair_08`, `pair_10` through `pair_15` | `(n,n,n,n)` | Every request at A | Seven exact source-local pairs |
| `pair_09_mixed` | `(9,9,9,9)` | A counts `(5,4,5,4)`; remaining requests at B | Exact pair 9 and a mixed interior training observation |
| `pair_01_empty_sources` | `(1,0,0,0)` | Source 0 has one request at A | Exact pair 1; empty sources in an otherwise active forward |
| `all_dummy` | `(0,0,0,0)` | No live requests | Separate exact all-dummy duration/count evidence |

This yields the exact source-local pair set **`(16,0)`, `(16,1)`, and `(16,n)` for every n in `8…16`**, under the selected gathered-width/native binding. Pair 16 is supplied by both vertices. Empty-local expert observations are produced while other experts have work; `all_dummy` remains a distinct exact lookup kind. Neither price may be inferred from a zero-count hull vertex.

Held-out contains **four inputs**, never included in training paths or support construction:

| Input ID suffix | Live rows per source | A counts per source; remaining rows at B | Order |
| --- | --- | --- | --- |
| `h09_order` | `(9,9,9,9)` | `(8,7,6,5)` | Deterministic shuffled query order |
| `h09_lane` | `(9,9,9,9)` | `(6,5,8,7)` | Permute complete sources from `h09_order`, then reverse each source's query order |
| `h16_order` | `(16,16,16,16)` | `(13,11,9,7)` | Deterministic shuffled query order |
| `h16_lane` | `(16,16,16,16)` | `(7,13,11,9)` | Permute complete sources from `h16_order`, then reverse each source's query order |

Each held-out pair preserves the global A/B counts while changing source allocation and token order. The 9-live pair has 26 A / 10 B requests; the 16-live pair has 40 A / 24 B requests. Their source-local physical/live pairs were measured in training. Their mixed counts are candidate interior queries between the two residue vertices and observed empty count vectors; admission must still use the actual retained native partition and only admitted observations.

The complete, deterministic construction below uses existing input classes. It is a recipe for the parent, **not a script executed during draft preparation**. It writes only two JSON input artifacts outside the source checkout.

```python
import json
import os
import random
from pathlib import Path

from frontier.profiling.moe.inputs import (
    MoERoutingProfileInput,
    MoESourceFrame,
    SCHEMA_VERSION,
)

root = Path(os.environ["ITEM2B_ROOT"]) / "inputs"
root.mkdir(parents=True, exist_ok=True)

def contexts(live, a_counts):
    return [[6160] * a + [6161] * (n - a)
            for n, a in zip(live, a_counts)]

def record(label, per_source):
    assert len(per_source) == 4
    assert all(len(values) <= 16 for values in per_source)
    frames = tuple(
        MoESourceFrame(
            source_lane_id=lane,
            query_lens=(1,) * len(values),
            context_lens=tuple(values),
            physical_rows=16,
            gating_runtime_context="standalone_legacy",
        )
        for lane, values in enumerate(per_source)
    )
    return MoERoutingProfileInput(
        moe_input_id="item2b_decode_dp4_" + label,
        source_frames=frames,
        gathered_physical_rows=64,
        moe_prediction_coverage="operator_curves",
    ).to_json()

train = [
    record("vertex_a", contexts([16] * 4, [16] * 4)),
    record("vertex_b", contexts([16] * 4, [0] * 4)),
]
for n in range(8, 16):
    a_counts = [5, 4, 5, 4] if n == 9 else [n] * 4
    label = "pair_09_mixed" if n == 9 else f"pair_{n:02d}"
    train.append(record(label, contexts([n] * 4, a_counts)))
train.append(record("pair_01_empty_sources", [[6160], [], [], []]))
train.append(record("all_dummy", [[], [], [], []]))

heldout = []
for n, a_counts, permutation in (
    (9, [8, 7, 6, 5], [2, 3, 0, 1]),
    (16, [13, 11, 9, 7], [3, 0, 1, 2]),
):
    sources = contexts([n] * 4, a_counts)
    for lane, values in enumerate(sources):
        random.Random(1000 + 10 * n + lane).shuffle(values)
    heldout.append(record(f"h{n:02d}_order", sources))
    variant = [list(reversed(sources[lane])) for lane in permutation]
    heldout.append(record(f"h{n:02d}_lane", variant))

assert len(train) == 12 and len(heldout) == 4
for split, records in (("train", train), ("heldout", heldout)):
    payload = {
        "schema_version": SCHEMA_VERSION,
        "routing_runtime_path": "position_cyclic",
        "inputs": records,
    }
    path = root / f"decode_dp4_{split}.json"
    with path.open("x") as stream:
        stream.write(json.dumps(payload, indent=2) + "\n")
```

These inputs fit the source interval constraints: at most 16 requests per source, each query length 1, context plus query at most 6162, below the existing 7168 limit. They use valid positive physical widths even for dummy sources. **The interface cannot express arbitrary interior padding holes**; this stage tests prefix-live/suffix-padding layouts only. With these two residues and contiguous EP ownership, active assignments reach experts 0–15 (EP owners 0 and 1). Other EP owners are measured as empty; no active-load coverage for them is claimed.

## Concrete source, image, receipts and dependencies

The following values were accumulated from existing artifacts; this draft performs no new source or platform inspection.

| Item | Concrete value |
| --- | --- |
| Reviewed candidate source commit | `27b6609f4722dbdf5489290cda69f7d5df9379d4` |
| Existing candidate checkout | `/data/ycfeng/Frontier/.worktrees/step5-d31-curves-runtime02-20261029` |
| Working document checkout | `/data/ycfeng/Frontier/.worktrees/step5-preview` |
| Model config, relative to source checkout | `data/config/models/stepfun-ai__Step-5-Preview.json` |
| Model config SHA-256 | `e535c5c9e6385e5c39d55daf346fc0b42dd93496bf5e540ea442168b2524bb63` |
| Native adapter key | `step5_position_cyclic` (the plan's `vllm_version` field) |
| Derived image | `hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee` |
| Base image | `a.z01.normandyfunc.com/docker-public/vllm/vllm-openai@sha256:69308454cff61240995e0a17b7baf62b84d1e5ac49afd224e718715adb6a7f20` |
| Installed native package | `/usr/local/lib/python3.12/dist-packages/vllm` |
| Local planning/staging Python | `/data/ycfeng/envs/oneshot-opd-py312/bin/python` |
| Existing offline dependency site | `/data/ycfeng/tmp/step5_attention_20261020/offline_site01` |
| Proposed local artifact/stage root | `/data/ycfeng/tmp/step5_item2b_curves_20261029_01` |
| Proposed generation / run ID | `item2b_curves_decode_dp4_20261029_01` |
| Proposed retained output | `/mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_curves_decode_dp4_20261029_01` |

Publication directory:

```text
/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-22_step5_position_routing/image_publication
```

Use these exact files below that directory:

| Plan field / purpose | File | Recorded SHA-256 |
| --- | --- | --- |
| `image_source_hashes`, 53 serving source pins | `installed_source_sha256.txt` | `22631c8a194b5f4e91442f82234b8d0ae7a5615eebf6013e9879a012576682a4` |
| `native_source_receipt`, full installed source inventory | `native_installed_sources.json` | `b99bc33b7e17f1256e970a93be5698544a2b52c11ab0683029b2c75e18f87a09` |
| `native_derivation_manifest` | `derivation_manifest.json` | `561c5a87518cd22b02e8ee47ec396860ad0af84548921874c8f3557e170c32ec` |
| Existing publication evidence | `publication_receipt.json` | `efda9dbaaeacb2899cc99b3ac9e9fea03a5c28d2b084efc2cd232b0bbd38430f` |

The parent must bind its final committed source, not silently label a different checkout as the candidate above. `profile_native_binding` requires `source.repository` to equal the checkout supplying the imported profiler, `source.commit` to equal its HEAD, and a completely clean `git status --porcelain`. `model_config_revision` must name a real commit containing the same config bytes. The candidate commit above can serve as that revision if unchanged; a later final commit may also be used with its actual bytes/hash. No uncommitted source may enter the staged package.

## Existing plan and staging route

Start from `frontier/profiling/step5/h200_profile_plan.json`. The parent creates one task-local plan at:

```text
/data/ycfeng/tmp/step5_item2b_curves_20261029_01/profile_plan.json
```

Use only the `h200_64` topology entry and the DECODE role. Preserve its TP8/DP4/EP32/PP1 geometry, device/resource fields, model, capture sizes and input limits. Keep `roles.DECODE.input_file` as `frontier/profiling/step5/h200_decode_inputs.json`; the descriptor validates that existing file, but this package executes no attention command. Set `linear_tokens=[16]` for descriptor compatibility only and `moe_tokens=[64]`; explicit routing inputs, not `moe_tokens`, determine the position cells.

Bind the existing fields explicitly:

```text
generation = item2b_curves_decode_dp4_20261029_01
vllm_version = step5_position_cyclic
source = {repository: <actual clean source checkout>, commit: <its full final HEAD>}
model_config_revision = <real config-bearing commit>
model_config_sha256 = <hash above, provided the config is unchanged>
native_reference = {image: <derived image above>, base_image: <base image above>,
                    routing_strategy: position_cyclic}
image_paths.installed_package = /usr/local/lib/python3.12/dist-packages/vllm
image_source_hashes = <publication directory>/installed_source_sha256.txt
native_source_receipt = <publication directory>/native_installed_sources.json
native_derivation_manifest = <publication directory>/derivation_manifest.json
roles.DECODE.moe_input_file = <local root>/inputs/decode_dp4_train.json
```

Replace inherited `coverage_limits` with this draft's finite scope and gaps; the old balanced/base-image/canonical coverage claims do not describe this package. Retain `admitted=False` in the described manifest.

The existing descriptor command, after the parent writes the plan and inputs, is:

```bash
export ITEM2B_REPO=/data/ycfeng/Frontier/.worktrees/step5-d31-curves-runtime02-20261029
export ITEM2B_ROOT=/data/ycfeng/tmp/step5_item2b_curves_20261029_01
export STEP5_POSITION_CYCLIC_IMAGE=hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee
export PYTHONPATH="$ITEM2B_REPO:$ITEM2B_REPO/tests/comparison/dp_placement_pp:$ITEM2B_REPO/tests/comparison/stage_admission_pp"
cd "$ITEM2B_REPO"
/data/ycfeng/envs/oneshot-opd-py312/bin/python -B -m frontier.profiling.step5.job \
  --stage "$ITEM2B_ROOT/stage" \
  --run-id item2b_curves_decode_dp4_20261029_01 \
  --p0-role DECODE --gpus 1 \
  --profile-plan "$ITEM2B_ROOT/profile_plan.json" --dry-run
```

This stock dry run describes extra linear/attention commands. **Do not remove `--dry-run` and submit the stock package.** Neither `describe_p0_profiles` nor `stage_p0_profiles` has a skip-attention flag. The approved focused composition, to be implemented by the parent using existing functions, is concrete:

1. Call `describe_p0_profiles(stage, run_id, role="DECODE", gpus=1, profile_plan=...)`; retain the native binding, source checks, resource description and worker preamble.
2. Keep its two `family="moe"` producer commands. Their existing arguments include `--num_tensor_parallel_workers 1`, `--expert_parallel_sizes 32`, `--device h200`, `--routing_runtime_path position_cyclic`, and the source/config revisions. Keep the existing group selection; do not force the FP8 and BF16 groups into one precision by relabeling rows.
3. Use four invocations with the following input/output substitutions. Give each invocation a distinct worker log at the output root. The two input files remain separate, with no concatenation into a training CSV.

| Invocation | `--routing_input_file` | `--output_dir`, relative to retained output root |
| --- | --- | --- |
| Training CUDA_EVENT | `profile_artifacts/moe_inputs.json` | `train/moe` |
| Training KERNEL_ONLY | `profile_artifacts/moe_inputs.json` | `train/moe` |
| Held-out CUDA_EVENT | `profile_artifacts/moe_inputs_heldout.json` | `heldout/moe` |
| Held-out KERNEL_ONLY | `profile_artifacts/moe_inputs_heldout.json` | `heldout/moe` |

4. Rebuild the worker command and `producer_commands` together; remove the unexecuted attention/linear expected-result fields. Preserve `FRONTIER_STEP5_PROFILE_MANIFEST`, `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=position_cyclic`, `VLLM_MOE_SKIP_PADDING=1`, `VLLM_USE_BREAKABLE_CUDAGRAPH=1`, and the existing `run_on_worker.sh` native-source preflight.
5. Use `describe_job` to describe that worker with the same one-GPU H200 resources. Call `stage_package` with `dependency_site=/data/ycfeng/tmp/step5_attention_20261020/offline_site01`. Reuse `stage_p0_profiles`'s payload list: the fixed workload, `vllm_replay.py`, `vllm_burst_driver.py`, source pins, installed receipt, derivation manifest, profile plan, and training input. Add only the held-out input as `profile_artifacts/moe_inputs_heldout.json`. Keep all staged Frontier/data/tests bytes equal to the committed source; let the existing staging owner hash the completed package.

This is task-local composition of existing commands and package owners, not a proposed core API or a new launcher. No submission or platform-control command is executed or requested here.

## Finite work and acceptance limits

For each method, the producer expands each input into `2 groups × (4 sources + 32 EP ranks) = 72` cells. Both methods execute every input.

| Split | Inputs | Source-local cells, both methods | Gathered expert cells, both methods | Total CSV cells |
| --- | ---: | ---: | ---: | ---: |
| Training | 12 | 192 | 1,536 | 1,728 |
| Held-out | 4 | 64 | 512 | 576 |
| **First stage total** | **16** | **256** | **2,048** | **2,304** |

At the inspected fixed loops, each cell has two warmups. CUDA_EVENT then makes 20 event observations and 20 traced count calls; KERNEL_ONLY makes 20 traced calls. Thus the four invocations contain **73,728 callable invocations**, including warmups, before native setup, materialization, tracer priming or JIT overhead. One source-local CSV cell can contain several applicable operator entries. These counts do not predict seconds, VRAM peaks, trace size or completion within the four-hour cap.

Gathered experts must be measured through `apply_prepared`; source routing and applicable preparation are charged separately. Preserve actual selected native class, precision, quantization/layout/padding/capacity/source receipts. Do not relabel old complete-`apply` or physical-point rows as these observations.

After collection, use only training outputs to build duration/count models and count domains. Admit observations only with positive finite duration, positive integral measured kernel counts, valid identity/scope, and within-run CV ≤5%. The inspected MoE CLI has no `--max_time_cv` admission flag: successful CSV production alone is insufficient. Active count constancy and empty-local/all-dummy partition rules still apply. A rejected vertex provides no support. Independent-second-median agreement remains diagnostic; no second campaign is included here.

For held-out queries, report actual and predicted per-operator duration and kernel count, absolute/relative errors, domain membership, exact versus non-exact reuse, and comparison of the two order/source-allocation pairs. Do not use held-out rows to repair the model during that evaluation. No per-operator latency error threshold has been newly invented in this draft; actual errors and any failed invariance must receive the existing admission decision before use.

## Remaining prerequisites and explicit gaps

- **Parent source/package freeze:** final fidelity and source commit are parent-owned. Bind the actual clean checkout, generate the two inputs and one native-bound plan, implement the focused four-command composition, and inspect its inert description before any later submission. This document has not produced that package.
- **Real measurements:** actual native selection and uniqueness, compatible source/gathered bindings, repeated timing stability, constant active counts, empty launch behavior, memory, trace volume, runtime and held-out accuracy remain unknown. A native branch/count conflict is an admission failure to diagnose, not permission to fit a desired count or latency.
- **Communication:** this single-GPU package measures no collective. Runtime use still needs the existing measured `allgather_reducescatter` payload/layout/topology/graph coverage, with source physical vector `(16,16,16,16)`, and existing routed/shared TP pricing. This draft does not verify those tables or authorize a runner switch.
- **First-stage gaps:** PREFILL, DP2/EP16, DECODE physical widths other than 16 per source, gathered widths other than 64, source live counts 2–7, other residues/long intervals, arbitrary interior padding holes, and active assignments outside the two-residue source family are not covered. Family labels do not certify new graph-mode or distributed execution behavior.
- **Later coverage only:** the previously accumulated eight-package grid is deferred: P/D × DP2/DP4 × training/held-out, PREFILL widths `(6128,1)` / `(6128,1,1,1)` with 53 training +16 held-out inputs per topology, and DECODE width 16 per source with 54 training +16 held-out inputs per topology. Its estimate is **30,024 MoE cells plus 24 linear rows**, about 960,768 MoE callable invocations. None of that larger grid is part of the first submission or claimed ready/admitted here. PREFILL 6144, multiple active PREFILL lanes and remaining canonical shapes are further gaps, not an inventory to complete in this draft.

The first stage can establish measured behavior for its explicit source inputs only. It makes no canonical coverage, G/E accuracy, GPU latency acceptance or runner-switch claim.
