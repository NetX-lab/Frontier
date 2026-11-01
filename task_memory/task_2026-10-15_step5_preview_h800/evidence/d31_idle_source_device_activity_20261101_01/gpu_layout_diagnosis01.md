# Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Both full original build/verify commands now GREEN; no stager or source changes. Source/layout recovery is complete. |
| 2026-11-01 | Preserve two actual build failures; minimise the parent-gitlink verification error and choose a same-commit packaging layout without source edits. |

# Scope and observed failure

Both original package builds fail before manifest publication, verify and GPU submission. The actual caller is unchanged `stage_package` (`frontier/profiling/common/step5_job.py:54–55,90–97`): it copies every regular frontier file, including a physically initialized optional submodule, then reads each leaf with `git show <superproject-commit>:<path>`. Superproject commit604385e0 owns only gitlink3dac53c5, not the submodule leaves. Actual H20064 partial payload has8170 files/438 submodule leaves; no manifest and0 dryruns. Both original partial roots remain preserved and cannot be submitted.

Fast minimal RED executes the exact line95 subprocess call for one copied leaf:

```bash
git -C /data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify show 604385e0447c5d8bbe177ca941439f8b5b8b9a93:frontier/cc_backend/backends/collective-sim/.gitignore
```

Observed exit128: `fatal: path ... exists on disk, but not in '604385...'`. Source and partial payload both contain that leaf. Source gitlink and actual submodule HEAD are both3dac53c544e546574cb6e8078cd14053d0916113, excluding a wrong-pin explanation for this leaf. This is a minimized existing Git call, not a new test framework or suppressed exception.

## Ranked hypotheses and predictions (before recovery)

1. Initialized gitlink leaves cause the error: same604 commit with its optional submodule uninitialized should allow the unchanged whole-payload committed-source check.
2. Other untracked/generated files could cause a later failure: a fresh clean worktree and full unchanged staged-source verification should reject any such file.
3. Source revision drift could invalidate the layout: exact604 HEAD and21/21 accepted SHA256 equality must hold before build and after verification.

## Recovery and limits

Use a new clean same604 worktree with the stock uninitialized optional gitlink. Do not deinitialize/delete the verification worktree's required metadata checkout; do not patch the stager, bypass hashes or alter prediction/profile logic. Fresh destination `/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02`; new unsubmitted run IDs ending02. Original01 roots/receipts stay untouched.

Both full original stager builds and verifies now pass: 324 cells / four actual producer dry runs, original inputs and53 pins unchanged, exact604 source and21 accepted SHA256. Complete7732 payload hashes per package pass; no optional submodule leaves are copied. Actual pure-MoE producer imports succeed in dry runs. This settles the copied-gitlink-leaf cause and CPU layout remedy without source, stager, backend or hash changes. Exact manifests/results: gpu_preparation_h20032_02.md and gpu_preparation_h20064_02.md. No persistent code regression test is needed for this layout-only recovery; the unchanged full commands exercise the real seam. Subsequent two GPU submissions are recorded separately; native runtime remains unverified.
