**Assignment and outcome.** Produce a read-only inventory and proposed deletion manifest for large artifacts of `task_memory/task_2026-10-15_step5_preview_h800/`, including related scratch artifacts and worktree outputs. Working root: `/data/ycfeng/Frontier/.worktrees/step5-preview`. The only project write path was the new `task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/` directory; private runtime scratch was also permitted.

The manifest is available at [manifest.md](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/manifest.md). Machine-readable decisions, ownership evidence, sizes and worktree states are in [inventory.json](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/inventory.json).

Outcome is **partial**. The readable inventory and deletion proposal are complete, but five task-owned pytest subtrees could not be enumerated. The preservation check also observed a change to `progress.md` outside the writable directory. No deletion, move, Git mutation, source edit, existing task-record edit, GPU operation, dependency installation or remote operation was performed by this executor. Phase-2 authorization, deletion, commits, task-record updates and final acceptance remain with Claude.

Applicable root AGENTS.md instructions and the cleanup assignment were read, together with requirements, plans, progress records, historical cleanup receipts, relevant reports and scripts, and the transport-estimator and post-option-4 budget assignments. No applicable CLAUDE.md was found in the working root or task tree. The settled protections were preserved: native/vLLM ground truth, GPU/cloud downloads, profiling and collective benchmark data, retained reproduction inputs, foreign-task artifacts, service directories, the current worktree and the three named frozen worktrees are not deletion candidates.

The threshold is 100,000,000 apparent bytes, which also covers every entry at least 100 MiB. Directory timestamps are reported as observed mtimes, not creation dates. Missing static references were not treated as sufficient evidence for deletion.

| Class | Known apparent bytes / lower bound | GiB | Counted portions | Unknown sizes |
| --- | ---: | ---: | ---: | ---: |
| delete | 5,161,285,973 | 4.807 | 13 | 0 |
| keep | 109,572,495,187 | 102.047 | 122 | 0 |
| ask YC | 4,428,253,858 | 4.124 | 35 | 5 |

Totals exclude service directories, foreign artifacts and unrelated or unconfirmed roots. Kept parent totals subtract their exact delete/ask subpaths; component detail rows are not counted twice. Apparent sizes deduplicate hard links within each du invocation, not across independent roots. The deletion candidates have an observed allocated size of 5,220,503,552 bytes; this is not a guarantee of disk space recovery.

The census covered 39,076 top-level scratch entries, 353 visible entries at least 100 MB, 178 registered worktrees and 129 detailed artifact roots. It indexed 11,608 text records, scripts and receipts. Large binary payloads were not read or hashed. The largest retained counted roots include `/data/ycfeng/tmp/d31_11b_rebuild_20261101_01` at 19,547,978,921 bytes, `step5_d31_profiles_20261026` at 4,265,492,145 bytes, `d31_13_post_option4_budget` at 3,724,965,239 bytes and `d31_13_nonmoe` at 3,473,167,412 bytes.

**Changes.** All eight deliverables below are new files inside the authorized directory:

- [inventory.py](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/inventory.py): reproducible read-only scanner, reference indexer, inventory builder, manifest renderer and verifier. Relevant entry points are `scan` at line 77, `details` at line 163, `make_inventory` at line 222, `render_manifest` at line 444 and `verify_inventory` at line 530. It uses timed du commands, records exact subpath exclusions and performs fresh size checks of deletion candidates.
- [scan.json](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/scan.json): compact filesystem census, reference index and read-only Git query receipts.
- [details.json](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/details.json): deeper apparent/allocated size observations and accessible ownership receipts.
- [permission_size_checks.json](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/permission_size_checks.json): three failed noninteractive privileged read-only size checks, including exact commands and errors.
- [decisions.json](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/decisions.json): 13 individually justified deletion proposals, retained sibling paths and protection rules.
- `inventory.json`: classifications, accounting, provenance citations, exact deletion list, ask-YC decisions, worktree/branch lists and prior-cleanup reconciliation.
- `manifest.md`: human-readable summary, exact deletion paths, decision requests and complete worktree/branch tables. Deletion proposals begin at line 30; ask-YC items at line 70; worktrees and branches at line 424.
- [verification.json](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/verification.json): final executed check results, including the preservation mismatch.

Pre-existing dirty files in the position-routing task and untracked `.pi/`, `.cortexkit/` and `tests/integration/step5_pd/attention_census.py` were encountered and preserved. The initial Git-status entries remained unchanged. No existing file was intentionally modified. There was no change to the agreed cleanup scope; unavailable read access prevents full census acceptance.

**Exact proposed delete list.** These paths are proposals for phase 2, not authorization to delete. Retain each parent container and all sibling logs, source receipts, fidelity outputs, caches and native/profile inputs.

| Exact path | Apparent bytes | One-line reason |
| --- | ---: | --- |
| `/data/ycfeng/tmp/d31_13_review2/pytest` | 155,688,427 | Completed pytest intermediates; the committed budget report retains the result through `unit_affected.log`, with no retained fixture reader identified. |
| `/data/ycfeng/tmp/d31_causea_clean_20261101_01/pytest01` | 772,522,795 | Failed first clean-suite fixtures superseded by corrected candidate02. |
| `/data/ycfeng/tmp/d31_causea_clean_20261101_02/pytest01` | 802,890,987 | Completed synthetic fixtures; the committed clean-source report retains 345 PASS / 36 SKIP. |
| `/data/ycfeng/tmp/d31_causea_impl_20261101_01/pytest_affected02` | 419,673,928 | Failed synthetic affected suite superseded by affected03 and final07. |
| `/data/ycfeng/tmp/d31_causea_impl_20261101_01/pytest_affected03` | 419,673,928 | Completed synthetic fixtures superseded by final07 and later clean acceptance. |
| `/data/ycfeng/tmp/d31_causea_impl_20261101_01/pytest_training04` | 217,379,131 | Failed training fixtures; failure retained and later corrected validation supersedes the run. |
| `/data/ycfeng/tmp/d31_causea_impl_20261101_01/pytest_training05` | 238,323,222 | Failed training fixtures superseded by independent06, final07 and clean acceptance. |
| `/data/ycfeng/tmp/d31_causea_impl_20261101_01/pytest_final07` | 582,679,097 | Completed synthetic intermediates; committed results are retained and later clean-source validation supersedes this dirty-source run. |
| `/data/ycfeng/tmp/d31_causea_impl_20261101_01/review01_p2/pytest_p2_02` | 109,091,428 | Failed role-binding fixtures superseded by P2_03. |
| `/data/ycfeng/tmp/d31_causea_impl_20261101_01/review01_p2/pytest_p2_03` | 109,095,748 | Completed synthetic role-binding fixtures; committed P2 results and later clean acceptance retain the outcome. |
| `/data/ycfeng/tmp/d31_causea_impl_20261101_01/review01_p2/pytest_affected04` | 691,877,920 | Failed affected-suite fixture superseded by Fixture05 and final clean acceptance. |
| `/data/ycfeng/tmp/d31_causea_qualification_20261101_01/pytest01` | 320,424,506 | Failed synthetic applicability fixtures superseded by corrected pytest03. |
| `/data/ycfeng/tmp/d31_causea_qualification_20261101_01/pytest03` | 321,964,856 | Completed synthetic qualification fixtures; the committed report retains 123 PASS and numerical expectations. |

Each decision has file:line citations in `decisions.json`, `inventory.json` and the manifest. Main supporting records are `test_report_2026-11-01_item2b_idle_source_device_activity.md:25–52,120–145`, `test_report_2026-11-01_item2b_idle_source_clean_acceptance.md:44,102,106`, `test_report_2026-11-01_item2b_causea_qualification.md:51–74`, `test_report_2026-11-03_post_option4_budget.md:316` and `progress.md:5048`. These historical test results were inspected, not rerun. All four supporting reports match their committed HEAD versions.

The November 3 cleanup was reconciled against `progress.md:5004–5032` and `evidence/d31_13_option4/cleanup/manifest.json`: all 19 previously removed paths are absent and none is proposed again. The two earlier inline duplicate outputs recorded around `progress.md:4928–4929` are also excluded. Historical sparse fixtures remain retained under the earlier storage-cleanup criteria.

**Ask-YC items and remaining prerequisites.** All 35 exact items and their citations are listed in the manifest at line 70.

1. `/data/ycfeng/tmp/step5_fid_clean_0c92903` — 1,406,126,287 apparent bytes. Confirm ownership and whether this uncited clean-fidelity matrix is superseded after reconciling its comparison/manifest provenance. Recommendation: retain until that evidence is established.
2. Five unreadable pytest subtrees listed below. Claude needs a host-side read-only size and fixture census using existing access, then a decision on whether each subtree is obsolete. Their visible metadata totals only 94,208 bytes and is not their actual payload size.

```text
/data/ycfeng/tmp/step5_shared_merge_verification_20261019_reviewfix_keaygc2r/pytest
/data/ycfeng/tmp/step5_structural_final_affected_20261019_05_f7h38s0o/pytest
/data/ycfeng/tmp/step5_structural_final_affected_20261019_mg7b6edk/pytest
/data/ycfeng/tmp/step5_structural_frozen_checks_20261019_wpr5p28m/pytest
/data/ycfeng/tmp/step5_structural_frozen_checks_reviewfix_20261019_mu23bhe_/pytest
```

3. Twenty-nine older worktree caches, each 104,208,047 apparent bytes, totaling 3,022,033,363 bytes. Their regenerated nature is known, but stale/duplicate status and retained reproduction dependencies are not proved. Decide cache retention only after confirming ownership, reproduction needs and active readers. Worktree/branch removal is a separate decision. The exact cache paths are `/data/ycfeng/Frontier/.worktrees/<name>/cache` for every name below:

```text
fidelity-baseline-7dce66c
fidelity-baseline-9dcd876
fidelity-candidate-0349c1c
fidelity-candidate-145a2f5
fidelity-candidate-32fb934
fidelity-candidate-5af7638
fidelity-candidate-b862e57
fidelity-candidate-eddb9bf
step5-comm-baseline-00ed846
step5-comm-candidate-b1f032d
step5-d31-c-boundary-20261029
step5-d31-curves-producer-20261030
step5-d31-curves-runtime-20261029
step5-d31-curves-runtime02-20261029
step5-d31-e-base-aabc536
step5-d31-e-candidate02-20261030
step5-d31-family-base-26cc28e
step5-d31-family-candidate
step5-d31-gating-physical-20261031
step5-d31-l2-candidate-20261030
step5-d31-native-e275c83
step5-d31-role-inputs-20261031
step5-d31-scheduler-geometry-20261101
step5-d31-workflow
step5-dp-wave-tail
step5-native-pd
step5-pd-structural
step5-profile-integration
step5-reconcile
```

Ordinary du returned `Permission denied` for all five unreadable subtrees. Three read-only `sudo -n du` attempts returned exit 1 because the runtime has the `no new privileges` flag; the error also reported `/etc/sudo.conf` ownership. No retry or workaround is recommended within this runtime. The next useful action is for Claude to obtain external read-only census receipts, not to classify these paths as delete without evidence.

**Worktrees and branches.** The complete lists of all 178 registered worktrees and 202 local branches, with HEADs, checked-out paths, states and evidence associations, are in [manifest.md:424](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/manifest.md:424) and the `worktrees`/`branches` arrays in `inventory.json`. They include 63 worktrees and 27 branches associated through task records or retained references. Association is not proof that this task created a worktree, and conveys no removal authority. Two unregistered containers were also sized and retained.

| Protected worktree | Observed HEAD | State |
| --- | --- | --- |
| `step5-preview` | `ad8f2be1` | Dirty; pre-existing foreign-task changes and untracked files preserved |
| `step5-d31-13-payload` | `e7544abe` | Clean |
| `step5-d31-13-option4` | `f01277cf` | Clean |
| `step5-d31-11a-verify` | `604385e0` | Clean |

The other dirty associated worktree is `step5-d31-family-candidate` at `26cc28ea`, with existing changes to `shared_prediction_model_manager.py` and `sklearn_execution_time_predictor.py`. No worktree or branch is a delete entry. Foreign and unconfirmed worktrees remain separately identified in the complete lists.

**Verification.** Executed with `/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python` and `PYTHONDONTWRITEBYTECODE=1`. The reproducible commands are:

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/inventory.py
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/inventory.py --details
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/inventory.py --build
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/inventory.py --verify
```

The scanner executes `timeout 60 du --apparent-size --block-size=1 --max-depth=1 -- <entry>`. Detailed scans use depth 2, with separate allocated-byte du observations. Final candidate checks use depth 0. Every expanded command, return code and relevant error is retained in the JSON receipts. Git reads include `git worktree list --porcelain`, `git branch --format='%(refname:short) %(objectname) %(worktreepath)'`, per-worktree status and ignored/untracked lists, and `git cat-file`/`git show` checks of retained reports, with `GIT_OPTIONAL_LOCKS=0`.

Final verification: **18 PASS, 1 FAIL**, exit 1. Passing checks cover valid/unique classifications, nonoverlapping delete paths, candidate existence and complete sizes, fresh du agreement for all 13 candidates, protected-path exclusions, retained sibling logs, citation resolution across inventory/worktree/branch/history records, visible large-root coverage, explicit unknown-size classification, prior deletion reconciliation, complete worktree/branch lists, remainder accounting, totals, Python syntax, unchanged pre-existing Git status and committed supporting-report equality.

The one FAIL is `no_workspace_file_changed_outside_new_directory`. The initial 18,348-file metadata baseline and final snapshot differ only for `task_memory/task_2026-10-15_step5_preview_h800/progress.md`: size increased from 955,935 to 958,848 bytes, with an mtime change and unchanged inode/mode. The executor did not edit it. The snapshot does not establish authorship; concurrent task-record activity is a possible explanation requiring Claude's reconciliation. Nothing was reverted. This prevents a claim that every outside file remained unchanged. The check covers the current project directory, not global host immutability.

**NOT_RUN:** complete content/size census of the five unreadable subtrees; any deletion; simulator tests; GPU/cloud checks. Initial citation and verifier-formatting errors were corrected, and the final citation check passes.

**Review handoff.** Claude should review the 13 narrow pytest decisions and their retained logs/committed reports, then inspect exact parent exclusions and the 35 ask-YC entries. Obtain host-side census evidence for the five unreadable subtrees and reconcile the recorded `progress.md` mismatch. Rerun `inventory.py --verify` when reviewing or after relevant state changes; fresh size checks must also be repeated immediately before any approved phase-2 deletion. Phase 2 must use permissions limited to the approved exact paths and must record deletions in `progress.md`. No current or frozen worktree, native trace, profile table, benchmark raw data, retained input or foreign-task artifact should be inferred as removable from this proposal. Final acceptance has not been granted by Claude.
