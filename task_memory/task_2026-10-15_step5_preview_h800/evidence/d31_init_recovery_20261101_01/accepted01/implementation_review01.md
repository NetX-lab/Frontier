**CHANGES_REQUIRED — one P2 finding**

Date: 2026-11-01. Reviewer: independent Codex reviewer. One ordinary static implementation review of the three recovery scripts against the accepted `design01.md` and `design_review01.md`. The cache, initialization and observer paths match the design; one launch-evidence field needs correction.

**P2 — A failed observer launch is recorded as runtime started.** [launch_recovery01.py](/data/ycfeng/tmp/d31_init_recovery_20261101_01/launch_recovery01.py:60) sets and saves `runtime_started=True` and `runtime_started_at_utc` before opening the exclusive runtime log at line 64 and before `subprocess.Popen` at line 65. If either operation raises, the existing handler at lines 78–83 records `LAUNCHER_FAILED` and returns 1 while retaining `runtime_started=True`, although no observer child was started. This is a concrete error in the terminal evidence for the launch failures already handled by this script.

Necessary correction: set `runtime_started=True` and its start timestamp only after `Popen` succeeds, alongside the existing `runtime_timeout_pid` assignment. Keep the pre-spawn status needed by the bootstrap's `RUNTIME_RUNNING` check. Log-open or spawn failure must retain the initial `runtime_started=False`. No other implementation correction is required by this review.

The remaining inspected paths agree with the accepted design:

- **Original terminal outcome and seeds.** The retained receipt records exit 124 and incomplete originals for both cases, the original consumer's exit 1, and `runtime_started=false`; its manifests contain 141/146 unique completed `.pkl` filenames. Recovery requires TIMED_OUT/124 and an incomplete original (`run_recovery_init01.py:37–44`), then verifies each source parent, exact filename, size and SHA, and destination/source SHA after copying into a fresh cache (`45–65`). Writes target the recovery root; original scripts, states and cache are not rewritten.
- **Normal config and key consumption.** The original commands already use log level `info`; recovery changes only metrics/cache destinations and retains the four training workers (`69–78`). Both recovery options files match the retained original options SHA. Production hashing uses predictor configuration, frame and semantic identity (`prediction_model_registry.py:128–166`); lookup uses the exact name/hash filename (`618–634`). A valid hit returns before estimator creation (`prediction_family_trainers.py:1787–1821`). The recovery hooks call each original method once, preserve its arguments and returned model/precision, count creation and fail a completed seeded-key contradiction (`run_recovery_init01.py:104–138`). They do not assign model names/hashes or replay standalone fits. Production metadata publication in the new cache (`prediction_family_trainers.py:1693–1703`) remains ordinary manager behavior, separate from estimator refitting.
- **Success and uniqueness.** The launcher obtains the actual initializer exit through `child.wait()` and requires exit 0, COMPLETE, initialization complete and zero seeded-key refits before the observer command (`launch_recovery01.py:49–59`). The bootstrap repeats these checks (`observe_recovery01.py:16–20`). Exclusive per-case recovery/runtime directories prevent another invocation; there is no retry loop. Incomplete state, native initialization errors, refit contradictions and timeout cannot release the runtime gate. The initializer retains the active call, error type/message and traceback; the launcher retains child exits and runtime error/state when available.
- **Unchanged observer and bounds.** The bootstrap's fixed observer SHA matches the inspected original file. Importing that file and rebinding only `ROOT` and `INPUT_ROOT` preserves its original `__file__`, candidate source, strict estimator refusal, rejection context and coverage logic (`observe_recovery01.py:15–31`). It does not rewrite the original observer or consumer. Both child commands explicitly use `timeout 7200s` and the launcher's interpreter; initialization checks that interpreter against the original command and checks four training workers. No E2E default or admission policy is changed.

Verification limits: source reads, retained JSON evidence and SHA256 inspection only. No recovery entry was imported or executed; no manager, predictor, fit, Simulator, test, live-process inspection, cache read/copy, network or GPU operation occurred. The main agent's reported PASS13/13 isolated checks were not rerun and do not establish actual recovery or runtime coverage. Caller-inherited memory/BLAS/OMP limits and actual child outcomes were not verified by this static review. The listed hashes identify the reviewed implementation; the sole output is this report.

Inspected implementation, contract, terminal evidence and production-source SHA256 values follow. Recovery-relative names are under `/data/ycfeng/tmp/d31_init_recovery_20261101_01`; other paths are absolute.

| Artifact | SHA256 |
| --- | --- |
| `run_recovery_init01.py` | `4c64e7edab81ae4a2d1b24816b5fc1bafaf28eb1a2a37caa59e1473e080aea67` |
| `observe_recovery01.py` | `0d944875b156eb4fc6d2746436039cba750349b864228151ed0039216cf0acc0` |
| `launch_recovery01.py` | `e329eb5e8ea41d23ebc5b9f5a80a4ae6f0f2fec5dff8070bedc8e21f247b620e` |
| `design01.md` | `ab4d2276c14529791f3d05c847d9977eb8d4ce336915f5678195b939cb53ae84` |
| `design_review01.md` | `69b68a4ab60c4a337b3d448474ab51127d8cbd21f311ad453f9c6520585bbd87` |
| `preparation01.json` | `670a102b9dbe1e75099e9d9ab2e2456e71ec30d2770fc8f0e82fcc96b964b5aa` |
| `implementation_preparation01.json` | `7e3bef62c017147ae4677c5027a140b0e65ef8ec6bcdacc34b92d0db752f43a5` |
| `terminal01/receipt01.json` | `6b47762e929e7fbfe068bb0857cd7926be87255afc56430172585444eedc0460` |
| `/data/ycfeng/tmp/d31_input_integration_20261031_01/init_production02.py` | `178df3069aff32abaeb096d5618e551e84e659c927a63e823f2dd64f341bed30` |
| `/data/ycfeng/tmp/d31_position_demands_20261101_01/observe_runtime01.py` | `fe1d436700c8ac1e1d1783ccc8d6581bdee177b835e263d22b038e66bd807ef1` |
| `/data/ycfeng/tmp/d31_position_demands_20261101_01/consume_normal_init01.py` | `814202ec54146448a8c5cdcdacfc17a6e3451cf8aaef28433eaf393a33a23063` |
| `/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031/frontier/execution_time_predictor/prediction_model_registry.py` | `f1eaedb9a1d27c7f9d7505a6961f8000ff195248d0ac73305d083ea51cd4ddb0` |
| `/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031/frontier/execution_time_predictor/prediction_family_trainers.py` | `de506c33fbcfeee0c0c96ada81f941042e1abb5ed0ca5c355a728ae74ee4a0fb` |
| `/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031/frontier/execution_time_predictor/shared_prediction_model_manager.py` | `f6e56ca3b09d41560f755a4a910a997f35e938c89a37a5f564bb5a222e9b8f67` |
| `/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031/frontier/execution_time_predictor/cache_io.py` | `64aef45ee74cfd4f5d1b3919fb2fccf374c5af8ad6aecf12fcb219933af8644a` |
| `terminal01/h200_32/command.json` | `74e35e620a6910c4faad3e1f03bf61a702966d425a0c102c48527da5695e589c` |
| `terminal01/h200_32/state01.json` | `82b9ba41f75f3b7c5fe411f46ba1a19e54f5b3373ff1de7c567ead76b14b0fba` |
| `h200_32/predictor_options02.json` | `eab9af90ef1c21930d0fe920d71629379144a2c81dbd20f887a1ab82ced4e58d` |
| `terminal01/h200_64/command.json` | `af4eb9d53609abd9f773c3988d4b9d45f4e4b73e89431d85474a04b40ac2f8f2` |
| `terminal01/h200_64/state01.json` | `f24df0630388dc88c33e465d0d88c8fcbad99b56576ce9abb2c11b05082d1135` |
| `h200_64/predictor_options02.json` | `6fba230decfe6227b98063b34b2263c834547b83ce2d39d0cb423fec66033df7` |


**P2 disposition — CLOSED; final verdict ACCEPTED**

2026-11-01. Reviewed only the launcher remediation. Content comparison with the previously reviewed launcher SHA confirms that the sole delta moves `runtime_started=True` and `runtime_started_at_utc` after successful `Popen`, alongside `runtime_timeout_pid` (`launch_recovery01.py:65–68`). The pre-spawn `RUNTIME_RUNNING` status remains. Log-open or spawn failure therefore retains `runtime_started=False` without a start timestamp or child PID. The only finding is closed; this disposition supersedes the earlier CHANGES_REQUIRED verdict.

The existing `verification04/result01.json` records PASS9/9, including both launch-failure cases, and binds the checked launcher to the final SHA below. Its hashes for the other two recovery scripts match the prior review. No tests or recovery execution were performed; this was solely the requested P2 follow-up.

Final `launch_recovery01.py` SHA256: `ec7d3a1b5efcea03f64ee7d5525425d5edfc7fab2734a1be84d108b4d84c8dcd`.

Inspected `verification04/result01.json` SHA256: `945d36a83256dff9bb8c1438e5f4490ee23bf73fb1bec6bc09a4533d02cff926`.
