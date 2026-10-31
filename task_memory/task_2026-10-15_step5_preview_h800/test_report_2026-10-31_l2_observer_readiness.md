# D31 L2 observer readiness — October 31, 2026

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Inspect existing local profiler locations, package and image indexes, original stage collector source, and bounded personal-cloud metadata; record NOT_READY and the missing all-context observer prerequisite. |

**Disposition: NOT_READY. No existing executable facility was identified that can provide complete, microsecond-level activity of other GPU contexts for the DECODE / TP1 / width2 / KERNEL_ONLY `final_residual` diagnostic. The cross-context overlap hypothesis remains UNKNOWN. No GPU diagnostic command is released and no ordinary L2 retest is substituted.**

This is a new bounded readiness sidecar. It checks facility availability only; it does not repeat raw trace extraction, source statistics, fits, queries, fidelity, cache checks, coverage mapping or stage verification. The completed attribution report was checked against its existing index before starting: 21,017 bytes, SHA-256 `2dbcae3a603d44dcc16e51ecfe1926081b13f21eff5fdac1d43ba2ee4cdf555c`, matching the indexed entry. Its exact path is `task_memory/task_2026-10-15_step5_preview_h800/test_report_2026-10-31_item2b_l2_source_variance.md`; evidence is `evidence/d31_item2b_l2_source_variance_20261031/` in the same task directory. No raw samples were reread.

Main subsequently reported commits `88a30593` for the prior L2 mapping/design/review and attribution artifacts, and `e8394393` for H20064/main records. Main's new `current_reviewed_artifacts.json` preserves the post-review versions and supersedes old pre-review mapping index hashes. This report records that steering without reopening the 24 mapping or 41 attribution entry checks. All old committed reports/evidence remain unchanged by this readiness sidecar.

## Acceptance criteria and observed facilities

Readiness requires an existing executable or image, an established capture mode that includes other CUDA processes/contexts on the same device, timestamps and identities adequate to decide overlap during approximately 1–3 us target intervals, complete-capture/dropped-record evidence, and known support/permissions for the selected mode. An SDK library, a nanosecond timestamp unit, or a CUDA trace of the target process alone does not satisfy those criteria. No collector is enabled or GPU permission queried here.

| Existing candidate | Observation and evidence | Readiness result |
| --- | --- | --- |
| `nsys`, `nvprof`, `ncu`, `compute-sanitizer`, `cupti_trace` | All absent from the current PATH. Scoped installed-file search and package indexes found no matching executable. `local_path_tools.json`, `local_profiler_paths_stdout.txt`, `installed_location_metadata.json`, package stderr. | No executable command available in inspected locations. |
| Native Docker image | Existing receipt `/data/ycfeng/tmp/d31_l2_observer_readiness_20261031_01/local_image_readiness01.json` already records absent digest `sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee`; reused rather than repeating its exact inspect. New `docker image ls --no-trunc --format '{{json .}}'` exits 0 with empty output. | No local Docker image to inspect for an observer; no container started or image pulled. |
| Existing containerd image indexes | Initial socket read denied. Authorized noninteractive read with `sudo -n ctr` succeeds: namespaces `moby` and `moby_history` each have zero image references. `containerd_index_read.json`. | No indexed image available there either. |
| CUPTI SDK in `openmopd-py312` | `nvidia/cuda_cupti/lib/libcupti.so.12`, headers, and Triton CUPTI libraries exist. Header API version is 26, identified as CUDA Toolkit12.8 by the installed header. No runnable external collector or cross-process coverage proof found. | Low-level SDK present; all-context observer remains UNKNOWN. |
| Installed Ray Nsight plugin | `ray/_private/runtime_env/nsight.py` constructs `['nsys','profile']` and starts that external command. No bundled nsys executable identified. Only source read; plugin execution would also run its own test/cleanup and was not performed. | A dependency wrapper does not establish the missing facility. |
| Original stage `RecordFunctionTracer` | Source enters `torch.profiler.profile` in the producer with CPU/CUDA activities, primes the session, exports its Chrome trace, and correlates launches to kernels. No external all-process collector or coverage mode was identified. | The producer's existing trace mechanism does not establish visibility of other processes. It remains unchanged. |
| Personal-cloud facilities | Five exact metadata directories were examined over `ssh shai-ycfeng`; no observer/tool-name entries matched. `personal_cloud_metadata.json`. | No concrete cloud tool path identified; deeper/unrelated storage remains outside the bounded check. |

The existing environment search covers `/data/ycfeng/envs` and the prior readiness directory, plus exact metadata checks for conventional `/usr/local/cuda*`, `/opt/*nsight*`, `/opt/nvidia*`, `/usr/lib/*nsight*`, `/usr/local/*nsight*`, `/usr/local/bin/nsys*` and `/data/ycfeng/*conda*` locations. Those conventional location patterns have no matches. The filename scan also has incidental `*ncu*` matches such as `concurrent.py` and Cancun zone files; they are not profiler tools. This is a bounded inspection, not a claim that no observer exists anywhere on any worker or in arbitrary private directories.

## Why the found SDK/source does not settle overlap

`inspected_facility_source.json` retains the actual stage collector excerpt and installed NVIDIA header excerpts. `cupti_enable_api_scope.json` retains activity enable/context API descriptions. The headers expose activity-kind enablement and context-specific override of global settings; these APIs alone provide no identified executable with external process coverage or records proving complete other-context observation.

The installed PM sampling header permits an interval expressed in nanoseconds and describes collection of periodic GPU metrics into a hardware buffer. That is an SDK configuration field, not a measured minimum interval or a per-context kernel timeline. No corresponding existing application, chosen metrics, context identity output, permission result or complete-coverage receipt is available. Enabling PM sampling would be a new measurement/control operation and was not attempted.

The installed activity header's `cuptiActivityEnableHWTrace` description restricts that hardware trace option to Blackwell. It is not a justified H200 observer route from this evidence. No CUDA library is loaded to initialize the driver, no GPU metrics or activity are collected, and the existing stage is not modified. The exact lower-level API availability is not generalized into a working observer.

## Exact reads, environment and preserved errors

Local environment: `/data/ycfeng/envs/frontier-py310/bin/python`, Python3.10.6, standard-library-only orchestration and source/metadata reads. Every outer inspection uses `ulimit -Sv 31457280` and `timeout 60s`; subprocess waits are bounded at15–45 seconds. The Docker handbook `/data/ycfeng/stepfun-env-handbook/docker.md` was read before Docker commands; its SHA-256/read receipt is `docker_handbook_receipt.json`. No Docker run/pull/build/tag/push or daemon change occurs.

Commands actually executed include the following. Exact argv, exit status and stdout/stderr paths are in `initial_commands.json`, `followup_commands.json`, `containerd_index_read.json` and `cloud_command.json`.

```sh
ulimit -Sv 31457280
# Equivalent argv are executed by the bounded Python orchestration.
docker image ls --no-trunc --format '{{json .}}'
dpkg-query -W -f='${Package}	${Version}
' '*nsight*' '*cuda-cupti*' '*nvprof*'
ctr --address /run/containerd/containerd.sock namespaces list --quiet
sudo -n ctr --address /run/containerd/containerd.sock namespaces list --quiet
sudo -n ctr --address /run/containerd/containerd.sock --namespace moby images list --quiet
sudo -n ctr --address /run/containerd/containerd.sock --namespace moby_history images list --quiet
```

Installed-file discovery uses `rg --files --hidden` scoped to existing environment roots with filename globs for nsight/nsys/nvprof/CUPTI tools. Stage capability reads use `rg -n` over `frontier/profiling/utils/record_function_tracer.py`, existing `tests/integration/step5_pd`, retained missing-width source excerpts, and the original decode stage's `frontier/profiling` tree. No producer is run. The exact commands and limited matches are retained.

Preserved errors and their interpretation:

- Initial containerd index read exits1 with `connect: permission denied`. Full stderr is preserved in `containerd_namespaces_stderr.txt`. The later noninteractive privileged operation reads image metadata only and succeeds; it creates or controls no container. Its cgroupv1 deprecation warning is retained.
- Package query exits1 because no matching system packages were found. This does not erase the separately found environment-local CUPTI SDK.
- The combined stage-source search exits2 because the original decode stage has no `stage/tests/integration/step5_pd` directory. Its valid source matches and full missing-path error remain in separate stdout/stderr. Existing current tests and the stage profiling tree were read successfully; no stage verifier or corrective stage build is performed.
- The prior native image inspect error is retained verbatim in `prior_local_image_readiness01.json`. The new Docker and final containerd image-index reads succeed with empty indexes.
- Personal-cloud metadata read exits0 with empty stderr. No failure is suppressed or treated as readiness.

The only cloud directories inspected are:

```text
/mnt/ws-jfs/ycfeng
/mnt/ws-jfs/ycfeng/frontier
/mnt/ws-jfs/ycfeng/frontier/step5_profiling
/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_l2_linear_prefill_20261030_01
/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_l2_linear_decode_20261030_01
```

These correspond to the same suffixes under `/mnt/codesign-exp/ycfeng`. Directory entry counts are15,10,28,3,3 respectively; only matching observer/tool metadata would be emitted, and none matched. The script does not follow symlinks or recurse into unrelated job directories. The read is a small JSON response; no cloud file body, trace, image layer, archive or credential is read or downloaded.

The exact SSH command uses the retained `inspect_personal_cloud_metadata.py` on stdin:

```sh
ulimit -Sv 31457280
timeout 60s ssh -o BatchMode=yes -o ConnectTimeout=15 shai-ycfeng 'ulimit -Sv 31457280; timeout 60s python3 -' < task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_l2_observer_readiness_20261031/inspect_personal_cloud_metadata.py > task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_l2_observer_readiness_20261031/personal_cloud_metadata.json 2> task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_l2_observer_readiness_20261031/personal_cloud_metadata_stderr.txt
```

## Minimum next step and stop condition

The next smallest prerequisite is **one exact already-existing observer executable/image path with version/digest, its documented other-process capture mode, existing permission/device support and coverage/lost-record semantics**, from the main-owned worker or an existing installation index within a separately authorized read-only scope. Merely finding nsys later would still require proving its selected mode observes other GPU contexts. This sidecar has not inspected worker installation/permissions and does not infer them from the native image name or SDK headers.

Until that prerequisite exists, `observer_readiness.json` records `NOT_READY`, cross-context coverage `UNKNOWN`, and `executable_gpu_diagnostic_command=null`. Do not issue a generic `nsys profile --trace=cuda` command, load a custom CUPTI sampler, pull an image, or ordinary-remeasure the width2 residual as an alternative. Such actions would not supply the missing coverage evidence established by this request.

If an existing suitable facility is identified later, main can prepare the one DECODE/TP1/width2 KO case from the already completed attribution decision, retaining original inference/model/timer/L2 boundaries and all twenty samples. The executable command then depends on that facility's verified capture mode and compatible operation alongside the original producer's torch profiler. No command is invented before those facts exist. Long-call overlap supports a contention candidate; a long call with complete other-context coverage and no overlap excludes that particular overlap explanation; no long call or incomplete coverage is inconclusive. None of those outcomes alone releases pricing or repairs the producer.

The new readiness deliverable is complete despite the unavailable observer. Main's parallel decode collection and archival integration remain independent. No GPU submission, worker/platform control, installation, large-image pull, large-file download, generalized collector implementation, old artifact edit, main document/core edit or Git stage/commit occurs. Persistent writes are limited to this report and `evidence/d31_l2_observer_readiness_20261031/`.
