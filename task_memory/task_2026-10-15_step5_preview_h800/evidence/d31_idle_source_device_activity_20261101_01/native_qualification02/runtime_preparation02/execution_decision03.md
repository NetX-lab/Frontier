Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Confirm two bounded cold normal initializers in parallel; retain 7200 s and frozen identities, restore the inherited memory cap, and require actual terminal/partial-cache retention. |

## 1. 规划完成情况

Task ID: `D31.11-runtime-init-decision03`. Analyzer: `custom/gpt-6.1-sol-sys-ptu`.

**执行决定：CONFIRM WITH CHANGES。** 主会话可以从 clean604 各执行一次 H20032/H20064 cold normal initializer；当前资源支持并行。保留每路 **7200 s**、原 **4 training workers**、单线程 BLAS/OMP、frozen config/path 和 seed=0。改动仅限执行 shell 加回既有 **30 GiB address-space cap**，并由主会话保留真实 PID/exit/terminal evidence。不是延长 cap、改 cache identity 或修改 initializer。主会话拥有最终接受和执行权；本会话没有执行 initializer。

**汇总：** PASS 3｜SKIPPED 1｜TODO 0

| 本次子任务 | 状态 | 依据 |
| --- | --- | --- |
| 准入与 frozen readiness 核对 | PASS | 主会话已采用 A/B numerical CONFIRM；读取 native admission summary、B recommendation 和完成的 preparation report，未重做数值/key/static probes。 |
| 历史 cost 与当前资源判断 | PASS | 原 cold timeout、两个 accepted recovery、effective CPU/memory cgroup 和磁盘信息已读取。 |
| 执行建议与边界 | PASS | 本文给出一次并行、固定 7200 s、真实 terminal/partial-cache 保留和后续独立门槛。 |
| launch / fit / Simulator / coverage / routing / G-E | SKIPPED | 不属于本 subagent 的执行权限；无 source/cache/data edit、GPU/platform/cloud/network action。 |

**被冻结的前提。** `test_report_2026-11-01_runtime_preparation02.md:39–69,90–109` 是 preparation 时点证据，不是执行成功证明。A pending / numerical_admission=false 等 snapshot 字段不推翻主会话后来在 `progress.md:356–357` 采用的 A/B numerical 决定。采用本次指令给出的 genuinely clean604 / initialized clean3dac；entrypoint 自身仍在 `run_recovery_init01.py:35–48` 检查 source、submodule 和冻结 SHA。

| Frozen item | SHA256 |
| --- | --- |
| H32 predictor options | `789383ed9b1a708573f0d479287ed5df5832aebeb5db54a28a36fac3bb55e7d9` |
| H64 predictor options | `afc3db7759ff0fea14b4d00f878da05fabefaa0b1e328d84a61d00e9e4636d15` |
| H32 normal command | `616f724872a4bb5fda82c6d2273dead35222ccfd4fb0c551b9011b738267622e` |
| H64 normal command | `3354cdb4dce71a4343eeacb7111c95a957cc14543ee426d4c069672f97ec0414` |
| Prepared initializer | `0a931710dedf2a12cd3831934aa99236938ddb1f6db2603a9b281ff824af7319` |

Eight sampled KO keys and the non-MoE sample miss under final options; 1148-name inventory has no same-case filename conflict, but other keys remain unverified. Zero external seeds does **not** mean every later call is a new fit: an initializer can load keys that it created earlier in the same generation. Do not convert call counts into model counts, full key coverage or elapsed-time forecasts.

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 本 decision task 接单至本文｜**当前前沿：** 主会话接受本文，然后 H32 normal init ‖ H64 normal init。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 仅读取已完成证据和系统资源；未重跑 preparation、key probes 或新增 harness。 |
| D2 细节反复重试 | CLEAR | 一个 cgroup ancestor reader 因 cpu/cpuacct mount alias 返回 StopIteration；已有 memory 输出有效，直接读取实际 CPU alias 后停止。无 workload retry。 |
| D3 支线问题修补 | CLEAR | 所有检查用于明确要求的 execution/cost/resource 决定。 |
| D4 可并行任务停滞 | CLEAR | 两个独立 output/cache root；提出在当前资源下并行，不等待无依赖的后续 gate。 |
| D5 超范围镀金 | CLEAR | 无 bypass、relabel、old-input replacement、thread/hyperparameter change 或新机制。 |
| D6 分析空转 | CLEAR | 形成固定 cap 和执行方式决定；停止额外资源/seed 探索。 |
| D7 路线违背 | CLEAR | 仅 CPU read-only diagnostics；只新增授权的本文，无 launch/fit/simulation。 |

**文档检查：** S1–S6 在本 execution slice 内未发现明显缺陷。Prompt 的“prior cold3600”与实际 history 不符，按下述原 state/terminal/报告记录为7200；它不是改变本次 cap 的理由。Preparation 的历史 pending flags 按 snapshot 解读，不改其 protected files。
**归因：** 无。

**历史成本（observed，不是本次 ETA）。** 原 cold normal_init02 从 `2026-10-31T15:51:20Z` 开始，约 `17:51:19Z` timeout，actual exit124；H32/H64 保留141/146完整 pkl、256/271 completed fit-or-load calls。原 state 仍为 RUNNING，external terminal receipt 才是终态。来源：`test_report_2026-11-01_item2b_init_recovery.md:17–26`，`plan.md:258–264`，旧 `terminal01/h200_32/state01.json:6` 和 `terminal01/receipt01.json`。没有证据把这两次 cold run 当成3600 s。

Accepted recovery H32：336 seed loads、46 missing fits、187 model files，6777.160 s；H64：301 loads、17 fits、163 files，4446.208 s，均 exit0 / COMPLETE / seeded refit0。实际时间取 retained normal_state 的 start/finish，数量取 normal_complete01 的 result01。Preparation report:67 的 retained missing-fit-call sums 为1587.372/633.160 s；这些不是全部 wall time，也不是可从新 fit 数推出的线性成本。CSV parsing、hash、support/pairing、cache loads 等工作不会随种子数消失。

**风险与取舍。** 本次 seed=0、准入行增加、configuration keys 改变，7200 s **未证明足够**；old cold 已在相同 cap 下 timeout，H32 warm recovery 也用了约94%的 cap。并行可使用空闲 CPU、避免无理由把两个2-hour bounded attempts 串成4-hour window；它不保证每个 case 的速度。串行或延长 cap 目前没有可信新 ETA/收益量化，增加线程/新拟合入口也不是必要变更。因此保留现有7200上限，先执行一次、保留有效进度；若真的 timeout，再依据该 generation 的实际 active fit/PID/partial cache 决定后续，不能静默续跑或预设一个更大 cap。

**当前资源（2026-11-01T10:20–10:22Z，本地只读）。**

| 项目 | Observed | 执行含义/限制 |
| --- | --- | --- |
| CPU affinity / quota | 0–63；64 online CPUs；root quota6400000/period100000；current user slice quota=-1 | Effective64 cores；load averages8.14/8.42/8.94，支持额外两组4-worker CV。 |
| Fit 并行度 | `GridSearchCV(n_jobs=num_training_job_threads)`；frozen argv=4；RandomForest 未设置内部n_jobs | 每路保留4 CV workers，不加第二层并行。来源：prediction_family_trainers.py:1904–1911；shared_prediction_model_manager.py:410–418。 |
| Shared memory | Effective128 GiB root cap；current session/user ancestors无更低cap；root使用约114.7 GiB，其中file cache约89.9 GiB、RSS约17.3 GiB | Raw unused quota约13.3 GiB不是全部可用内存；大量cache可回收，但不清cache。OS MemAvailable约105.8 GiB也是共享可回收估计，不是两路预留额度。 |
| Disk | `/data` df可用113G；两路joblib/cache有独立case目录 | 不新增复制整个CSV、旧cache或清理任务。Peak temporary/RSS aggregate未测量。 |
| Limit/telemetry | 既有30 GiB RLIMIT_AS可继承；systemd scope unavailable已被先前任务证实；本host无/proc/pressure；root memory.failcnt累计948446，current user/session为0 | 累计failcnt没有事件时间，不能宣称是当前OOM或归因本task。30 GiB是per-process address-space限制，不是case及其children的合计RSS hard cap。记录两个process trees和shared cgroup；无新scope retries或预留额度声明。 |

已执行的资源读包括：`nproc; getconf _NPROCESSORS_ONLN; taskset -pc $$; cat /proc/loadavg; grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo; df -h /data/ycfeng/tmp; cat /proc/self/cgroup`；以及读取 `/sys/fs/cgroup/memory/{memory.limit_in_bytes,memory.usage_in_bytes,memory.stat}`、各祖先limit与 `/sys/fs/cgroup/cpu/{cpu.cfs_quota_us,cpu.cfs_period_us}`、current user-slice quota。Memory ancestor reader 成功；其 CPU mount lookup 因真实挂载名为cpu,cpuacct返回StopIteration，随后按实际alias读取成功。没有重新执行 key 或完整source/input hash scans。资源snapshot不保证稍后仍空闲；若launch时已有资源冲突，主会话可将同样两条命令串行，而不改变fit机制或cap。

## 3. 纠正建议

**分支：** A：spec/tickets合理，无需改动。
**需停止的偏离行为：** 无。

**接下去的路线：**

1. 主会话记录本 execution decision，检查fresh日志/output仍不存在，并使用clean604 workdir。保留normal recipe的原assertions；不运行prepare/creation scripts，不重建R。完成标志：两路各仅一次真实启动，command/options/entry SHA与冻结记录一致。
2. **并行 H32 normal initializer ‖ H64 normal initializer。** 以下是建议命令，**NOT RUN**。主会话用两个独立background tool calls执行，每个shell都有noclobber、memory cap和原single-thread环境；不是把两行串行粘进一个阻塞shell。WANDB关闭沿用旧accepted CPU launch环境，避免外部publication，不改变任何predictor field。

```bash
# Workdir: /data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify
# Use the same prefix in EACH independently owned launch shell.
set -o noclobber
ulimit -Sv 31457280
export PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1

# H32: execute once in its own parent-owned background tool call.
timeout 7200s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/run_recovery_init01.py h200_32 > /data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/h200_32/normal_init02.log 2>&1

# H64: execute once in a DIFFERENT parent-owned background tool call.
timeout 7200s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B /data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/run_recovery_init01.py h200_64 > /data/ycfeng/tmp/d31_11_runtime_integration_20261101_01/h200_64/normal_init02.log 2>&1
```

3. **真实 lifecycle 与 partial cache。** 主会话保留tool/session、shell/timeout PID、actual Python PID及start identity、joblib descendants、start/finish UTC和actual returned exit。不要用历史PID、load行数或 stale RUNNING state推断存活/完成。Timeout124、signal/OOM或异常时保留原state/log/exception、active_fit、fit_calls和全部published cache/临时状态；不覆盖、不删除、不重label、不自动重启。SIGTERM不保证Python finally执行，必须用external terminal receipt记录状态，并确认整棵本case process tree已退出；child仍活跃则不是可重启的terminal。Complete `.pkl` names/size/SHA可作为未来review的恢复证据，但duration/count未配对的partial状态不能当成已admitted pair。Existing registry:618–641使用锁及atomic pickle publish；不把临时文件当completed model。
4. **完成验收。** 每路独立要求actual exit0、state COMPLETE、normal_initialization_complete=true、prefill/decode registered、冻结SHA未变、seed_manifest/receipt明确0 seeds，且state/log/fit_calls/model inventory一致；保留actual estimator creations、missing fits、new-generation cache loads、paired duration/count markers。`seeded_keys_refit=0`仍检查，但seed0下是空条件，不证明所有calls无fit或证明warm复用。旧187/163、382/318仅是history，不是本次硬编码目标。任一timeout/失败保持未完成，不撤销已经采用的A/B candidate numerical准入。
5. **后续门槛单独决定。** 不自动串接observer或G/E。本次normal completion经主会话接受后，主会话再决定prepared observer（no-fit enforcement）的执行；actual reached coverage必须分别证明19 B、10 A keys及所有reached groups。未测1/1和被质量拒绝的H64 active heldout限制照旧。Routing analyzer确认和clean G/E仍在之后。

当前没有需要YC先选择的新blocking design：已有numerical候选已采用，normal fit-misses机制可运行，fixed7200允许一次bounded attempt。若主会话要求保证一次完成、扩大cap或选择不同执行机制，现有证据不能给这个保证；应在该要求成为前提或本次实际timeout后提出具体决定，不能自行扩大或绕过hash/coverage guards。

## 4. 最值得关注的 3 点

1. **确认的是一次两路cold normal执行决定，不是完成保证。** 保留7200 s；历史cold也在7200 timeout，warm recovery不能变成本次ETA。
2. **现在可并行，但限额不等于预留。** 保留4 workers、单线程BLAS/OMP、per-process30 GiB；record process-tree/cgroup、真实exit和可保留的partial cache，不静默retry。
3. **所有后续门槛仍未关闭。** 本会话没有launch/fit/simulation；normal completion、actual coverage、routing、cleanG/E和pricing publication均需主会话各自的新实际证据。
