# H20032 completed raw-file cleanup — 2026-10-31

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Retire one completed held-out local duplicate; retain the original training source for pending production profile assembly. |

PASS — 本轮仅删除 **1 个本地 held-out CSV**，logical bytes **340,517,670**，allocated bytes **340,520,960**（324.746094 MiB）。删除时间 `2026-10-31T08:49:45.063994+00:00`。allocated bytes 来自删除前单链接文件的 `st_blocks * 512`，不是主机空闲空间差值。

本轮工作按 `授权/有限目录清单 -> 生命周期/恢复凭据 -> 单文件删除/保留核对 -> 独立证据/报告` 完成。依据 `requirements.md` cleanup 段和本轮用户明确缩小后的授权；收口前已重读 requirements 第 109–139 行。原 fit01 报告的 651 个旧删除路径不属于本轮，没有执行旧删除脚本，也未重新计入其空间。

只遍历 `/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20032_decode_kernel_only_20261030_01` 的文件 metadata，检查前共 265 个文件。超过 100 MiB 的文件只有下列 train 和 held-out；其他 263 个文件均保留，没有扩展到其他任务目录。只读进程检查只匹配这个 held-out 路径，并单独核对五个指定 PID。

| 文件用途 | 决定 | Logical bytes | Allocated bytes |
| --- | --- | ---: | ---: |
| train raw CSV | 保留 | 6,545,814,544 | 6,545,817,600 |
| held-out raw CSV | 删除本地重复副本 | 340,517,670 | 340,520,960 |

删除的确切路径：

```text
/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20032_decode_kernel_only_20261030_01/artifacts/heldout/moe/compute/h200/stepfun-ai/Step-5-Preview/moe_kernel_only.csv
```

保留的确切 train 路径：

```text
/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20032_decode_kernel_only_20261030_01/artifacts/train/moe/compute/h200/stepfun-ai/Step-5-Preview/moe_kernel_only.csv
```

train 保留原因：主线尚未建立新的生产 profiling CSV。现有 `prediction_family_trainers.py:143` 会先读取 MoE CSV，`:207`–`:211` 明确要求训练文件存在；support 的 model index 只引用模型，不代表生产输入已发布。因此保留原训练数据供后续生产输入整理。**这是基于现有读取路径和未完成发布步骤的保留判断；本轮没有确认某条已准备好的 publication 命令直接引用此绝对路径，也不声称该价格已获准发布。**

held-out 本地用途已结束：原 fit 于 `2026-10-31T08:04:20.771281+00:00` 完成，support 于 `2026-10-31T08:40:16.864700+00:00` 完成；已归档的独立 review 明确写明 `Review complete`。held-out 仅用于评估，不得提升为训练行。原 observations、predictions、summary、模型、inputs JSON 和 model index 继续存在，当前 support 消费模型与 summary。若未来明确需要原始评估数据，按下面的原云端路径恢复。

恢复索引（此轮没有执行恢复或上传）：

```text
SSH host: shai-ycfeng
SSH source: /mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_h20032_decode_kernel_only_20261030_01/heldout/moe/compute/h200/stepfun-ai/Step-5-Preview/moe_kernel_only.csv
Cloud source: /mnt/codesign-exp/ycfeng/frontier/step5_profiling/item2b_h20032_decode_kernel_only_20261030_01/heldout/moe/compute/h200/stepfun-ai/Step-5-Preview/moe_kernel_only.csv
Restore destination: /data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20032_decode_kernel_only_20261030_01/artifacts/heldout/moe/compute/h200/stepfun-ai/Step-5-Preview/moe_kernel_only.csv
Size: 340517670
SHA-256: ab587f81473b6f92cd5d524ae8c8b1dce8c7439a872293add344864fe4db32bb
```

原 `collection.json` 记录完整 remote/local SHA-256 一致，原 collector 代码在两端全量 hash 断言通过后才写 receipt。本轮 held-out 全量本地 SHA-256 再次匹配；train 使用原已验证 hash `124e20f0f59e0124ef30e1cc6e6578b35bea1e8db43a9432627be1cd2f4ceab6`，其 inode/size/mtime/ctime 等 metadata 与 fit01 保留记录一致。SSH 只读身份和两个确切文件的 metadata：用户 `i-fengyicheng`，host `ycfeng`，size 匹配，remote mtime 均早于原收取完成。没有重算 remote hash，没有修改云端或上传副本。原云端内容完整性沿用已完成的全量校验，当前 metadata 检查不等同于重新证明当前全量内容。

| 验证 | 预期 | 本轮实际 | 结果 |
| --- | --- | --- | --- |
| 原 fit/support 生命周期 | 完成且 exit 0 | receipt 均符合；旧 PID3996963/971950 不存在 | PASS |
| 原始云端恢复凭据 | 确切路径、size、完整已验证 SHA-256 | 原 receipt + 本轮 local hash、remote metadata 匹配 | PASS |
| 删除前占用 | 无文件描述符引用，检查无权限遗漏 | root 只读复查与 unlink 前检查均 matches=0、denied=0 | PASS |
| 删除范围 | 1 个 held-out raw | journal 恰好 1 个 UNLINKED，路径不存在 | PASS |
| 保留文件 | 其他 scoped 文件、指定外部依赖 metadata 不变 | 264 个 scoped 文件；合计 334 个去重保留文件不变 | PASS |
| H20064 相关进程 | 不操作进程 | PID982724/3634682/2504783 均存在，cmdline/start ticks 匹配 | PASS |
| 边界 | 不重做 fit/support/CV，不改主文档或 Git | 无上述操作；旧删除重放=0、上传=0、云端变更=0 | PASS |

命令运行环境：cwd `/data/ycfeng/Frontier/.worktrees/step5-preview`，`/usr/bin/python3` 3.10.6；未使用 conda 模型运行环境。每个重命令设置 `ulimit -Sv 31457280` 并由 `timeout 60s` 限时；SSH 子调用 timeout 50 s，删除前只读进程扫描 timeout 30 s。

```bash
ulimit -Sv 31457280
timeout 60s python3 -B /data/ycfeng/tmp/d31_cleanup_completed_h20032_raw01/inspect.py
ulimit -Sv 31457280
timeout 60s python3 -B /data/ycfeng/tmp/d31_cleanup_completed_h20032_raw01/retire_heldout.py
```

以上是已完成操作记录，**不要重跑删除命令**。首次 inspect 在普通用户 `/proc` 可见性断言处退出 1，未删除文件；随后 `sudo -n /usr/bin/python3` 仅只读检查，245 个进程、零匹配、零拒绝。inspect 完成时复用已保存 remote metadata，没有再次 SSH 或 remote hash。原 SSH 完整 argv/stdin/result 在 `remote_metadata.json`，删除前 root 扫描的完整 argv 在 `deletion_receipt.jsonl`。环境发现 `python` 无入口后使用系统 `python3`，未安装或修改依赖。

证据目录：`/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_cleanup_followup_20261031/completed_h20032_raw01`。`inspection.json` 保留清单、历史 stat 匹配、恢复 mapping、源文件 hash 和过程快照；`collection_receipt.json` / `support_receipt.json` 保存原完成凭据；`source_use.json` 保存读取链路片段；`deletion_receipt.jsonl` / `result.json` 记录单次删除和保留验证。报告草稿同时放在 `/data/ycfeng/tmp/d31_cleanup_completed_h20032_raw01/test_report_2026-10-31_completed_h20032_raw01.md`。

check-progress 自检已完成：本轮四项均 PASS，D1–D7 CLEAR，S1–S6 未发现本轮范围内缺陷，Branch A。主线 review 文档由主 agent 更新，本轮不评价或修改其任务状态。此次有限检查到此结束；没有其他已确认可退役的大文件。
