# D31 / Step5 storage cleanup — 2026-10-31

## Modification History

| 日期 | 修改 |
| --- | --- |
| 2026-10-31 | 完成限定旧测试文件清理；记录精确删除、云归档恢复、保留验证和磁盘变化。 |

## 结果与范围

PASS。实际删除 **288 个旧测试 ledger**，共 **2,562,328,038 logical bytes**；按每个文件删除前的 `st_blocks × 512`、且 `st_nlink=1`，释放 **2,563,031,040 allocated bytes**（2.3870 GiB）。仅删除下列三个目录中 ≥1 MiB、位于 `cases/.../metrics/` 的 `.jsonl` 文件；没有删除目录。

| `/data/ycfeng/tmp/` 下的目录 | 删除文件 | Logical bytes | Allocated bytes | 决定依据 |
| --- | ---: | ---: | ---: | --- |
| `d31_fidelity_dbc` | 96 | 854,109,346 | 854,343,680 | 已被 fresh dbc2 替代，不再需要 |
| `d31_fidelity_da` | 96 | 854,109,346 | 854,343,680 | 已完成；与旧云归档 member 完全一致 |
| `d31_fidelity_dbc2` | 96 | 854,109,346 | 854,343,680 | 已完成；与旧云归档 member 完全一致 |

归属和授权：`requirements.md:117–121` 的 2026-10-30 storage 决策，以及本轮用户明确要求的限定并行清理。`test_report_2026-10-26_profiler_mixed_padded_rows.md:74–76` 明确记录 `d31_fidelity_dbc` 由于复制 baseline 的 `output_dir` 而产生 77 个配置差异，已被 fresh `d31_fidelity_dbc2` 替代；同一报告第58行记录 fresh 77/77 identical。`test_report_2026-10-26_measured_attention_category.md:41` 记录 `d31_fidelity_da` 77/77 identical。旧测试结果、比较 JSON、指标 CSV/JSON、run.log 均保留。

主线程提交核对：`f289486047c14a7ab264cae508d6250855abf374`。本轮只写本报告及 `evidence/d31_storage_cleanup_20261031/`；没有修改共享 plan/progress/summary/handoff/requirements，没有 stage/commit，没有 GPU/platform 操作或新上传。

## 删除与保留证据

- 精确 unused 删除清单：`evidence/d31_storage_cleanup_20261031/obsolete_deleted_files.jsonl`；计划和结果分别为 `obsolete_deletion_plan.json`、`obsolete_deletion_receipt.json`。
- 精确 archived duplicate 删除清单：`archived_deleted_files.jsonl`；计划和结果分别为 `archived_deletion_plan.json`、`archived_deletion_receipt.json`。
- 每个文件删除前检查原始 inode/device、size、mtime、ctime、regular-file 类型、单 hard link、无 symlink 路径，并以参数数组执行 `rm -- <exact-file>`。所有288个删除路径均已复查不存在。
- 两次紧邻删除的 root 只读 `/proc` 快照均无权限遗漏，且三个旧测试根目录没有活跃 cwd、command input、open file 或 mapped file 引用。证据：`active_references_before_obsolete_delete.json`、`active_references_before_archived_delete.json`。只记录路径，不读取环境变量、凭据或完整命令行。
- 原有204个 ≥1 MiB run.log，合计 **1,502,345,290 bytes**，其 inode、size、mtime、ctime 与扫描前一致。三个旧测试目录仍有927个 summary/comparison/request CSV/system JSON 文件；目录和缓存未删除。
- `d31_direct_profiling_20261031_01`、`d31_l2_linear_20261030_01`、`d31_h20032_supplement_20261030_01`、`d31_h20064_supplement_20261030_01`、`d31_inventory_20261030`、direct GPU 操作目录与 Item 2b 环境均存在，删除清单没有其中任何路径。`clean16d83e79`、predictor options、当前缓存、profiles 和所有 active source/stages 完全在删除 allowlist 之外。
- 最终核对：`final_verification.json`。没有 simulator code 变化，因此没有重跑 simulator tests。

初始 metadata 清单只遍历有精确 task 文件路径引用的 D31 目录；59个无明确归属引用的 D31 根目录未遍历。按用户后续要求，后续清理限定为以上三个已确认旧测试目录，不再扩展候选。

## 云归档复核和恢复

两个 completed fidelity 目录的192个待删 ledger，逐文件 SHA256 与旧归档 manifest 对应成员一致，总计1,708,218,692 local bytes。原归档已经存在，未新上传。

- SSH host：`shai-ycfeng`。
- SSH archive：`/mnt/ws-jfs/ycfeng/step5_archives/local_space_20261030_01/d31_item4_family_fidelity.tar.gz`。
- 对应 cloud archive：`/mnt/codesign-exp/ycfeng/step5_archives/local_space_20261030_01/d31_item4_family_fidelity.tar.gz`。
- Archive SHA256：`6721878d6761905deefec9a761623270f4ab47cf21d60da0374e7e60bea769c9`。
- Compressed bytes：63,899,798。
- 本轮远端重新核对：archive SHA256、gzip/tar 可读性、完整1065个 regular-file 成员、每个成员的 size 和 SHA256；全部 PASS，原成员共1,405,983,931 bytes。
- 本地原始 SHA256、inode/size/mtime/ctime 与 archive/member 恢复对应关系：`restoration_index.json`；该索引在删除前写入。
- 完整远端结果：`archive_verification_receipt.json`、`archive_verification_stdout.json`、`archive_verification_command.json`。

归档内的路径与本次删除的旧路径可能不同，恢复时使用 `restoration_index.json` 中的 exact member，并恢复到新的 scratch 目录。以下为一个成员的恢复示例，**未执行**：

```bash
mkdir -p /data/ycfeng/tmp/d31_storage_restore_20261031_01
ssh shai-ycfeng 'cat /mnt/ws-jfs/ycfeng/step5_archives/local_space_20261030_01/d31_item4_family_fidelity.tar.gz' | tar -xz -C /data/ycfeng/tmp/d31_storage_restore_20261031_01 d31_item4_family_fidelity/baseline/cases/pdaf_moe_online_ep2/metrics/phi_tiny_moe_instruct/online_serving/pdaf_moe_online_ep2/frontier_stage_batch_ledger.jsonl
```

96个 `d31_fidelity_dbc` ledger 是明确 superseded 的无用测试输出，本轮没有为它们建立恢复承诺；其结果和日志仍在本地。

## 环境、命令与验证

Host：`kun-workspace-vgen2`；shell：zsh；Python：`/usr/bin/python3`，3.10.6，GCC11.3.0。没有激活或修改 conda 环境。所有内存较重检查均使用 `ulimit -Sv 31457280`（30 GiB virtual-memory limit）和 `timeout 60s`。SSH远端验证也使用相同限制，只读取 `/mnt/ws-jfs/ycfeng/step5_archives/` 下的上述个人归档。

以下从 repo root 执行；脚本均保留在本轮 evidence 中：

```bash
ulimit -Sv 31457280
timeout 60s python3 task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_20261031/inspect_storage.py
timeout 60s sudo -n /usr/bin/python3 /data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_20261031/inspect_processes.py
timeout 60s python3 task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_20261031/delete_obsolete_fidelity.py
timeout 60s python3 task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_20261031/match_archived_files.py d31_fidelity_da
timeout 60s python3 task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_20261031/match_archived_files.py d31_fidelity_dbc2
timeout 60s python3 task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_20261031/verify_existing_archive.py
timeout 60s python3 task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_20261031/delete_archived_duplicates.py
timeout 60s python3 task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_20261031/verify_cleanup.py
```

`match_archived_files.py` 的两个最终目录检查并行；验证、索引写入、进程复查、删除依次执行。不要重新运行 deletion scripts：证据有原始 stat 和逐文件 journal，删除已经完成。

| 检查 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| Superseded output 删除 | 96个 exact ledger | 96个，854,109,346 logical /854,343,680 allocated bytes | PASS |
| Local/cloud 内容对应 | 每个待删 archived duplicate 有相同 SHA256 | 192/192，0 unmatched | PASS |
| Existing archive 完整性 | 1065个成员全部 size/hash 相同 | 1065/1065，archive SHA256 相同 | PASS |
| Archived duplicate 删除 | 192个 exact ledger | 192个，1,708,218,692 logical /1,708,687,360 allocated bytes | PASS |
| 删除后不存在 | 288/288 | 288/288 | PASS |
| 保留大日志不变 | 204个 run.log | 204/204原 inode/size/mtime/ctime 相同 | PASS |
| 活跃/保留路径隔离 | 0条删除路径位于保留根或cache | 0 | PASS |

观察到的辅助问题及处理：初次调用 `python` 返回127，改用已安装 python3；整批哈希扫描返回124（timeout60）且没有形成删除证据，随后改为两个单目录检查。单目录版本首次因 root 变量被 archive 名覆盖而产生0/0输出，随后直接修正变量并重新核验，得到每目录96/96；未据0/0结果删除文件。unused 删除脚本第一次误把包含 run.log 的164文件总数当成 JSONL count，断言失败且未删除，检查 exact suffix 后修正为96。这些辅助失败未触及活跃工作和cloud数据。

## 磁盘前后与限制

| 快照 | 时间 UTC / HKT | Available bytes | GiB |
| --- | --- | ---: | ---: |
| 本轮初始 | 2026-10-31T04:14:31.983303+00:00 / 2026-10-31 12:14:31 HKT | 180,736,647,168 | 168.3241 |
| 最终保留验证 | 2026-10-31T04:20:45.487018+00:00 / 2026-10-31 12:20:45 HKT | 183,701,295,104 | 171.0852 |

Shared filesystem available-byte 增量为2,964,647,936，不作为本轮独占释放空间。精确归因使用实际删除文件的 **2,563,031,040 allocated bytes**。两次删除前后瞬时磁盘快照另见各 deletion receipt；原始最终快照为 `disk_before.json` / `disk_after.json`。

保留输入的验证是删除 allowlist 隔离、完整进程路径可见性和删除后存在性；主线程可并行生成/修改 profiling outputs，因此本轮不声称 active trees 的整体 hash 不变。没有执行实际恢复提取；远端逐成员 SHA256 已证明恢复内容存在且一致。Storage PASS 不代表 profiling、D31覆盖或G/E数值 gate 接受。
