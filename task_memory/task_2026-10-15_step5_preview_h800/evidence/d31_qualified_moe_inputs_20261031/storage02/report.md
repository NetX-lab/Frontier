第六份 input 归档与闲置文件 cleanup 已完成，时间 2026-10-31T11:19:41.834270+00:00。

- 第六份 gzip：`/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/h200_64/decode/moe_kernel_only.csv.gz`，**1,152,427,928 bytes**，SHA256 `e584e06e00976cb40204e2fe979f29354199a97976192d984ea846bbdab86f14`。
- 通过 `ssh shai-ycfeng` 归档 input、receipt、consumer、完整 preparation 记录及恢复依赖：**41 个文件、1,169,520,697 bytes**，每个文件远端完整 SHA256 与本地一致。归档根：`/mnt/ws-jfs/ycfeng/frontier/step5_profiling/d31_qualified_moe_inputs_20261031_01`；第六份相对路径为 `h200_64/decode/moe_kernel_only.csv.gz`。
- [archive_receipt.json](/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/storage_archive02/archive_receipt.json) 给出所有归档的实际 local→SSH/cloud 路径。source 恢复文件保留原 basename；以此实际映射为准。
- 4 份原 raw 的既有云副本共 **7,948,419,436 bytes**，全部重新核验完整 SHA256，**未重新上传原 raw**。见 [raw_cloud_verification.json](/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/storage_archive02/raw_cloud_verification.json)。
- [restoration_index.json](/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/storage_archive02/restoration_index.json) 在删除前 fsync，随后上传到 `/mnt/ws-jfs/ycfeng/frontier/step5_profiling/d31_qualified_moe_inputs_20261031_01/storage_archive02/restoration_index.json`；475,269 bytes，SHA256 `eab5deff00ee26b79413401fe57b70f4353f3c0a24350ace05ef6b6830daf44d`。原 heldout 的完整云副本及 SHA 均在索引中，供未来设计会恢复；qualified gzip 不能恢复被剔除行或 heldout。

实际删除 **11 个文件**，合计 **9,409,227,940 逻辑 bytes / 9,409,253,376 allocated bytes**。

| 文件组 | 逻辑 bytes | allocated bytes |
| --- | ---: | ---: |
| original train | 6,055,587,904 | 6,055,591,936 |
| original heldout | 529,908,004 | 529,911,808 |
| width64 train | 1,287,191,905 | 1,287,192,576 |
| width64 heldout | 75,731,623 | 75,735,040 |
| width64 已完成的 7 份 admitted CSV | 1,460,808,504 | 1,460,822,016 |

完整精确路径、逐文件 `/bin/rm -- <path>`、时间与 inode/size 前置记录见 [deletion_receipt.json](/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/storage_archive02/deletion_receipt.json)、[deleted_files.jsonl](/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/storage_archive02/deleted_files.jsonl) 和恢复索引。旧 original 49 份 admitted 已由此前 cleanup 删除，本次未重复处理。

保留并核对：**6 份 active gzip**；168 个静态文件 metadata 未变，包含全部此次绑定的 geometry/context/evaluation/manifest、原 source 缓存及小型分析证据；381 个已记录 active fit 缓存文件仍存在。运行中的 fit 可以更新自己的 cache，因此这些动态文件只验证保留，不声称内容不变。其余 session、worktree、共享 raw 源不在删除名单。所有 compact evaluation/context/manifest 保留。

删除前 root `/proc` 检查时间 `2026-10-31T11:19:40.725265+00:00`，覆盖 473 个进程：候选文件、两个原 artifacts/analysis source 及原 exporter 引用 **0**，权限盲区 **0**。检查 cmdline 路径、fd、maps、cwd/exe；不读环境或凭据。删除全部发生在 snapshot 后 60 秒内。当前 H20064 supervisor3799811 和 H20032 supervisor3554247 在最终验证时仍存在，状态均 RUNNING；未等待 fit、未控制进程。

验证结果 **PASS**，见 [validation.json](/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/storage_archive02/validation.json)。执行方式：

```text
ulimit -Sv 31457280
/usr/bin/python3 -B storage_archive02/archive_followup.py prepare     # timeout 60s
/usr/bin/python3 -B storage_archive02/archive_followup.py archive     # timeout 1800s
/usr/bin/python3 -B storage_archive02/archive_followup.py verify-raw  # timeout 720s
/usr/bin/python3 -B storage_archive02/cleanup_followup.py index       # timeout 60s
/usr/bin/python3 -B storage_archive02/cleanup_followup.py remove      # timeout 90s
```

脚本绝对路径均在 `/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/storage_archive02`；实际 SSH argv/退出码/完整 hash 输出在 `commands.jsonl`。远端复用 storage01 的 `dd bs=8M | sha256sum`，hash 超时300秒；后台任务通过短轮询检查。Python：3.10.6 (main, Nov 14 2022, 16:10:14) [GCC 11.3.0]。只使用 `/data/ycfeng/tmp`，无 GPU 操作、重新测量、fit、支持重跑或主任务/core 文档编辑。

观察与限制：归档完整性和删除/保留结果已验证；无 reader 是本机时点证据，不能保证未来新启动的程序永不请求原路径。未来需要 raw 时，按索引下载至新的任务 scratch 路径，核对 bytes/SHA 后使用，禁止覆盖 active input。admitted CSV 是已完成拟合的派生副本，没有单独归档，也没有为了恢复而重新拟合。历史 manifest 的 PREPARED_NOT_EXPORTED、completion 中 raw_sources_preserved 是其写入时状态；最终 exporter/consumer 和本回执记录后续状态。D31.10、CV 拒绝及准入结论均不变。

执行中修正仅涉及 temp 回执脚本：prepare01/02 因 manifest 引用 repo 内 exporter 的路径边界断言失败，prepare03 使用精确路径后通过；index01 因 active fit 正在更新自身 cache 失败，index02 区分静态证据与动态保留缓存后通过。失败日志保留；此前没有删除。无云传输失败。
