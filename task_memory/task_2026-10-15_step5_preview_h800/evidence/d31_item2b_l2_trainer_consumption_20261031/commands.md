# Exact L2 consumption commands

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | Preserve the actual bounded trainer, cache/query, and retention commands with their observed exit outcomes. |

Working directory: `/data/ycfeng/Frontier/.worktrees/step5-preview`. Shell: zsh. The three family commands are separate invocations; both KERNEL_ONLY commands run concurrently after PREFILL CUDA_EVENT begins. The main native work continues independently.

Each trainer command uses the following exact resource/environment prefix:

```sh
ulimit -Sv 31457280
timeout 60s env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-preview OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=/data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01 /data/ycfeng/envs/frontier-py310/bin/python task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_item2b_l2_trainer_consumption_20261031/consume_l2.py --role PREFILL --method CUDA_EVENT > /data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01/PREFILL_CUDA_EVENT.stdout.log 2> /data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01/PREFILL_CUDA_EVENT.stderr.log
```

The following subsequent wrapper assignment is the preserved failure; it runs after the completed trainer:

```sh
status=$?
```

Observed wrapper error: `zsh:236: read-only variable: status`. Python exit not captured; all actual training calls and the final trainer summary pass. No rerun is performed.

The two KERNEL_ONLY commands use a task-specific exit variable and both record exit 0:

```sh
ulimit -Sv 31457280
timeout 60s env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-preview OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=/data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01 /data/ycfeng/envs/frontier-py310/bin/python task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_item2b_l2_trainer_consumption_20261031/consume_l2.py --role PREFILL --method KERNEL_ONLY > /data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01/PREFILL_KERNEL_ONLY.stdout.log 2> /data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01/PREFILL_KERNEL_ONLY.stderr.log
task_exit=$?
print "$task_exit" > /data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01/PREFILL_KERNEL_ONLY.exit.txt
```

```sh
ulimit -Sv 31457280
timeout 60s env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-preview OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=/data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01 /data/ycfeng/envs/frontier-py310/bin/python task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_item2b_l2_trainer_consumption_20261031/consume_l2.py --role DECODE --method KERNEL_ONLY > /data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01/DECODE_KERNEL_ONLY.stdout.log 2> /data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01/DECODE_KERNEL_ONLY.stderr.log
task_exit=$?
print "$task_exit" > /data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01/DECODE_KERNEL_ONLY.exit.txt
```

The cache/query command exits 0; its individual fail-closed queries are retained rather than treated as a passing readiness gate:

```sh
ulimit -Sv 31457280
timeout 60s env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-preview OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=/data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01 /data/ycfeng/envs/frontier-py310/bin/python task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_item2b_l2_trainer_consumption_20261031/query_l2.py > /data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01/query.stdout.log 2> /data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01/query.stderr.log
task_exit=$?
print "$task_exit" > /data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01/query.exit.txt
```

The scoped evidence-retention command exits 0. It verifies exact consumed indices/tokens, paired identities, all eight original/candidate file checksums, and the 169-observation disposition before copying only selected small evidence; fitted cache files are not copied.

```sh
ulimit -Sv 31457280
timeout 60s env PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_item2b_l2_trainer_consumption_20261031/retain_results.py
```

Each family's `predictor_config.json` contains the exact minimal configuration. Actual estimator parameters, including the native single-row estimator defaults, are in `fits.json`. Original inputs remain intact; each trainer script refuses to recreate an existing family output directory.
