# vLLM 0.10.2 / H200：两种模拟器方法对同一批 GroupedGEMM 真值的预测

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-25 | First paired holdout on archived four-kernel measurements; verified the prospective whole-call routing design on CPU. |

**结论。** 固定 113 条标定数据时，训练路由的选择既影响精度，也显著影响 LLMServingSim native 能回答多少问题。均衡训练下，共同测试集主要是均衡路由，未见一个估计器在误差指标上全面占优。等预算换入随机路由后，native 在能覆盖的 577 条上误差最小；Frontier 两种表示覆盖更广。不能据此推断谁对完整 expert 区域、强热点、真实模型路由或其他设备更准。

## 同条件对照

[输入 CSV](../task_2026-09-27_pr_stack_vllm_e2e_accuracy_gate/calibration/e2e_profiling/tables/e2e-h200-t42-c6-20261010b/Qwen3-235B-A22B/moe_kernel_only.csv) 与[发布收据](../task_2026-09-27_pr_stack_vllm_e2e_accuracy_gate/calibration/e2e_profiling/tables/e2e-h200-t42-c6-20261010b/Qwen3-235B-A22B/merge_receipt.json)一致，SHA-256 `3c4354dbbf41d56b7e1f17b2fe29ef51bfb33ea0538906313e7356ebc4cc08aa`。收据保留原时间，后续复测补入 block ranges；不是两份独立测试集。版本依据：[采集 launcher 的 v0.10.2 镜像](../task_2026-09-27_pr_stack_vllm_e2e_accuracy_gate/calibration/e2e_profiling/launcher/submit_e2e_profiling.py)、[H200 C6 采集参数](../task_2026-09-27_pr_stack_vllm_e2e_accuracy_gate/calibration/e2e_profiling/profiling_plan_h200_c6.json)与[归档](../task_2026-10-10_cloud_pr_review_execution/test_report_2026-10-10_x2_regate.md)。一张 H200 上模拟 Qwen3-235B-A22B BF16、TP1/EP4 rank 0；四个 kernel：两次 expert GEMM、激活、本地求和。每条取 20 次计时的中位数。CSV 中的 `vllm_fused` 标签不足以证明测了完整公开调用；[算子实现](../../frontier/profiling/moe/moe_vllm_kernel.py)在四个 kernel 前单独对齐。

451 个不同 N，各有 balanced 和随机 uniform（seed 0）各一行。在查看本轮预测误差前按 N 固定切分：[方案](plan.md)。113 个 N 各取一行训练，另 113 行不用；338 个未用于训练的 N 各测两行，共 676 条。主实验用 113 条 balanced；补充实验用 57 条 balanced + 56 条 uniform。四个最大长度探针样本包含在 676 内。原生采样器会独立扫 A/M，此处有意统一训练表，不代表原生采表策略的覆盖率。使用每个样本已有的路由特征，不比较路由预测误差。14 个特征并非 14 个独立变化轴：本机型的多个结构特征恒定。

下表 MAE 单位 µs，百分数均取绝对误差。**同一策略下三列误差只在三方都返回的行上计算**；coverage 分母始终是 676。WAPE = Σ|预测−实测| / Σ实测。

| 训练策略 | 方法 | 覆盖 | 共同点数 | MAE µs | 中位 APE | P90 APE | WAPE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全 balanced | native `(N,A,M)` | 273/676 | 273 | 22.55 | 0.40% | 1.79% | 0.66% |
| 同上 | Frontier 14 特征 | 676/676 | 273 | 20.14 | 0.50% | 1.64% | 0.59% |
| 同上 | Frontier 2 特征 | 672/676 | 273 | 26.12 | 0.53% | 1.61% | 0.76% |
| 等预算混合 | native `(N,A,M)` | 577/676 | 577 | 28.82 | 0.55% | 2.04% | 0.91% |
| 同上 | Frontier 14 特征 | 676/676 | 577 | 45.58 | 0.89% | 2.88% | 1.44% |
| 同上 | Frontier 2 特征 | 672/676 | 577 | 43.27 | 0.80% | 2.28% | 1.36% |

**覆盖原因。** 均衡训练时 native 的正负载训练坐标只张成一个平面；401 条测试路由在平面之外，另 2 条在平面内但超出凸包。273 条可预测点中，270 条 balanced，只有 3 条 uniform。混合训练后，native 返回 269 条 balanced 和 308 条 uniform，剩下 99 条在凸包外。四种 Frontier 拟合（主/补 × 14/2）分别精确命中 33/32 和 16/16 条，其他返回值来自 RF。14 特征覆盖全部测试点，包括高端训练范围外的两种 N；这四行的中位 APE 为 1.99%（主）/3.25%（补），不可外推为域外保证。2 特征均拒绝这四行，因为训练范围只到 N=32256，无法为 32512、32768 取得合法 block size。Native 可预测行均为插值，无精确命中。

| 分层（两种路由合并时按 N 划分） | 主实验共同点数 | 主实验中位 APE：native / 14 / 2 | 混合实验共同点数 | 混合实验中位 APE：native / 14 / 2 |
| --- | ---: | --- | ---: | --- |
| balanced | 270 | 0.39 / 0.49 / 0.53% | 269 | 0.56 / 0.92 / 0.79% |
| uniform | 3 | 2.71 / 2.75 / 2.75% | 308 | 0.53 / 0.88 / 0.80% |
| N ≤128 | 4 | 0.68 / 1.80 / 1.03% | 6 | 0.52 / 0.35 / 0.94% |
| 129–2048 | 79 | 0.60 / 0.57 / 0.54% | 197 | 0.58 / 0.83 / 0.78% |
| >2048 | 190 | 0.31 / 0.44 / 0.50% | 374 | 0.55 / 0.94 / 0.81% |

**各方法自己有答案的点**（不作同样本排名），按 native / 14 / 2 顺序：主实验 MAE **22.55 / 45.42 / 47.60 µs**，P90 APE **1.79 / 3.74 / 3.76%**；补充实验 MAE **28.82 / 43.85 / 39.14 µs**，P90 APE **2.04 / 3.19 / 2.45%**。单行 20 次测量的 std/median 在 676 条上中位 **0.31%**、P90 **1.10%**，不是预测误差或中位数置信区间。共同样本按 N 成组有放回重采样（2,000 次、numpy seed=0）：`MAE(native)−MAE(14/2)` 的描述性 95% 区间，主实验 **[−0.86,5.83] / [−8.07,0.83] µs**；补充实验 **[−21.76,−12.19] / [−20.04,−9.09] µs**。固定网格、单路由种子、相邻长度相关，不把这些区间解释为生产负载总体的置信度。

**输入信息丢失的实测例子。** N=800 的两条路由都激活 32 个本地 experts、各有 1600 个本地 assignments，实测 **600.898 → 625.252 µs**，差 **24.354 µs**（单行 std 分别 3.087、2.164 µs）。补充训练的 native 对两者都给 **613.603 µs**；14 特征为 **608.665 → 616.392 µs**，2 特征为 **609.172 → 616.741 µs**。该对的全局 padded 数是 8192/8512；两种 Frontier 能区分输入，但只解释了部分差异。另一个真实碰撞 N=224，两条的 padded 数也相同（8192），2 特征也不能区分；实测差 3.728 µs，小于两条各自 std。前者的远端路由和权重也可能不同，不能单独归因为本地 skew；Ticket 02 固定这两个变量。

## Reproduction and checks

From `/data/ycfeng/Frontier`, `/usr/bin/python3` 3.10.6; NumPy 1.24.3, SciPy 1.10.1, pandas 2.0.1, sklearn 1.2.2. No GPU or external checkout execution. The CPU comparison used Frontier's feature list and block-range accessor, train-only exact-key means, a stated valid RF configuration and a numerical implementation of upstream's positive-work native rule. It did not run either full simulator or claim the 0.31 native profiler supports 0.10.2 unmodified.

```bash
src=task_memory/task_2026-09-27_pr_stack_vllm_e2e_accuracy_gate/calibration/e2e_profiling/tables/e2e-h200-t42-c6-20261010b/Qwen3-235B-A22B/moe_kernel_only.csv
out=task_memory/task_2026-11-25_grouped_gemm_accuracy_comparison/holdout.csv
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 tests/comparison/calibration/grouped_gemm_holdout.py "$src" "$out"
sha256sum "$src"
```

- **PASS**: table hash matches receipt; all 902 rows have 4 kernels, 20 repeats and one deployment identity. Balanced training rows pass a sum-of-squares check that positive per-expert counts differ by at most 1. Unused training-length routes never enter the fit or blind scoreboard. [Per-point actual/predicted values, both errors, mode/refusal, coverage](holdout.csv). All observed labels are positive.
- **PASS**: native numerical parity against the read-only 0.31 published RTX example ([source and recipe](../task_2026-11-24_reviewer_moe_comm_questions/llmservingsim_grouped_gemm_comparison.md)): exact 38.625 µs at (8,4,8), interpolated 148.854 µs at (6,21,24), refusal at (4097,64,16388). These numbers are algorithm checks only, not H200 evaluation rows.
- **PASS (geometry only)**: the CPU check below expands all 54 routes for Ticket 02. All 6 paired coordinates are in the native hull, both probes are outside. For `(N,A)=(32,24)` balanced/moderately hot have different local histograms but identical global padded counts; the other 5 pairs cross a padding boundary under the archived B(N). This is a preregistration check, not a new timing result.

```python
# Run from repo root with: PYTHONPATH=. python3 -B -
from itertools import product
import numpy as np
from scipy.spatial import Delaunay
from frontier.moe_load_imbalance import num_tokens_post_padded
train = list(product([16,64,256,1024], [8,16,24,32], [2,6]))
alt = [p for p in train if p[1:] in {(8,2),(16,6)}]
blind = list(product([32,128,512], [12,24], [4]))
probes = [(128,4,2),(1536,24,4)]
coords = lambda rows: np.array([(n,a,n*r) for n,a,r in rows])
tri = Delaunay(coords(train))
assert (tri.find_simplex(coords(blind)) >= 0).all() and (tri.find_simplex(coords(probes)) < 0).all()
def hist(n,a,r,hot):
    counts = np.zeros(128, int)
    for t in range(n):
        concentrated = hot and ((n,a,r) != (32,24,4) or t < 8)
        local = ([*range(r-1),r-1+t%(a-r+1)] if concentrated else [(r*t+j)%a for j in range(r)])
        ids = local + [32+((8-r)*t+j)%96 for j in range(8-r)]
        assert len(set(ids)) == 8 and min(ids) >= 0 and max(ids) < 128
        counts[ids] += 1
    assert counts.sum()==8*n and counts[:32].sum()==n*r and (counts[:32]>0).sum()==a and max(counts)<=n
    return counts
for p in train+probes: hist(*p,False)
for p in alt: hist(*p,True)
equal = []
for n,a,r in blind:
    x,y = [hist(n,a,r,b) for b in [False,True]]
    assert (x[32:]==y[32:]).all() and (x[:32]!=y[:32]).any()
    b = 16 if n<=32 else 64  # The archived H200 C6 B(N); verify again at runtime.
    if num_tokens_post_padded(x,b)==num_tokens_post_padded(y,b): equal.append((n,a))
assert equal==[(32,24)] and len(train)+len(alt)+2*len(blind)+len(probes)==54
```
