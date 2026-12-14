# H200 registration: geometry, split sizes and run budget

Every row in the following census stands for two separate invocations, CUDA event and kernel-only. Historical event and kernel-only MoE row counts differ because the event files contain both `standalone_legacy` and `prefill_hot` gating contexts; the same route stays together in all folds. Inputs are under `data/profiling/vllm/v0.10.2/compute/h200/`.

| Model / setting | Old rows event/kernel | New rows per method | New identities | Train/blind: random 80% | Train/blind: random 20% | Train/blind: above size | Seconds event/kernel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen 235B attn TP2 | 35252/35252 | 480 | 480 | 392/88 | 103/377 | 227/253 | 33/48 |
| Qwen 235B attn TP8 | 35252/35252 | 480 | 480 | 392/88 | 103/377 | 227/253 | 33/48 |
| Qwen 235B MoE TP1 EP1 | 0/0 | 214 | 214 | 167/47 | 50/164 | 176/38 | 116/765 |
| Qwen 235B MoE TP1 EP2 | 0/0 | 428 | 214 | 362/66 | 84/344 | 352/76 | 116/765 |
| Qwen 235B MoE TP1 EP4 | 1804/902 | 428 | 214 | 348/80 | 92/336 | 352/76 | 73/398 |
| Qwen 235B MoE TP8 EP1 | 1548/774 | 214 | 214 | 170/44 | 49/165 | 192/22 | 44/131 |
| Qwen 235B MoE TP8 EP2 | 0/0 | 428 | 214 | 356/72 | 100/328 | 384/44 | 57/232 |
| Qwen 235B MoE TP8 EP4 | 0/0 | 428 | 214 | 346/82 | 104/324 | 384/44 | 57/232 |
| Qwen tiny attn TP1 | 35252/35252 | 480 | 480 | 392/88 | 103/377 | 227/253 | 33/48 |
| Qwen tiny MoE TP1 EP1 | 1804/902 | 160 | 160 | 125/35 | 33/127 | 122/38 | 40/121 |
| Qwen tiny MoE TP1 EP2 | 1804/902 | 320 | 160 | 276/44 | 70/250 | 244/76 | 50/211 |
| Qwen tiny MoE TP1 EP4 | 0/0 | 320 | 160 | 254/66 | 64/256 | 244/76 | 50/211 |
| Llama 7B attn TP1 | 35183/35183 | 480 | 480 | 392/88 | 103/377 | 227/253 | 34/49 |

Six more historical CSVs (`linear_op.csv` and `linear_op_kernel_only.csv` for each model) contain 387 rows per method on Llama TP1, 387 on tiny TP1, and 387 each at 235B TP1, TP2 and TP8 (3,870 linear rows total). They do not measure these operators. No linear run is scheduled.

Every attention setting has 18 single-prefill calls, 37 multi-request prefill calls, 14 decode-only calls, 160 mixed calls on fresh prefill and 251 mixed calls on cached prefill. In the order used by `AttentionWork`, the ranges start at zero:

| Work count | Old Qwen max | Old Llama max | New max |
| --- | --- | --- | --- |
| prefill_requests | 3 | 3 | 64 |
| query_tokens | 12288 | 12288 | 16384 |
| key_tokens | 12288 | 12288 | 262144 |
| query_key_pairs | 50331648 | 50331648 | 67108864 |
| causal_query_key_pairs | 25171968 | 25171968 | 65019904 |
| decode_requests | 64 | 64 | 64 |
| decode_context_tokens | 262080 | 254016 | 262080 |

MoE routing reaches 32,768 tokens (235B TP8: 16,384). Each token picks eight distinct experts. The MoE ranges below refer to single output rows, including the coldest lane. The source of `BLOCK_SIZE_M` is an H200 table at the same shape, or the pinned vLLM default for a BF16 shape with no H200 tuning file. The latter are **predictions of geometry** and must agree with the worker receipt. The revision and verified untuned shapes are in `reference_runs.json`; vLLM `try_get_optimal_moe_config` keys on `(local experts, partitioned expert width)`, and `get_default_config` selects 16 for N ≤ local experts, otherwise 64. The measured table retains the kernel’s actual value.

| Setting | Domain routed | Local routed | Active local experts | Local padded | Padding source | Rows balanced/skewed/edge/concentrated/frozen balanced/frozen hot |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen 235B MoE TP1 EP1 | 8–262144 | 8–262144 | 8–128 | 128–270208 | vLLM BF16 default | 85/73/1/1/40/14 |
| Qwen 235B MoE TP1 EP2 | 8–262144 | 0–262144 | 0–64 | 0–262144 | vLLM BF16 default | 170/146/2/2/80/28 |
| Qwen 235B MoE TP1 EP4 | 8–262144 | 0–262144 | 0–32 | 0–262144 | H200 table | 170/146/2/2/80/28 |
| Qwen 235B MoE TP8 EP1 | 8–131072 | 8–131072 | 8–128 | 128–147328 | H200 table | 82/76/1/1/40/14 |
| Qwen 235B MoE TP8 EP2 | 8–131072 | 0–131072 | 0–64 | 0–131072 | vLLM BF16 default | 164/152/2/2/80/28 |
| Qwen 235B MoE TP8 EP4 | 8–131072 | 0–131072 | 0–32 | 0–131072 | vLLM BF16 default | 164/152/2/2/80/28 |
| Qwen tiny MoE TP1 EP1 | 8–262144 | 8–262144 | 8–16 | 128–263104 | H200 table | 85/73/1/1/0/0 |
| Qwen tiny MoE TP1 EP2 | 8–262144 | 0–262144 | 0–8 | 0–262144 | H200 table | 170/146/2/2/0/0 |
| Qwen tiny MoE TP1 EP4 | 8–262144 | 0–131072 | 0–4 | 0–131072 | vLLM BF16 default | 170/146/2/2/0/0 |

Old ranges and exact known-padding coverage remain available separately. EP>1 uniform rows have no measured local padding. The new EP1 general routes include a maximal padding boundary and maximal concentrated load; at tiny EP4 only four distinct local IDs can be selected per token.

## Old and frozen split sizes

Counts below are rows (train/blind). Every identity has exactly one side per fold. The files are content-addressed by the first 16 hex characters of the SHA-256 of their CSV; `settings.json` names them. Dividing new MoE row counts by two above EP1 gives the number of routes on each side.

| Old setting | Timing | 80% | 20% | Above |
| --- | --- | --- | --- | --- |
| Qwen 235B attn TP2 | cuda_event | 28240/7012 | 7096/28156 | 11856/23396 |
| Qwen 235B attn TP8 | cuda_event | 28240/7012 | 7096/28156 | 11856/23396 |
| Qwen 235B attn TP2 | kernel_only | 28240/7012 | 7096/28156 | 11856/23396 |
| Qwen 235B attn TP8 | kernel_only | 28240/7012 | 7096/28156 | 11856/23396 |
| Qwen 235B MoE TP1 EP4 | cuda_event | 1448/356 | 384/1420 | 1292/512 |
| Qwen 235B MoE TP8 EP1 | cuda_event | 1210/338 | 286/1262 | 1292/256 |
| Qwen 235B MoE TP1 EP4 | kernel_only | 724/178 | 192/710 | 646/256 |
| Qwen 235B MoE TP8 EP1 | kernel_only | 605/169 | 143/631 | 646/128 |
| Qwen tiny attn TP1 | cuda_event | 28240/7012 | 7096/28156 | 11856/23396 |
| Qwen tiny attn TP1 | kernel_only | 28240/7012 | 7096/28156 | 11856/23396 |
| Qwen tiny MoE TP1 EP1 | cuda_event | 1414/390 | 330/1474 | 1292/512 |
| Qwen tiny MoE TP1 EP2 | cuda_event | 1474/330 | 386/1418 | 1292/512 |
| Qwen tiny MoE TP1 EP1 | kernel_only | 707/195 | 165/737 | 646/256 |
| Qwen tiny MoE TP1 EP2 | kernel_only | 737/165 | 193/709 | 646/256 |
| Llama 7B attn TP1 | cuda_event | 28186/6997 | 7081/28102 | 11856/23327 |
| Llama 7B attn TP1 | kernel_only | 28186/6997 | 7081/28102 | 11856/23327 |


| Frozen routes (by identity) | 80% | 20% | Above 192 |
| --- | --- | --- | --- |
| 1 | 42/12 | 17/37 | 29/25 |
| 2 | 43/11 | 7/47 | 29/25 |
| 4 | 47/7 | 14/40 | 29/25 |

## Learning curves

Entries are blind median absolute percentage error in percent; columns count **training identities**, before selecting rows for an active operator. The blind identities are fixed across columns. A budget is capped by the available old training identities. `learning_curves.json` gives actual identities, training rows and blind rows for every point. Each operator uses eight old settings.

| Old table | TP[,EP] | Operator | 32 | 64 | 128 | 256 | 384 | 512 | 768 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama 7B event | 1 | attn_decode | 4.560 | 2.739 | 2.220 | 1.978 | 1.624 | 1.469 | 1.291 |
| Llama 7B event | 1 | attn_prefill | 4.473 | 2.978 | 2.512 | 1.175 | 1.175 | 1.708 | 1.928 |
| Llama 7B kernel | 1 | attn_decode | 6.070 | 2.405 | 1.726 | 1.439 | 1.296 | 1.280 | 1.160 |
| Llama 7B kernel | 1 | attn_prefill | 1.584 | 0.847 | 0.659 | 0.473 | 0.439 | 0.425 | 0.409 |
| Qwen 235B event | 1,4 | moe_grouped_gemm | 3.492 | 1.445 | 1.077 | 0.842 | 0.678 | 0.660 | 0.684 |
| Qwen 235B event | 2 | attn_decode | 4.954 | 3.131 | 3.060 | 2.523 | 2.017 | 2.033 | 1.835 |
| Qwen 235B event | 2 | attn_prefill | 1.374 | 1.017 | 0.849 | 0.595 | 0.591 | 0.599 | 0.568 |
| Qwen 235B event | 8 | attn_decode | 4.828 | 3.605 | 3.533 | 3.186 | 2.672 | 2.774 | 2.463 |
| Qwen 235B event | 8 | attn_prefill | 1.522 | 1.327 | 0.943 | 0.819 | 0.722 | 0.720 | 0.694 |
| Qwen 235B event | 8,1 | moe_grouped_gemm | 1.956 | 1.041 | 0.666 | 0.710 | 0.780 | 0.906 | 0.853 |
| Qwen 235B kernel | 1,4 | moe_grouped_gemm | 3.907 | 1.545 | 1.094 | 0.863 | 0.601 | 0.651 | 0.573 |
| Qwen 235B kernel | 2 | attn_decode | 5.205 | 3.794 | 2.883 | 2.430 | 2.084 | 1.891 | 1.776 |
| Qwen 235B kernel | 2 | attn_prefill | 1.492 | 1.209 | 0.655 | 0.536 | 0.474 | 0.447 | 0.425 |
| Qwen 235B kernel | 8 | attn_decode | 4.990 | 4.553 | 3.476 | 3.288 | 2.972 | 2.953 | 2.844 |
| Qwen 235B kernel | 8 | attn_prefill | 1.926 | 1.586 | 1.069 | 0.832 | 0.777 | 0.711 | 0.684 |
| Qwen 235B kernel | 8,1 | moe_grouped_gemm | 3.389 | 1.469 | 0.925 | 0.800 | 0.778 | 0.885 | 0.974 |
| Qwen tiny event | 1 | attn_decode | 5.832 | 3.339 | 3.188 | 2.534 | 2.272 | 2.216 | 1.973 |
| Qwen tiny event | 1 | attn_prefill | 3.657 | 1.432 | 0.945 | 0.749 | 0.665 | 0.634 | 0.610 |
| Qwen tiny event | 1,1 | moe_grouped_gemm | 1.079 | 1.072 | 1.065 | 1.127 | 1.004 | 0.999 | 0.984 |
| Qwen tiny event | 1,2 | moe_grouped_gemm | 5.288 | 1.629 | 1.078 | 0.745 | 0.624 | 0.639 | 0.611 |
| Qwen tiny kernel | 1 | attn_decode | 4.454 | 3.738 | 3.204 | 2.470 | 2.379 | 2.378 | 2.250 |
| Qwen tiny kernel | 1 | attn_prefill | 1.559 | 1.190 | 0.592 | 0.547 | 0.496 | 0.468 | 0.434 |
| Qwen tiny kernel | 1,1 | moe_grouped_gemm | 1.182 | 0.913 | 1.008 | 0.972 | 0.892 | 0.925 | 0.864 |
| Qwen tiny kernel | 1,2 | moe_grouped_gemm | 6.702 | 1.956 | 1.124 | 0.921 | 0.809 | 0.768 | 0.745 |


| Median across settings | 32 | 64 | 128 | 256 | 384 | 512 | 768 | Chosen training budget |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| attn_decode | 4.972 | 3.472 | 3.124 | 2.496 | 2.178 | 2.124 | 1.904 | 384 |
| attn_prefill | 1.571 | 1.268 | 0.896 | 0.672 | 0.628 | 0.617 | 0.589 | 256 |
| moe_grouped_gemm | 3.441 | 1.457 | 1.071 | 0.852 | 0.779 | 0.826 | 0.799 | 128 |

## Smoke invocations

| First invocations, in order | Model, TP | Rows | Expected seconds | Hard cap (s) |
| --- | --- | --- | --- | --- |
| smoke-attention-cuda_event | Qwen3-235B-A22B, TP2 | 5 | 31 | 180 |
| smoke-attention-kernel_only | Qwen3-235B-A22B, TP2 | 5 | 31 | 180 |
| smoke-moe-cuda_event-ep1 | Qwen3-235B-A22B, TP1 | 3 | 32 | 180 |
| smoke-moe-cuda_event-ep4 | Qwen3-235B-A22B, TP1 | 6 | 31 | 180 |
| smoke-moe-kernel_only-ep1 | Qwen3-235B-A22B, TP1 | 3 | 41 | 180 |
| smoke-moe-kernel_only-ep4 | Qwen3-235B-A22B, TP1 | 6 | 36 | 180 |

The 26 full invocations and their individual times are in the first table. See `plans/job.json` for order, per-invocation timeouts, old wall seconds per row and old mean kernel milliseconds. The sum is 4,197 s for 9,748 rows including smoke. The sum of invocation timeouts is 17,272 s; add 300 s for environment setup and 300 s for publication for a job timeout of 17,872 s.
