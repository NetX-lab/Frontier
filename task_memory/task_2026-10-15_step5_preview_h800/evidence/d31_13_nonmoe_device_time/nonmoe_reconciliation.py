"""Diagnostic only (D31.13 follow-up 2): native vs Frontier decode step by kernel class.

Usage: nonmoe_reconciliation.py --native <blocks json> <tp_ar json> --frontier <frontier_steps json> <size key>
       [--native ... --frontier ...] --output <json>

Each --native / --frontier pair is one comparison column: the native per-block attribution of a
trace window (native_block_attribution.py) with its TP all-reduce durations
(tp_all_reduce_durations.py), and the Frontier step medians (frontier_step_attribution.py) for one
size key such as `9:no_host_delay`. Steps with the KV-block zeroing host delay are left out on the
Frontier side: the native block body is device time only.

Classes (ms per step). Native values come from the kernels of the named blocks; Frontier values
from the named stage components and wave operators.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

NORM = "rms_normRMSNormKernel"
RESIDUAL_ADD = "_add_fp32"
ROUTER_GEMM = "fp32_router_gemm_kernel"
DISPATCH_QUANT = "per_token_group_quant_8bit"
LARGE_GAP_US = 20.0
NON_MOE_BLOCKS = ("embedding", "attention_swa", "attention_dsa", "dense_mlp", "shared_expert",
                  "moe_pre_dispatch", "moe_post_combine", "tail_logits")

# Class -> Frontier terms (stage components are `stage:<name>`, wave operators `<phase>:<name>`).
FRONTIER_TERMS = {
    "attention_layer_kernels": ("stage:step5_layer_e2e",),
    "input_norm": ("stage:attn_norm_time",),
    "residual_add_or_ffn_merge": ("post_combine:step5_ffn_merge",),
    "shared_expert_compute": ("pre_dispatch:post_attention_layernorm", "pre_dispatch:share_expert_up_proj",
                              "pre_dispatch:share_expert_act", "pre_dispatch:share_expert_down_proj"),
    "router_gemm": ("pre_dispatch:moe_gating_linear",),
    "routing_chain": ("pre_dispatch:moe_gating_routing_topk",),
    "dispatch_fp8_quant": (),
    "dense_mlp_compute": ("stage:mlp_norm_time", "stage:mlp_layer_up_proj_execution_time",
                          "stage:mlp_layer_act_execution_time", "stage:mlp_layer_down_proj_execution_time"),
    "logits_tail_compute": (),
    "tp_all_reduce": ("stage:attention_all_reduce_time", "stage:mlp_all_reduce_time",
                      "pre_dispatch:share_expert_tensor_parallel_allreduce",
                      "post_combine:moe_tensor_parallel_allreduce"),
    "tp_exit_skew": (),
    "idle_layer0_pause": (),
    "idle_between_kernels": ("stage:kernel_gap_time", "gap:pre_dispatch", "gap:post_combine"),
    "moe_dispatch": ("phase:dispatch",),
    "moe_expert": ("phase:routed_compute",),
    "moe_combine": ("phase:combine",),
}


def kernel_sum(block: dict, predicate) -> float:
    return sum(ms for name, (ms, _) in block["kernels_ms"].items() if predicate(name))


def native_classes(blocks_path: Path) -> tuple[dict, float]:
    data = json.loads(blocks_path.read_text())
    summary = data["summary"]
    blocks = summary["blocks"]
    attention = [blocks["attention_swa"], blocks["attention_dsa"]]
    pre = blocks["moe_pre_dispatch"]
    non_moe = [blocks[name] for name in NON_MOE_BLOCKS]
    # Gaps above LARGE_GAP_US in the SWA attention block: the per-step pause in layer 0.
    pause = sum(gap[2] for record in data["records"] for gap in record["large_gaps"]
                if gap[1] == "attention_swa") / len(data["records"]) / 1000
    classes = {
        "attention_layer_kernels": sum(kernel_sum(b, lambda n: NORM not in n and RESIDUAL_ADD not in n)
                                       for b in attention),
        "input_norm": sum(kernel_sum(b, lambda n: NORM in n) for b in attention),
        "residual_add_or_ffn_merge": sum(kernel_sum(b, lambda n: RESIDUAL_ADD in n) for b in attention),
        "shared_expert_compute": kernel_sum(blocks["shared_expert"], lambda n: True),
        "router_gemm": kernel_sum(pre, lambda n: ROUTER_GEMM in n),
        "routing_chain": kernel_sum(pre, lambda n: ROUTER_GEMM not in n and DISPATCH_QUANT not in n),
        "dispatch_fp8_quant": kernel_sum(pre, lambda n: DISPATCH_QUANT in n),
        "dense_mlp_compute": kernel_sum(blocks["dense_mlp"], lambda n: True),
        "logits_tail_compute": kernel_sum(blocks["tail_logits"], lambda n: True),
        "tp_all_reduce": sum(b["tp_all_reduce_ms"] for b in non_moe),
        "tp_exit_skew": sum(b["tp_exit_skew_ms"] for b in non_moe),
        "idle_layer0_pause": pause,
        "idle_between_kernels": sum(b["idle_ms"] for b in non_moe) - pause,
        "moe_dispatch": blocks["moe_dispatch"]["total_ms"],
        "moe_expert": blocks["moe_expert"]["total_ms"],
        "moe_combine": blocks["moe_combine"]["total_ms"],
    }
    return classes, summary["body_ms"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", nargs=2, type=Path, action="append", required=True)
    parser.add_argument("--frontier", nargs=2, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.native) != len(args.frontier):
        raise ValueError("Each --native needs one --frontier")
    columns = []
    for (blocks_path, tp_path), (frontier_path, size) in zip(args.native, args.frontier):
        native, body = native_classes(blocks_path)
        frontier_median = json.loads(Path(frontier_path).read_text())["sizes"][size]["median"]
        frontier = {name: sum(frontier_median.get(term, 0.0) for term in terms)
                    for name, terms in FRONTIER_TERMS.items()}
        unmatched = (frontier_median["step_ms"] - frontier_median["outside_waves_ms"]
                     + frontier_median["stage_scalar:total_time_ms"] - sum(frontier.values()))
        tp = json.loads(tp_path.read_text())["blocks"]
        columns.append({
            "native": blocks_path.stem, "frontier_size": size, "classes": {
                name: {"native": native[name], "frontier": frontier[name],
                       "native_minus_frontier": native[name] - frontier[name]} for name in FRONTIER_TERMS},
            "native_body_ms": body, "native_tail_ms": body - sum(native.values()),
            "frontier_device_ms": frontier_median["step_ms"] - frontier_median["outside_waves_ms"]
            + frontier_median["stage_scalar:total_time_ms"],
            "frontier_unmatched_ms": unmatched,
            "native_tp_all_reduce_per_call_us": {block: {key: row[key]["mean"] for key in
                                                         ("last_entry_us", "mean_over_ranks_us", "entry_spread_us")}
                                                 for block, row in tp.items()},
        })
    args.output.write_text(json.dumps({"diagnostic_only": True, "columns": columns}, indent=1) + "\n")
    header = "".join(f"{c['native'][-4:] + ' vs ' + c['frontier_size'].split(':')[0]:>27}" for c in columns)
    print(f"{'class (ms per step)':28}{header}")
    print(f"{'':28}" + "".join(f"{'native':>9}{'frontier':>9}{'diff':>9}" for _ in columns))
    groups = {"non_moe": [n for n in FRONTIER_TERMS if not n.startswith("moe_")],
              "moe": [n for n in FRONTIER_TERMS if n.startswith("moe_")]}
    for group, names in groups.items():
        for name in names:
            print(f"{name:28}" + "".join(
                f"{c['classes'][name]['native']:9.3f}{c['classes'][name]['frontier']:9.3f}"
                f"{c['classes'][name]['native_minus_frontier']:9.3f}" for c in columns))
        total = [(sum(c["classes"][n]["native"] for n in names), sum(c["classes"][n]["frontier"] for n in names))
                 for c in columns]
        print(f"{'total ' + group:28}" + "".join(f"{a:9.3f}{b:9.3f}{a - b:9.3f}" for a, b in total))
    print(f"{'native tail after last TP':28}" + "".join(f"{c['native_tail_ms']:9.3f}{'':18}" for c in columns))
    print(f"{'device body':28}" + "".join(
        f"{c['native_body_ms']:9.3f}{c['frontier_device_ms']:9.3f}{c['native_body_ms'] - c['frontier_device_ms']:9.3f}"
        for c in columns))
    print(f"{'frontier unmatched terms':28}" + "".join(f"{'':9}{c['frontier_unmatched_ms']:9.3f}{'':9}" for c in columns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
