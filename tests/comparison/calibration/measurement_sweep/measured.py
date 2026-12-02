"""Read a complete worker publication, checking its receipts against the registered calls."""

from collections import Counter
import json

import numpy as np
import pandas as pd

from frontier.moe_load_imbalance import block_size_m_for_tokens
from frontier.operator_work.attention import attention_work_of_profiling_rows
from frontier.operator_work.grouped_gemm import (
    LOCAL_PADDED_ROWS_COLUMN,
    grouped_gemm_lane_work_of_profiling_rows,
    num_tokens_post_padded,
)
from frontier.profiling.common.repeated_timing import check_repeated_timing
from frontier.profiling.moe.route_sweep import expert_ids, route_identity
from tests.comparison.calibration.measurement_sweep import tables as t


def publication(directory):
    plan = json.loads((t.PLANS / "job.json").read_text())
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        (directory / "COMPLETE").read_text().strip() != "status=0"
        or manifest["status"] != 0
        or json.loads((directory / "profiling_plan.json").read_text()) != plan
    ):
        raise ValueError("Publication is incomplete, failed, or used a different job plan")
    if manifest["environment"]["devices"] != ["NVIDIA H200"]:
        raise ValueError("Expected one NVIDIA H200")
    results = manifest["invocations"]
    if [r["name"] for r in results] != [i["name"] for i in plan["invocations"]]:
        raise ValueError("Invocation receipts do not match the plan")
    for result, invocation in zip(results, plan["invocations"]):
        (receipt,) = result["csvs"]
        args = invocation["args"]
        family = invocation["module"].split(".")[-2]
        suffix = "_kernel_only" if args[args.index("--profile_method") + 1] == "kernel_only" else ""
        expected_path = (
            f"out/{result['name']}/compute/h200/{args[args.index('--models')+1]}/{family}{suffix}.csv"
        )
        if (
            receipt["path"] != expected_path
            or result["returncode"] != 0
            or receipt["rows"] != invocation["expected_rows"]
            or t.sha256((directory / receipt["path"]).read_bytes()).hexdigest() != receipt["sha256"]
        ):
            raise ValueError(f"Invalid CSV receipt: {result['name']}")
    return {r["name"]: directory / r["csvs"][0]["path"] for r in results}


def read_measured(path, setting, plan):
    frame = pd.read_csv(path, low_memory=False)
    ep = setting["ep"]
    if (
        len(frame) != setting["rows"]
        or set(frame.measurement_type) != {setting["method"].upper()}
        or set(frame[t.instrument.TENSOR_PARALLEL]) != {setting["tp"]}
    ):
        raise ValueError(f"Wrong row count, TP or timing method: {path}")
    if not ep:
        expected = {row["sweep_row_id"]: row for row in plan["rows"]}
        if Counter(frame.sweep_row_id) != Counter(expected.keys()):
            raise ValueError("Missing, duplicate or unexpected attention row")
        for values in frame[["sweep_row_id", *t.LISTS]].itertuples(index=False, name=None):
            if t.attention_row(*(json.loads(v) for v in values[1:])) != expected[values[0]]:
                raise ValueError(f"Measured attention layout differs: {values[0]}")
        work = attention_work_of_profiling_rows(frame)
        written = [count for count in work if count in frame]
        if not np.array_equal(frame[written], work[written]):
            raise ValueError("Measured attention counts disagree with the row reader")
        frame = frame.assign(
            **work,
            identity=frame.sweep_row_id,
            size=[t.attention_geometry(expected[i])["size"] for i in frame.sweep_row_id],
        )
        ops = t.ATTENTION
    else:
        if set(frame.expert_parallel_size) != {ep} or frame[LOCAL_PADDED_ROWS_COLUMN].isna().any():
            raise ValueError("Missing profiled lane geometry")
        expected = {
            (route_identity(r["route_id"], ep, r["num_tokens"]), rank, role): r
            for r in plan["routes"]
            for role, rank in r["ranks"].items()
        }
        keys = list(zip(frame.route_identity, frame.moe_ep_rank, frame.rank_role))
        if Counter(keys) != Counter(expected.keys()):
            raise ValueError("A listed route is missing a rank, duplicated or mislabeled")
        for idx, key in enumerate(keys):
            row = frame.iloc[idx]
            route = expected[key]
            n = route["num_tokens"]
            k = int(row.router_topk)
            ids = expert_ids(route, int(row.num_experts), k)
            domain = np.bincount(ids.ravel(), minlength=int(row.num_experts))
            lane = domain.reshape(ep, -1)[key[1]]
            block = int(row[t.BLOCK_SIZE_M_COLUMN])
            if (
                block != block_size_m_for_tokens(setting["block_size_m_ranges"], n)
                or route["route_id"] != row.route_id
                or n != row.num_tokens
                or n * k != row.domain_routed_rows
                or lane.sum() != row.total_routed_tokens
                or num_tokens_post_padded(lane, block) != row[LOCAL_PADDED_ROWS_COLUMN]
                or num_tokens_post_padded(domain, block) != row[t.NUM_TOKENS_POST_PADDED_COLUMN]
            ):
                raise ValueError(f"Kernel counters or route identity disagree with {key}")
        work = grouped_gemm_lane_work_of_profiling_rows(frame)
        frame = frame.assign(
            identity=frame.route_identity,
            size=frame.num_tokens,
            num_tokens_post_padded=frame[t.NUM_TOKENS_POST_PADDED_COLUMN],
            local_padded_rows=work.local_padded_rows,
        )
        ops = (t.GEMM, t.SHUFFLE)
    for op in ops:
        check_repeated_timing(t.operator_rows(frame, op), op)
    return frame
