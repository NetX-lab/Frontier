"""Build the Item 5 runtime reference that the P1 admission (A4) compares against.

Usage: python build_runtime_reference.py <repository> <output JSON>

Item 5 queue01 recorded one runtime per rank for the DP4 job (32 ranks). Every
rank has the same collective_runtime_policy, so the DP4 reference is that policy
for 32 ranks. Item 5 had no DP2 job; the DP2 reference is the same policy for 16
ranks, which assumes the policy fields (versions, enabled communicators per
group, flags, vLLM and NCCL environment) do not depend on the DP size. A4 tests
that assumption on the measured DP2 job.
"""

import json
from pathlib import Path
import sys

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo))
from frontier.profiling.collectives.vllm_collective_benchmark import collective_runtime_policy

QUEUE01_PLAN = Path("/data/ycfeng/tmp/d31_item5_queue_20261029/scratch/artifacts/collectives/plan.json")
IMAGE = ("hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:"
         "f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee")
TP_SIZE = 8

plan = json.loads(QUEUE01_PLAN.read_text())
policies = [collective_runtime_policy(rank["runtime"]) for rank in plan["per_rank_runtime"]]
distinct = {json.dumps(policy, sort_keys=True) for policy in policies}
if len(policies) != 4 * TP_SIZE or len(distinct) != 1:
    raise ValueError(f"Expected one policy over 32 ranks, found {len(distinct)} over {len(policies)}")
if plan["config"]["engine"]["data_parallel_size"] != 4:
    raise ValueError("Item 5 queue01 is not the DP4 job")
policy = policies[0]
reference = {f"dp{dp}": dict(image=IMAGE, communicator_selection=[policy] * (dp * TP_SIZE))
             for dp in (4, 2)}
reference["provenance"] = dict(
    source=str(QUEUE01_PLAN), source_ranks=len(policies), distinct_policies=len(distinct),
    dp4="measured: Item 5 queue01 DP4 job, all 32 ranks",
    dp2="inferred: the same policy for 16 ranks; Item 5 had no DP2 job")
Path(sys.argv[2]).write_text(json.dumps(reference, indent=2) + "\n")
print(json.dumps({key: len(value["communicator_selection"]) for key, value in reference.items()
                  if key != "provenance"}))
