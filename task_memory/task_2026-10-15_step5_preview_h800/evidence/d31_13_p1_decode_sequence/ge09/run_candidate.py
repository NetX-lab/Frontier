"""Run the frozen Step workload runner with one admitted P1 candidate collective table.

Usage (cwd and PYTHONPATH at the frozen source):
    python run_candidate.py <candidate dp<N>/summary.csv> run --case ... --measured-collectives ...

The frozen runner prices measured collectives from
data/profiling/network/<network_device>/step5_tp<TP>_dp<DP>/summary.csv. This
wrapper substitutes only that path, after checking that the runner selected the
base table of the candidate's DP size; every other argument is the runner's own.
"""

from pathlib import Path
import sys

import tests.integration.step5_pd.frontier_workload as workload

candidate = Path(sys.argv.pop(1)).resolve(strict=True)
base_collective_args = workload.collective_args


def candidate_collective_args(network_device: str, tp: int, dp: int, measured: bool) -> list[str]:
    args = base_collective_args(network_device, tp, dp, measured)
    index = args.index("--measured_cc_backend_config_summary_csv_path") + 1
    base = workload.REPO / f"data/profiling/network/{network_device}/step5_tp{tp}_dp{dp}/summary.csv"
    if Path(args[index]) != base or candidate.parent.name != f"dp{dp}":
        raise ValueError(f"Candidate {candidate} does not replace the DP{dp} table {args[index]}")
    args[index] = str(candidate)
    return args


workload.collective_args = candidate_collective_args
sys.exit(workload.main())
