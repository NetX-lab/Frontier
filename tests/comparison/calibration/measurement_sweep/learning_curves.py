"""Size the maximin design against a fixed blind set of old identities, on CPU."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tests.comparison.calibration.measurement_sweep import tables as t

BUDGETS = (32, 64, 128, 256, 384, 512, 768)


def curve(path):
    rows = t.read_old(path)
    attention = path.name.startswith("attention")
    group = [t.instrument.TENSOR_PARALLEL] + ([] if attention else [t.instrument.EXPERT_PARALLEL])
    result = []
    for key, frame in rows.groupby(group):
        ids = frame[["identity"]].drop_duplicates().sort_values("identity")
        trained = frame.identity.isin(ids.identity[t.instrument.random_split_draws(ids) < 0.8])
        pool = frame[trained].drop_duplicates("identity")
        design = t.design_order(pool, t.ATTENTION_WORK_COUNTS if attention else ("num_tokens",), max(BUDGETS))
        for budget in BUDGETS:
            if (
                result
                and result[-1]["setting"] == list(map(int, key))
                and result[-1]["identities"] == len(design[:budget])
            ):
                break
            sample = pool.iloc[design[:budget]]
            for op in (t.ATTENTION if attention else (t.GEMM,)):
                blind = t.operator_rows(frame[~trained], op)
                train = t.operator_rows(sample, op)
                prediction, _ = t.predict(train, blind, op, "work" if attention or key[-1] == 1 else "legacy")
                error = np.abs(prediction / blind[t.target(op)] - 1) * 100
                result.append(
                    dict(
                        table=str(path.relative_to(t.H200)),
                        setting=list(map(int, key)),
                        op=op,
                        budget=budget,
                        identities=len(sample),
                        train=len(train),
                        blind=len(blind),
                        median_ape=float(np.median(error)) if np.isfinite(error).all() else None,
                    )
                )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(p for p in t.H200.glob("*/*.csv") if p.name.startswith(("attention", "moe")))
    with ProcessPoolExecutor(2) as workers:
        rows = [r for series in workers.map(curve, paths) for r in series]
    args.output.write_text(json.dumps(rows, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
