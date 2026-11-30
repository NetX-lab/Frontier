"""Submit a dispatch-arm job once and stay alive until StepMind finishes it.

The run definitions name no checkout; the job runs the checkout holding this file.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

WORKER = "tests/integration/dsv4_operator_costs/dispatch_arms/run_on_worker.sh"
STEP5_SUBMIT = Path(__file__).resolve().parents[2] / "step5_comm/submit.py"
REPOSITORY = Path(__file__).resolve().parents[4]


def step5_submit():
    spec = importlib.util.spec_from_file_location("step5_comm_submit", STEP5_SUBMIT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    step5_submit().main(WORKER, REPOSITORY)
