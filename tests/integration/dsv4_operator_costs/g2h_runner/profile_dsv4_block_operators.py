"""Reuse the accepted C26 prefill bootstrap, substituting only the profiler CLI."""
import argparse
import json
from pathlib import Path
import runpy
import sys

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SCRIPT_ROOT.parents[2]
FIXTURE_ROOT = REPO_ROOT / "tests/fixtures/vllm_versions/v0.28.0/dsv4_operator_costs"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    sys.path[:0] = [config["source_snapshot"], config["worker_wheel_site"]]
    from frontier.profiling.attention.dsv4_attn import main as dsv4_attention_main
    from frontier.profiling.other_overhead.engine_step_ops.dsv4_kv_cache_blocks import main as direct
    original = dsv4_attention_main.main
    dsv4_attention_main.main = direct
    try:
        runpy.run_path(str(Path(config["source_snapshot"]) / "profile_dsv4_prefill.py"), run_name="__main__")
    finally:
        dsv4_attention_main.main = original


if __name__ == "__main__":
    main()
