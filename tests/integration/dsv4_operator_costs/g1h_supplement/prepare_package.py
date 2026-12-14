"""Lead entry point that reuses G1h's P1h snapshot builder; never run by B22."""
import importlib.util
import json
from pathlib import Path

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SCRIPT_ROOT.parents[2]
FIXTURE_ROOT = REPO_ROOT / "tests/fixtures/vllm_versions/v0.28.0/dsv4_operator_costs"
HERE = FIXTURE_ROOT / "g1h_supplement"


def package_builder():
    spec = importlib.util.spec_from_file_location("supplement_g1h_prepare", SCRIPT_ROOT / "g1h/prepare_package.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    builder = module.package_builder()
    builder.HERE = HERE
    return builder


def main():
    spec = json.loads((HERE / "package_plan.json").read_text())
    if not json.loads((HERE / spec["coverage_grid"]).read_text())["complete"]:
        raise RuntimeError("G1h supplement planning is incomplete")
    package_builder().main()


if __name__ == "__main__":
    main()
