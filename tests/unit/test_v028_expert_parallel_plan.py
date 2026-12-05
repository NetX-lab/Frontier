from __future__ import annotations

import builtins
import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "tests/integration/v028_h800/expert_parallel/plan.py"


def load_module():
    spec = importlib.util.spec_from_file_location("v028_expert_plan", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_plan_covers_three_layouts_on_pinned_eight_gpu_node_without_stepmind(monkeypatch):
    module = load_module()
    real_import = builtins.__import__

    def reject_stepmind(name, *args, **kwargs):
        if name == "steptron" or name.startswith("steptron."):
            raise AssertionError(f"StepMind SDK imported during dry-run: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_stepmind)
    plan = module.build_plan()
    resource = plan["submission"]["resource_constructor_arguments"]
    assert resource["gpu"] == 8
    assert resource["positive_tags"] == ["H800"]
    assert resource["image"].endswith("sha256:2286e8533ca8b6bc777594bae30524f1426ba46ca21797524e06df6a94b06635")
    assert resource["mounts"] == ["juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"]
    assert "exec python3 " in plan["submission"]["spawn_tasks_arguments"]["command"]
    assert module.PYTHON not in plan["submission"]["spawn_tasks_arguments"]["command"]
    assert [item["layout"]["name"] for item in plan["layouts"]] == ["tp2_ep2", "tp4_ep4", "tp8_ep8"]
    for item in plan["layouts"]:
        command = item["clean_server_command"]
        assert "--enable-expert-parallel" in command
        assert "--no-enable-prefix-caching" in command
        assert "--load-format" in command and command[command.index("--load-format") + 1] == "dummy"
        assert "--profiler-config" in command
        assert item["trace_output"].startswith("/mnt/codesign-exp/ycfeng/frontier_v028_h800/")
        assert "--enforce-eager" in item["diagnostic_server_command"]
    assert plan["run_root"].startswith("/mnt/codesign-exp/ycfeng/frontier_v028_h800/")
    assert "analyze-run" in plan["analysis_command"]
    assert plan["analysis_command"][-2] == "--output"
    assert plan["analysis_command"][-1].endswith("/<run-id>/analysis.json")
    routing_expectation = next(
        item for item in plan["source_expectations"]
        if "KernelConfig.moe_backend" in item["expectation"]
    )
    assert "triton_moe.py:59-83" in routing_expectation["source"]
    assert "FusedMoERouter.select_experts" in routing_expectation["expectation"]
    assert "Confirm the selected backend in the engine log" in routing_expectation["expectation"]
    assert not any(name == "steptron" or name.startswith("steptron.") for name in sys.modules)


def test_dry_run_cli_prints_json_without_importing_platform_sdk(monkeypatch, capsys):
    module = load_module()
    monkeypatch.setattr(sys, "argv", [str(MODULE_PATH), "--dry-run"])
    assert module.main() == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["submission"]["resource_constructor_arguments"]["gpu"] == 8
    assert len(plan["layouts"]) == 3
    assert not any(name == "steptron" or name.startswith("steptron.") for name in sys.modules)
