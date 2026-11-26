"""CPU-only version selection, output and pre-measurement admission checks."""

import argparse
import ast
import importlib
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from frontier.config.vllm_versions import DEFAULT_VLLM_VERSION, VLLM_VERSIONS, profiling_data_dir
from frontier.profiling.common.vllm_compat import check_vllm_version

ROOT = Path(__file__).resolve().parents[2]
DISPATCH_PROBE = "tests.comparison.calibration.step5_dispatch_probe"
EP_KV_OVERLAP = "tests.comparison.calibration.ep_kv_read_overlap_benchmark"


def import_entry(module):
    """Import a profiler of `frontier.profiling`, or a calibration probe under `tests/` named in full."""
    return importlib.import_module(module if module.startswith("tests.") else "frontier.profiling." + module)


PARSERS = [
    ("linear_op.main", "parse_args", ["--dry_run", "--models", "qwen2_dense_test"], "--output_dir"),
    ("attention.main", "parse_args", [], "--output_dir"),
    ("moe.main", "parse_args", ["--device", "h200", "--dry_run"], "--output_dir"),
    ("other_overhead.kernel_gap.main", "parse_args", ["--device", "h200", "--model", "qwen2_dense_test", "--vllm_engine_args", "engine.json"], "--output_dir"),
    ("attention.gdn.main", "_parse_args", ["--model", "qwen2_dense_test", "--model-path", "model"], "--output-dir"),
    ("cpu_overhead.main", "parse_args", [], "--output_dir"),
    ("collectives.main", "parse_args", [], "--output_dir"),
]


@pytest.mark.parametrize("label", ["v0.10.2", "v0.28.0"])
@pytest.mark.parametrize("module,parse,argv,output_flag", PARSERS)
def test_entrypoint_output_defaults_and_explicit_roots(monkeypatch, tmp_path, label, module, parse, argv, output_flag):
    entry = importlib.import_module("frontier.profiling." + module)
    monkeypatch.setattr(sys, "argv", ["profiler", *argv, "--vllm_version", label])
    args = getattr(entry, parse)()
    if isinstance(args, tuple):
        args = args[0]
    assert args.vllm_version == label
    assert Path(args.output_dir).is_relative_to(profiling_data_dir(label))
    if module in ("cpu_overhead.main", "collectives.main"):
        from datetime import datetime
        category = "cpu_overhead" if module.startswith("cpu") else "network"
        assert Path(args.output_dir).parent == Path(profiling_data_dir(label)) / category
        timestamp = Path(args.output_dir).name
        assert datetime.strptime(timestamp, "%Y-%m-%d_%H-%M-%S").strftime("%Y-%m-%d_%H-%M-%S") == timestamp
    explicit = str(tmp_path / "explicit")
    monkeypatch.setattr(sys, "argv", ["profiler", *argv, "--vllm_version", label, output_flag, explicit])
    args = getattr(entry, parse)()
    if isinstance(args, tuple):
        args = args[0]
    if module in ("cpu_overhead.main", "collectives.main"):
        category = "cpu_overhead" if module.startswith("cpu") else "collective"
        assert Path(args.output_dir).parent == Path(explicit) / category
    else:
        assert str(args.output_dir) == explicit
    assert not (tmp_path / "explicit").exists(), "parsing must not start a measurement or write output"


@pytest.mark.parametrize("label", tuple(VLLM_VERSIONS))
def test_native_installed_version_check(monkeypatch, label):
    expected = VLLM_VERSIONS[label].installed_version
    stand_in = SimpleNamespace(__version__=expected)
    monkeypatch.setitem(sys.modules, "vllm", stand_in)
    check_vllm_version(label)
    stand_in.__version__ = "mismatched-runtime"
    with pytest.raises(RuntimeError) as raised:
        check_vllm_version(label)
    assert all(value in str(raised.value) for value in (label, expected, stand_in.__version__))


def test_native_installed_version_check_rejects_unknown_label(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", None)
    label = "unknown-runtime"
    with pytest.raises(ValueError) as raised:
        check_vllm_version(label)
    message = str(raised.value)
    assert label in message
    assert all(valid in message for valid in VLLM_VERSIONS)


@pytest.mark.parametrize("module,argv", [
    ("linear_op.main", ["--models", "qwen2_dense_test", "--disable_ray"]),
    ("moe.main", ["--device", "h200", "--disable_ray"]),
    ("attention.main", ["--disable_ray"]),
])
def test_version_mismatch_precedes_measurement(monkeypatch, tmp_path, module, argv):
    entry = importlib.import_module("frontier.profiling." + module)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__="wrong"))
    monkeypatch.setattr(entry, "require_profiling_dependencies", lambda *_: None)
    monkeypatch.setattr(entry, "_get_available_gpus", lambda *_: pytest.fail("GPU setup started before the version check"))
    monkeypatch.setattr(sys, "argv", ["profiler", *argv, "--output_dir", str(tmp_path), "--vllm_version", "v0.28.0"])
    with pytest.raises(RuntimeError, match="vLLM version mismatch for v0.28.0"):
        entry.main()


@pytest.mark.parametrize("script", ["profile_linear_op.sh", "profile_moe.sh", "profile_attention_chunked_prefill.sh",
                                    "smoke_metadata.sh", "smoke_simulator_dense_csv.sh", "smoke_simulator_moe_csv.sh"])
@pytest.mark.parametrize("label", ["v0.10.2", "v0.28.0"])
def test_wrapper_dry_run_resolves_selected_version(script, label):
    import os
    result = subprocess.run(["bash", str(ROOT / "examples/profiling" / script), "--dry-run", "--vllm-version", label],
                            env={**os.environ, "PYTHON_BIN": sys.executable}, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert str(ROOT / profiling_data_dir(label)) in result.stdout
    if script == "smoke_metadata.sh":
        assert f"Selected vLLM version: {label}" in result.stdout
    else:
        assert f"--vllm_version {label}" in result.stdout


def test_adapter_records_and_native_workers_use_only_version_table():
    from tests.comparison.dp_placement_pp.vllm_replay import RUNTIME_ADAPTERS, adapter_record
    assert RUNTIME_ADAPTERS["step5"]["version_label"] == RUNTIME_ADAPTERS["step5_position_cyclic"]["version_label"] == "step-5-preview"
    for key, record in RUNTIME_ADAPTERS.items():
        assert "installed_version" not in record
        assert adapter_record(key)["version_label"] in VLLM_VERSIONS
    for name in ("native_full_structure", "native_dummy_initialization", "native_glm_observer"):
        text = (ROOT / f"tests/comparison/calibration/{name}.py").read_text()
        assert "expected_vllm_version" not in text
        assert "check_vllm_version(config[\"vllm_version\"], vllm)" in text
        assert "native_version_label" not in text
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "main":
                calls = [item for item in ast.walk(node) if isinstance(item, ast.Call)]
                admission = [item.lineno for item in calls if isinstance(item.func, ast.Name) and item.func.id == "check_vllm_version"]
                native = [item.lineno for item in calls if isinstance(item.func, ast.Name) and item.func.id == "LLM"]
                assert admission and (not native or min(admission) < min(native))


def test_pd_proxy_option_names_adapter_keys():
    text = (ROOT / "tests/comparison/calibration/pd_proxy.py").read_text()
    assert 'parser.add_argument("--runtime-adapter"' in text
    assert 'parser.add_argument("--vllm-version"' not in text
    assert '["--runtime-adapter", version]' in (ROOT / "tests/comparison/calibration/pd_replay.py").read_text()

class _BoundaryReached(RuntimeError):
    pass


def _capture_parser(monkeypatch, argv):
    captured = []
    original = argparse.ArgumentParser.parse_args
    def parse(parser, args=None, namespace=None):
        result = original(parser, args, namespace)
        captured.append(result)
        return result
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse)
    monkeypatch.setattr(sys, "argv", ["profiler", *argv])
    return captured


_PLAN = ["--model_name", "owner/model", "--model_config_path", "model.json",
         "--target_tensor_parallel_size", "1", "--block_size", "16", "--max_context_len", "512",
         "--max_kv_tokens_per_lane", "1024", "--max_num_seqs", "8", "--chunk_budgets", "64"]


@pytest.mark.parametrize("module", ["dsa.main", "dsv4_attn.main"])
@pytest.mark.parametrize("label", ["v0.10.2", "v0.28.0"])
@pytest.mark.parametrize("command", ["run", "aggregate"])
def test_dsa_required_outputs_through_real_command_parsing(monkeypatch, tmp_path, module, label, command):
    entry = importlib.import_module("frontier.profiling.attention." + module)
    captured = []
    monkeypatch.setattr(entry, "_run_command", lambda args: captured.append(args))
    monkeypatch.setattr(entry, "_aggregate_command", lambda args: captured.append(args))
    argv = [command, *_PLAN, "--raw_dir", str(tmp_path / "raw"), "--vllm_version", label]
    if module == "dsv4_attn.main":
        argv += ["--kv_cache_dtype", "fp8"]
    argv += (["--engine_index", "0", "--model_dir", "model", "--expected_attention_backend", "native",
              "--gpu_memory_utilization", "0.8", "--seed", "0", "--trace_dir", str(tmp_path / "traces")] if command == "run" else
             ["--source_revision", "revision", "--model_config_revision", "config-revision",
              "--device", "h200", "--output_root", str(tmp_path / "output")])
    entry.main(argv)
    args = captured.pop()
    assert args.raw_dir == str(tmp_path / "raw")
    if command == "aggregate":
        assert args.output_root == str(tmp_path / "output")
    else:
        assert args.trace_dir == str(tmp_path / "traces")
        assert not hasattr(args, "device")
    option = "--output_root" if command == "aggregate" else "--raw_dir"
    explicit = str(tmp_path / "explicit")
    entry.main([*argv, option, explicit])
    args = captured.pop()
    assert (args.output_root if command == "aggregate" else args.raw_dir) == explicit
    # A version given before the subcommand also survives the subparser defaults.
    entry.main(["--vllm_version", label, *[x for x in argv if x not in ("--vllm_version", label)]])
    assert captured.pop().vllm_version == label


@pytest.mark.parametrize("module", ["cpu_overhead.main", "collectives.main"])
@pytest.mark.parametrize("label", ["v0.10.2", "v0.28.0"])
@pytest.mark.parametrize("explicit_root", [False, True])
def test_campaign_output_paths_and_existing_directory_policy(
    monkeypatch, tmp_path, module, label, explicit_root,
):
    from datetime import datetime

    class FixedDatetime:
        @staticmethod
        def now():
            return datetime(2026, 11, 14, 12, 34, 56)

    entry = importlib.import_module("frontier.profiling." + module)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(entry, "datetime", SimpleNamespace(datetime=FixedDatetime))
    argv = ["profiler", "--vllm_version", label]
    root = Path(profiling_data_dir(label))
    category = "cpu_overhead" if module.startswith("cpu") else "network"
    if explicit_root:
        root = tmp_path / "explicit"
        argv += ["--output_dir", str(root)]
        category = "cpu_overhead" if module.startswith("cpu") else "collective"
    if module == "collectives.main":
        argv += ["--disable_ray"]
    monkeypatch.setattr(sys, "argv", argv)
    args = entry.parse_args()
    assert args.default_output is (not explicit_root)
    assert Path(args.output_dir) == root / category / "2026-11-14_12-34-56"
    assert not Path(args.output_dir).exists(), "parsing must not create the campaign"
    Path(args.output_dir).mkdir(parents=True)
    sentinel = Path(args.output_dir) / "sentinel.csv"
    sentinel.write_text("existing measurement")
    monkeypatch.setattr(entry, "parse_args", lambda: args)

    def reached_backend(*_, **__):
        raise _BoundaryReached()

    if module == "cpu_overhead.main":
        monkeypatch.setattr(entry, "create_cpu_overhead_backend", reached_backend)
    else:
        monkeypatch.setattr(entry, "get_available_gpu_ids", reached_backend)
    # An explicit root keeps reusable campaign creation; the default is exclusive.
    with pytest.raises(_BoundaryReached if explicit_root else FileExistsError):
        entry.main()
    assert sentinel.read_text() == "existing measurement"


@pytest.mark.parametrize("module", ["dsa.main", "dsv4_attn.main"])
def test_raw_attention_version_check_precedes_native_import(monkeypatch, module):
    entry = importlib.import_module("frontier.profiling.attention." + module)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__="wrong"))
    monkeypatch.setattr(entry, "build_plan", lambda _: SimpleNamespace(limits=SimpleNamespace(engine_policy="legacy")))
    monkeypatch.setattr(entry, "file_sha256", lambda _: "same-config")
    monkeypatch.setattr(entry, "require_scope_timing", lambda _: None, raising=False)
    # Validated planning may precede admission; no native import or engine call
    # may occur before the mismatch stops this command.
    with pytest.raises(RuntimeError, match="vLLM version mismatch"):
        entry._run_command(SimpleNamespace(vllm_version="v0.28.0", model_dir="model", model_config_path="model.json"))


def test_attention_wrapper_direct_output_defaults(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from frontier.profiling.attention.standalone import attention_wrapper
    captured = []
    def mkdir(path, **kwargs):
        captured.append(path)
        raise _BoundaryReached()
    monkeypatch.setattr(attention_wrapper.os, "makedirs", mkdir)
    for label in ("v0.10.2", "v0.28.0"):
        with pytest.raises(_BoundaryReached):
            attention_wrapper.AttentionWrapper(None, None, 1, 1, 1, None, None, vllm_version=label)
        assert captured.pop() == f"{profiling_data_dir(label)}/profiler_traces/"
    with pytest.raises(_BoundaryReached):
        attention_wrapper.AttentionWrapper(None, None, 1, 1, 1, None, None, output_dir=str(tmp_path))
    assert captured.pop() == f"{tmp_path}/profiler_traces/"


@pytest.mark.parametrize("script", ["profile_linear_op.sh", "profile_moe.sh", "profile_attention_chunked_prefill.sh",
                                    "smoke_metadata.sh", "smoke_simulator_dense_csv.sh", "smoke_simulator_moe_csv.sh"])
def test_wrapper_explicit_root_keeps_meaning_with_version_input(script, tmp_path):
    import os
    explicit = tmp_path / "explicit"
    result = subprocess.run(["bash", str(ROOT / "examples/profiling" / script), "--dry-run",
        "--vllm-version", "v0.28.0", "--output-root", str(explicit)],
        env={**os.environ, "PYTHON_BIN": sys.executable}, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert str(explicit / "compute") in result.stdout
    assert not explicit.exists()


@pytest.mark.parametrize("script", ["profile_linear_op.sh", "profile_moe.sh", "profile_attention_chunked_prefill.sh",
                                    "smoke_metadata.sh", "smoke_simulator_dense_csv.sh", "smoke_simulator_moe_csv.sh"])
def test_wrapper_unknown_version_fails(script):
    import os
    result = subprocess.run(["bash", str(ROOT / "examples/profiling" / script), "--dry-run",
        "--vllm-version", "unknown-version"], env={**os.environ, "PYTHON_BIN": sys.executable},
        capture_output=True, text=True)
    assert result.returncode == 2
    assert "Unknown vLLM version: unknown-version" in result.stderr
    assert "could not resolve vLLM version and profiling directory" in result.stderr


@pytest.mark.parametrize("module,argv,required", [
    ("attention.dsa.full_dummy", ["plan", *_PLAN, "--capture_sizes", "1", "--source_revision", "source",
        "--model_config_revision", "revision", "--expected_attention_backend", "native"], "--output"),
    ("attention.step5_attn.main", ["--model-path", "model", "--max-model-len", "512"], "--output-dir"),
    (DISPATCH_PROBE, ["--model-path", "model", "--dry-run"], "--output-dir"),
])
def test_explicit_artifact_paths_stay_required(monkeypatch, tmp_path, module, argv, required):
    entry = import_entry(module)
    captured = _capture_parser(monkeypatch, argv)
    parse = getattr(entry, "parse_args", entry.main)
    with pytest.raises(SystemExit) as raised:
        parse()
    assert raised.value.code == 2
    explicit = str(tmp_path / "explicit")
    original = argparse.ArgumentParser.parse_args
    def stop_after_parse(parser, args=None, namespace=None):
        result = original(parser, args, namespace)
        captured.append(result)
        raise _BoundaryReached()
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", stop_after_parse)
    monkeypatch.setattr(sys, "argv", ["profiler", *argv, required, explicit, "--vllm_version", "v0.28.0"])
    with pytest.raises(_BoundaryReached):
        parse()
    result = captured[-1]
    assert str(getattr(result, required.lstrip("-").replace("-", "_"))) == explicit
    assert result.vllm_version == "v0.28.0"


@pytest.mark.parametrize("module", ["dsa.main", "dsv4_attn.main"])
@pytest.mark.parametrize("command,required", [("run", "--raw_dir"), ("run", "--trace_dir"),
                                              ("aggregate", "--raw_dir"), ("aggregate", "--output_root")])
def test_raw_attention_paths_stay_required(module, command, required):
    entry = importlib.import_module("frontier.profiling.attention." + module)
    parser = entry.build_parser()
    subparser = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction)).choices[command]
    action = next(action for action in subparser._actions if required in action.option_strings)
    assert action.required
    if required == "--output_root":
        assert action.help == "Usually data/profiling/vllm/<version>."


NATIVE_ENTRYPOINTS = [
    "linear_op.main", "attention.main", "moe.main", "other_overhead.kernel_gap.main", "attention.gdn.main", "attention.step5_attn.main",
    "attention.dsa.full_dummy", "attention.dsa.main", "attention.dsv4_attn.main",
    "other_overhead.engine_step_ops.dsv4_kv_cache_blocks", DISPATCH_PROBE,
    EP_KV_OVERLAP, "collectives.vllm_collective_benchmark",
]


@pytest.mark.parametrize("module", NATIVE_ENTRYPOINTS)
@pytest.mark.parametrize("label", ["v0.10.2", "v0.28.0"])
@pytest.mark.parametrize("matching", [False, True])
def test_every_native_entrypoint_reaches_version_check_before_measurement(monkeypatch, tmp_path, module, label, matching):
    import json
    entry = import_entry(module)
    installed = VLLM_VERSIONS[label].installed_version if matching else "wrong-runtime"
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__=installed))
    reached = []
    def admission(selected):
        reached.append(selected)
        check_vllm_version(selected)
        # Stop at admission: none of these CPU-only tests starts measurement.
        raise _BoundaryReached()
    monkeypatch.setattr(entry, "check_vllm_version", admission)
    argv = ["--vllm_version", label, "--output_dir", str(tmp_path)]
    if module in ("linear_op.main", "attention.main", "moe.main"):
        argv += ["--disable_ray"]
        if module != "attention.main":
            argv += ["--device", "h200"]
        if module == "linear_op.main":
            argv += ["--models", "qwen2_dense_test"]
        monkeypatch.setattr(entry, "require_profiling_dependencies", lambda *_: None)
        monkeypatch.setattr(entry, "_get_available_gpus", lambda *_: pytest.fail("GPU setup preceded admission"))
    elif module == "other_overhead.kernel_gap.main":
        engine = tmp_path / "engine.json"
        engine.write_text("{}")
        argv += ["--device", "h200", "--model", "qwen2_dense_test", "--vllm_engine_args", str(engine)]
    elif module == "attention.gdn.main":
        model = SimpleNamespace(dtype="bfloat16", get_num_gdn_layers=lambda: 1,
            get_gdn_config=lambda: SimpleNamespace(get_state_layout=lambda **_: None))
        monkeypatch.setattr(entry.ModelConfig, "from_model_name", lambda _: model)
        argv = ["--vllm_version", label, "--output-dir", str(tmp_path), "--model", "gdn", "--model-path", "model"]
    elif module == "attention.step5_attn.main":
        monkeypatch.setattr(entry.ModelConfig, "from_model_name", lambda _: SimpleNamespace())
        cell = SimpleNamespace(physical_requests=1, physical_query_rows=1, global_layer_id=0, workload=lambda *_, **__: None)
        monkeypatch.setattr(entry, "build_profile_inputs", lambda *_, **__: [cell])
        from frontier.attention import step5
        monkeypatch.setattr(step5, "resolve_step5_attention_geometry", lambda *_, **__: None)
        argv = ["--vllm_version", label, "--output-dir", str(tmp_path), "--model-path", "model", "--max-model-len", "512"]
    elif module in ("attention.dsa.main", "attention.dsv4_attn.main"):
        monkeypatch.setattr(entry, "build_plan", lambda _: SimpleNamespace(limits=SimpleNamespace(engine_policy="legacy")))
        monkeypatch.setattr(entry, "file_sha256", lambda _: "same")
        monkeypatch.setattr(entry, "require_scope_timing", lambda _: None, raising=False)
        argv = ["run", *_PLAN, "--vllm_version", label, "--engine_index", "0", "--model_dir", "model",
                "--raw_dir", str(tmp_path / "raw"), "--trace_dir", str(tmp_path / "traces"),
                "--expected_attention_backend", "native", "--gpu_memory_utilization", "0.8", "--seed", "0"]
        if module == "attention.dsv4_attn.main":
            argv += ["--kv_cache_dtype", "fp8"]
    elif module == "attention.dsa.full_dummy":
        monkeypatch.setattr(entry, "build_plan", lambda _: SimpleNamespace(to_json=lambda: {}))
        monkeypatch.setattr(entry, "file_sha256", lambda _: "same")
        argv = ["run", *_PLAN, "--vllm_version", label, "--capture_sizes", "1", "--output", str(tmp_path / "raw.json"),
                "--source_revision", "source", "--model_config_revision", "revision", "--expected_attention_backend", "native"]
    elif module == "other_overhead.engine_step_ops.dsv4_kv_cache_blocks":
        config = tmp_path / "config.json"
        config.write_text("{}")
        monkeypatch.setattr(entry, "load_grid", lambda *_: SimpleNamespace())
        argv = ["--vllm_version", label, "--grid", "grid.json", "--model_config_path", str(config),
                "--plan_args", "plan.json", "--model_dir", "model", "--output_dir", str(tmp_path), "--seed", "0", "--gpu_memory_utilization", "0.8"]
    elif module == DISPATCH_PROBE:
        monkeypatch.setattr(entry, "probe_plan", lambda _: {})
        argv = ["--vllm_version", label, "--model-path", "model", "--output-dir", str(tmp_path)]
    else:
        model = tmp_path / "model.json"
        model.write_text("{}")
        config = {"engine": {}, "model_config": str(model), "grid": {}, "output_dir": str(tmp_path / "output")}
        config.update({key: 1 for key in entry.RUN_SETTINGS})
        monkeypatch.setattr(entry.ServingParallelism, "from_engine", lambda _: SimpleNamespace(world_size=1))
        monkeypatch.setattr(entry.ModelShape, "from_hf_config", lambda _: SimpleNamespace())
        if module == EP_KV_OVERLAP:
            config.update({key: 1 for key in entry.OVERLAP_SETTINGS})
            config.update(ep_load_cover=1, kv_cache={})
            monkeypatch.setattr(entry, "ep_plan", lambda *_: [])
            monkeypatch.setattr(entry.KVRegionLayout, "from_config", lambda _: SimpleNamespace())
            monkeypatch.setattr(entry, "overlap_read", lambda *_: SimpleNamespace())
            monkeypatch.setattr(entry, "init_process_group", lambda *_: pytest.fail("measurement preceded admission"))
        else:
            monkeypatch.setattr(entry, "plan_from_config", lambda *_, **__: [])
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))
        argv = ["--vllm_version", label, "--config", str(config_path)]
    monkeypatch.setattr(sys, "argv", ["profiler", *argv])
    with pytest.raises(_BoundaryReached if matching else RuntimeError) as raised:
        entry.main()
    assert reached == [label]
    if not matching:
        assert all(value in str(raised.value) for value in (label, VLLM_VERSIONS[label].installed_version, installed))


@pytest.mark.parametrize("module,position", [
    ("attention.dsa.main", "before"), ("attention.dsa.main", "after"),
    ("attention.dsv4_attn.main", "before"), ("attention.dsv4_attn.main", "after"),
    ("attention.dsa.full_dummy", "before"),
    ("other_overhead.engine_step_ops.dsv4_kv_cache_blocks", "before"),
    ("attention.step5_attn.main", "before"), (DISPATCH_PROBE, "before"),
])
@pytest.mark.parametrize("label", tuple(VLLM_VERSIONS))
def test_runtime_specific_entrypoints_require_explicit_version(monkeypatch, tmp_path, capsys, module, position, label):
    entry = import_entry(module)
    captured = []
    original = argparse.ArgumentParser.parse_args

    def record(parser, args=None, namespace=None):
        parsed = original(parser, args, namespace)
        captured.append(parsed)
        return parsed

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", record)
    if module in ("attention.dsa.main", "attention.dsv4_attn.main"):
        argv = ["plan", *_PLAN]
        if module == "attention.dsv4_attn.main":
            argv += ["--kv_cache_dtype", "fp8_ds_mla"]
        parse = entry.build_parser().parse_args
    elif module == "attention.dsa.full_dummy":
        argv = ["plan", *_PLAN, "--capture_sizes", "1", "--output", str(tmp_path / "unused"),
                "--source_revision", "source", "--model_config_revision", "config",
                "--expected_attention_backend", "native"]
        monkeypatch.setattr(entry, "build_plan", lambda *_: (_ for _ in ()).throw(_BoundaryReached()))
        parse = entry.main
    elif module == "other_overhead.engine_step_ops.dsv4_kv_cache_blocks":
        config = tmp_path / "config.json"
        config.write_text("{}")
        argv = ["--grid", "grid.json", "--model_config_path", str(config), "--dry_run"]
        monkeypatch.setattr(entry, "load_grid", lambda *_: (_ for _ in ()).throw(_BoundaryReached()))
        parse = entry.main
    else:
        argv = ["--model-path", "model", "--output-dir", str(tmp_path / "unused")]
        if module == "attention.step5_attn.main":
            argv += ["--max-model-len", "512"]
        parse = entry.parse_args
    with pytest.raises(SystemExit) as error:
        parse(argv)
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "--vllm_version is required" in message
    assert all(valid in message for valid in VLLM_VERSIONS)
    flags = ["--vllm_version", label]
    valid = flags + argv if position == "before" else argv + flags
    if module in ("attention.dsa.full_dummy", "other_overhead.engine_step_ops.dsv4_kv_cache_blocks"):
        with pytest.raises(_BoundaryReached):
            parse(valid)
    else:
        parse(valid)
    assert captured[-1].vllm_version == label
    assert not (tmp_path / "unused").exists()
