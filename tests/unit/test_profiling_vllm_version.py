"""CPU-only version selection, output and pre-measurement admission checks."""

import argparse
import ast
import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from frontier.config.vllm_versions import VLLM_VERSIONS, profiling_data_dir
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


@pytest.mark.parametrize("module,parse,argv,_output_flag", PARSERS)
def test_all_standard_parsers_require_explicit_vllm_version(monkeypatch, capsys, module, parse, argv, _output_flag):
    entry = importlib.import_module("frontier.profiling." + module)
    monkeypatch.setattr(sys, "argv", ["profiler", *argv])
    with pytest.raises(SystemExit) as raised:
        getattr(entry, parse)()
    assert raised.value.code == 2
    err = capsys.readouterr().err
    assert "--vllm_version is required" in err
    assert all(valid in err for valid in VLLM_VERSIONS)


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


@pytest.mark.parametrize("module,argv,label", [
    ("linear_op.main", ["--models", "qwen2_dense_test", "--disable_ray"], "v0.28.0"),
    ("moe.main", ["--device", "h200", "--disable_ray"], "v0.28.0"),
    ("attention.main", ["--disable_ray"], "v0.10.2"),
])
def test_version_mismatch_precedes_measurement(monkeypatch, tmp_path, module, argv, label):
    entry = importlib.import_module("frontier.profiling." + module)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__="wrong"))
    monkeypatch.setattr(entry, "require_profiling_dependencies", lambda *_: None)
    monkeypatch.setattr(entry, "_get_available_gpus", lambda *_: pytest.fail("GPU setup started before the version check"))
    monkeypatch.setattr(sys, "argv", ["profiler", *argv, "--output_dir", str(tmp_path), "--vllm_version", label])
    with pytest.raises(RuntimeError, match=f"vLLM version mismatch for {label}"):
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
        if explicit_root:
            monkeypatch.setitem(
                sys.modules,
                "vllm",
                SimpleNamespace(__version__=VLLM_VERSIONS[label].installed_version),
            )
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
    with pytest.raises(ValueError, match="Either output_dir or vllm_version must be set"):
        attention_wrapper.AttentionWrapper(None, None, 1, 1, 1, None, None)
    with pytest.raises(ValueError, match="Unknown vLLM version"):
        attention_wrapper.AttentionWrapper(None, None, 1, 1, 1, None, None, output_dir=str(tmp_path), vllm_version="unknown")
    for label in ("v0.10.2", "v0.28.0"):
        with pytest.raises(_BoundaryReached):
            attention_wrapper.AttentionWrapper(None, None, 1, 1, 1, None, None, vllm_version=label)
        assert captured.pop() == f"{profiling_data_dir(label)}/profiler_traces/"
    with pytest.raises(_BoundaryReached):
        attention_wrapper.AttentionWrapper(None, None, 1, 1, 1, None, None, output_dir=str(tmp_path))
    assert captured.pop() == f"{tmp_path}/profiler_traces/"


def test_attention_wrapper_requires_version_or_output_dir_without_gpu(tmp_path):
    import os
    script = f"""
import json, sys, types
sys.modules["torch"] = types.SimpleNamespace(
    dtype=object, float16="float16", bfloat16="bfloat16",
    device=lambda *a, **k: "cuda",
    inference_mode=lambda: (lambda fn: fn),
    nn=types.SimpleNamespace(Module=object, Parameter=object),
)
from frontier.profiling.attention.standalone import attention_wrapper as aw
aw.configure_quantization_manager_for_model_name = lambda *_: None
aw.set_attention_backend = lambda *_: None
aw.get_attention_wrapper = lambda: types.SimpleNamespace(
    supports_attention_family=lambda *_: True,
    init=lambda *a: None,
    get_cache_block=lambda *a, **k: None,
)
model = aw.ModelConfig.from_model_name("qwen2_dense_test")
parallel = aw.ParallelConfig(pipeline_parallel_size=1, tensor_parallel_size=1)

errors = {{}}
try:
    aw.AttentionWrapper(model, parallel, 1, 128, 16, None, "bfloat16", profile_method="cuda_event")
except ValueError as exc:
    errors["missing_both"] = str(exc)

for bad in ("unknown-version", "", "   "):
    try:
        aw.AttentionWrapper(
            model, parallel, 1, 128, 16, None, "bfloat16",
            profile_method="cuda_event", output_dir={str(tmp_path)!r}, vllm_version=bad,
        )
    except ValueError as exc:
        errors[f"invalid_{{bad!r}}"] = str(exc)

created = []
orig_makedirs = aw.os.makedirs
aw.os.makedirs = lambda path, **kw: created.append(path) or orig_makedirs({str(tmp_path / "scratch")!r}, **kw)
w_ver = aw.AttentionWrapper(
    model, parallel, 1, 128, 16, None, "bfloat16",
    profile_method="cuda_event", vllm_version="v0.28.0",
)
w_dir = aw.AttentionWrapper(
    model, parallel, 1, 128, 16, None, "bfloat16",
    profile_method="cuda_event", output_dir={str(tmp_path / "explicit")!r},
)
print(json.dumps({{
    "errors": errors,
    "w_ver": [w_ver.vllm_version, w_ver.output_dir],
    "w_dir": [w_dir.vllm_version, w_dir.output_dir],
    "created": created,
}}))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    payload = _parse_json_stdout(result.stdout)
    assert "Either output_dir or vllm_version must be set" in payload["errors"]["missing_both"]
    for bad in ("unknown-version", "", "   "):
        assert "Unknown vLLM version" in payload["errors"][f"invalid_{bad!r}"]
    assert payload["w_ver"] == ["v0.28.0", profiling_data_dir("v0.28.0")]
    assert payload["w_dir"] == [None, str(tmp_path / "explicit")]
    assert payload["created"] == [
        f"{profiling_data_dir('v0.28.0')}/profiler_traces/",
        f"{tmp_path / 'explicit'}/profiler_traces/",
    ]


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
    captured = _capture_parser(monkeypatch, ["--vllm_version", "v0.28.0", *argv])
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


SUPPORTED_ENTRYPOINT_LABELS = {
    "linear_op.main": ("v0.10.2", "v0.28.0"),
    "attention.main": ("v0.10.2",),
    "moe.main": ("v0.10.2", "v0.28.0"),
    "other_overhead.kernel_gap.main": ("v0.10.2", "v0.28.0"),
    "attention.gdn.main": ("v0.10.2",),
    "attention.step5_attn.main": ("step-5-preview",),
    "attention.dsa.full_dummy": ("v0.28.0",),
    "attention.dsa.main": ("v0.28.0",),
    "attention.dsv4_attn.main": ("v0.28.0",),
    "other_overhead.engine_step_ops.dsv4_kv_cache_blocks": ("v0.10.2", "v0.28.0"),
    DISPATCH_PROBE: ("v0.10.2", "v0.28.0"),
    EP_KV_OVERLAP: ("v0.10.2", "v0.28.0"),
    "collectives.vllm_collective_benchmark": ("v0.10.2", "v0.28.0"),
}

RESTRICTED_UNSUPPORTED_LABELS = {
    "attention.main": ("v0.28.0", "step-5-preview"),
    "attention.gdn.main": ("v0.28.0", "step-5-preview"),
    "attention.step5_attn.main": ("v0.10.2", "v0.28.0"),
    "attention.dsa.full_dummy": ("v0.10.2", "step-5-preview"),
    "attention.dsa.main": ("v0.10.2", "step-5-preview"),
    "attention.dsv4_attn.main": ("v0.10.2", "step-5-preview"),
}


def _build_native_entrypoint_argv(monkeypatch, tmp_path, module, entry, label):
    import json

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
    return argv


@pytest.mark.parametrize(
    "module,label",
    [
        (module, label)
        for module in NATIVE_ENTRYPOINTS
        for label in SUPPORTED_ENTRYPOINT_LABELS[module]
    ],
)
@pytest.mark.parametrize("matching", [False, True])
def test_every_native_entrypoint_reaches_version_check_before_measurement(monkeypatch, tmp_path, module, label, matching):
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
    argv = _build_native_entrypoint_argv(monkeypatch, tmp_path, module, entry, label)
    monkeypatch.setattr(sys, "argv", ["profiler", *argv])
    with pytest.raises(_BoundaryReached if matching else RuntimeError) as raised:
        entry.main()
    assert reached == [label]
    if not matching:
        assert all(value in str(raised.value) for value in (label, VLLM_VERSIONS[label].installed_version, installed))


@pytest.mark.parametrize(
    "module,label",
    [
        (module, label)
        for module, labels in RESTRICTED_UNSUPPORTED_LABELS.items()
        for label in labels
    ],
)
def test_restricted_native_entrypoints_reject_unsupported_versions_before_admission(
    monkeypatch, tmp_path, module, label
):
    entry = import_entry(module)
    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(__version__=VLLM_VERSIONS[label].installed_version),
    )
    reached = []
    monkeypatch.setattr(entry, "check_vllm_version", lambda selected: reached.append(selected))
    argv = _build_native_entrypoint_argv(monkeypatch, tmp_path, module, entry, label)
    monkeypatch.setattr(sys, "argv", ["profiler", *argv])
    with pytest.raises((ValueError, RuntimeError)):
        entry.main()
    assert reached == []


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


_BLOCKED_TORCH_VLLM_RUNNER = """
import importlib, runpy, sys
blocked = {"torch", "vllm"}
for name in list(sys.modules):
    if name.split(".")[0] in blocked:
        del sys.modules[name]
for name in blocked:
    sys.modules[name] = None
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in blocked:
            raise ModuleNotFoundError(f"Blocked {name!r}")
sys.meta_path.insert(0, Block())
module, *argv = sys.argv[1:]
sys.argv = [module, *argv]
runpy.run_module(module, run_name="__main__")
"""


def _run_blocked_module(module: str, argv: list[str]) -> subprocess.CompletedProcess[str]:
    import os
    return subprocess.run(
        [sys.executable, "-c", _BLOCKED_TORCH_VLLM_RUNNER, module, *argv],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize("flag", ["--vllm_version", "--vllm-version"])
@pytest.mark.parametrize("label", tuple(VLLM_VERSIONS))
def test_version_args_alias_empty_rejection_and_parse_known_args(flag, label):
    from frontier.profiling.common.version_args import add_vllm_version_argument, resolve_output_root

    required_parser = argparse.ArgumentParser()
    add_vllm_version_argument(required_parser)
    assert required_parser.parse_args([flag, label]).vllm_version == label
    parsed_known, extras = required_parser.parse_known_args([flag, label, "--extra", "1"])
    assert parsed_known.vllm_version == label
    assert extras == ["--extra", "1"]
    for missing_argv in ([], ["--extra", "1"]):
        with pytest.raises(SystemExit) as missing:
            required_parser.parse_known_args(missing_argv)
        assert missing.value.code == 2

    optional_parser = argparse.ArgumentParser()
    add_vllm_version_argument(optional_parser, required=False)
    assert optional_parser.parse_args([]).vllm_version is None
    assert optional_parser.parse_args([flag, label]).vllm_version == label
    assert optional_parser.parse_known_args([flag, label, "--extra", "1"])[0].vllm_version == label

    parent = argparse.ArgumentParser()
    add_vllm_version_argument(parent)
    sub = parent.add_subparsers(dest="cmd", required=True).add_parser("run")
    add_vllm_version_argument(sub, default=argparse.SUPPRESS)
    assert parent.parse_args([flag, label, "run"]).vllm_version == label
    assert parent.parse_args(["run", flag, label]).vllm_version == label
    with pytest.raises(SystemExit) as sub_missing:
        parent.parse_args(["run"])
    assert sub_missing.value.code == 2

    for bad_parser in (optional_parser, required_parser):
        for empty in ("", "   "):
            with pytest.raises(SystemExit) as empty_err:
                bad_parser.parse_args([flag, empty])
            assert empty_err.value.code == 2
            with pytest.raises(SystemExit) as empty_known_err:
                bad_parser.parse_known_args([flag, empty, "--extra"])
            assert empty_known_err.value.code == 2

    with pytest.raises(ValueError, match="Either --output_dir or --vllm_version"):
        resolve_output_root(SimpleNamespace(output_dir=None, vllm_version=None))


def test_version_args_wrapper_requires_explicit_version_and_rejects_bad_inputs():
    import os
    for label in VLLM_VERSIONS:
        ok = subprocess.run(
            [sys.executable, "-m", "frontier.profiling.common.version_args", label, str(ROOT)],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True,
        )
        assert ok.returncode == 0, ok.stderr
        assert ok.stdout.splitlines() == [label, str(ROOT / profiling_data_dir(label))]

    for bad_argv in ([], ["v0.10.2"], ["", str(ROOT)], ["   ", str(ROOT)], ["unknown-version", str(ROOT)]):
        bad = subprocess.run(
            [sys.executable, "-m", "frontier.profiling.common.version_args", *bad_argv],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True,
        )
        assert bad.returncode != 0
        assert bad.stdout == ""


@pytest.mark.parametrize("module,command,base_args", [
    ("frontier.profiling.attention.dsa.main", "plan", [*_PLAN]),
    ("frontier.profiling.attention.dsa.main", "run", [
        *_PLAN, "--engine_index", "0", "--model_dir", "m", "--raw_dir", "r", "--trace_dir", "t",
        "--expected_attention_backend", "native", "--gpu_memory_utilization", "0.8", "--seed", "0",
    ]),
    ("frontier.profiling.attention.dsa.main", "aggregate", [
        *_PLAN, "--raw_dir", "r", "--output_root", "o", "--device", "h200",
        "--source_revision", "s", "--model_config_revision", "c",
    ]),
    ("frontier.profiling.attention.dsv4_attn.main", "plan", [*_PLAN, "--kv_cache_dtype", "fp8"]),
    ("frontier.profiling.other_overhead.engine_step_ops.dsv4_tables", "block", [
        "--block_dir", "b", "--grid", "g", "--run_tag", "r", "--output_dir", "o",
    ]),
    ("frontier.profiling.other_overhead.engine_step_ops.dsv4_tables", "replay", [
        "--raw_dir", "r", "--attention_table", "a", "--needs_logits_processing", "0",
        "--run_tag", "t", "--output_dir", "o",
    ]),
])
@pytest.mark.parametrize("flag", ["--vllm_version", "--vllm-version"])
@pytest.mark.parametrize("position", ["before", "after"])
@pytest.mark.parametrize("label", tuple(VLLM_VERSIONS))
def test_subcommand_suppress_propagation_help_and_empty_rejection(
    module, command, base_args, flag, position, label
):
    entry = importlib.import_module(module)
    parser = entry.build_parser()
    sub_args = [command, *base_args]
    argv = [flag, label, *sub_args] if position == "before" else [*sub_args, flag, label]
    assert parser.parse_args(argv).vllm_version == label

    with pytest.raises(SystemExit) as omitted_err:
        parser.parse_args(sub_args)
    assert omitted_err.value.code == 2

    empty_argv = [flag, "", *sub_args] if position == "before" else [*sub_args, flag, ""]
    with pytest.raises(SystemExit) as empty_err:
        parser.parse_args(empty_argv)
    assert empty_err.value.code == 2

    help_result = _run_blocked_module(module, [command, "--help"])
    assert help_result.returncode == 0, help_result.stderr


@pytest.mark.parametrize("flag", ["--vllm_version", "--vllm-version"])
def test_expanded_cli_receivers_require_version_and_reject_empty(tmp_path, capsys, flag):
    from frontier.profiling.attention import cli as attention_cli
    from frontier.profiling.collectives import nixl_kv_read_benchmark as nixl_bench
    from frontier.profiling.cpu_overhead import vllm_cpu_probe
    from frontier.profiling.other_overhead.engine_step_ops import dsv4_tables
    from frontier.profiling.other_overhead.kernel_gap import dsv4_replay_gaps
    from tests.integration.step5_pd import nixl_read_profile

    cases = [
        (nixl_bench.build_parser(), ["--config", "cfg.json"]),
        (vllm_cpu_probe.build_parser(), [
            "--cpu_probe_logs", "a.jsonl", "--model_name", "tiny", "--tensor_parallel_degree", "1",
            "--profiling_precision", "BF16", "--scheduling_mode", "sync",
            "--eager_output_file", "e.csv", "--kernel_only_output_file", "k.csv",
        ]),
        (dsv4_tables.build_parser(), [
            "block", "--block_dir", "b", "--grid", "g", "--run_tag", "r", "--output_dir", "o",
        ]),
        (dsv4_tables.build_parser(), [
            "replay", "--raw_dir", "r", "--attention_table", "a", "--needs_logits_processing", "0",
            "--run_tag", "t", "--output_dir", "o",
        ]),
        (dsv4_replay_gaps.build_parser(), [
            "--raw_files", "r.jsonl", "--output_dir", str(tmp_path), "--device", "h200",
            "--model", "m", "--diagnostics_path", str(tmp_path / "diag.json"),
        ]),
        (nixl_read_profile.build_parser(), [
            "--case", "h200_32", "--server-logs", str(tmp_path), "--prompt-tokens", "6144",
            "--profile-identity", "id", "--output", str(tmp_path / "out.json"),
        ]),
    ]
    for parser, argv in cases:
        with pytest.raises(SystemExit) as missing_err:
            parser.parse_args(argv)
        assert missing_err.value.code == 2
        assert "--vllm_version is required" in capsys.readouterr().err
        assert parser.parse_args([*argv, flag, "step-5-preview"]).vllm_version == "step-5-preview"
        with pytest.raises(SystemExit) as empty_err:
            parser.parse_args([*argv, flag, ""])
        assert empty_err.value.code == 2

    with pytest.raises(SystemExit) as attn_missing:
        attention_cli.parse_args([])
    assert attn_missing.value.code == 2
    assert "--vllm_version is required" in capsys.readouterr().err
    parsed_attn = attention_cli.parse_args([flag, "v0.28.0"])
    assert parsed_attn.vllm_version == "v0.28.0"
    assert Path(parsed_attn.output_dir) == Path(profiling_data_dir("v0.28.0"))
    with pytest.raises(SystemExit) as attn_empty:
        attention_cli.parse_args([flag, ""])
    assert attn_empty.value.code == 2


def test_nixl_kv_read_benchmark_list_cases_runs_pure_cpu_with_blocked_torch_vllm(tmp_path):
    config = {
        "tensor_parallel_size": 1,
        "warmup": 1,
        "repeats": 1,
        "notification_wait_seconds": 1,
        "passes": 1,
        "shuffle_seed": 0,
        "kv_cache": {
            "regions": [{"count": 1, "block_bytes": 1024}],
            "block_size": 16,
            "num_gpu_blocks": 64,
            "resident_bytes_per_block": 1024,
        },
        "grid": [{"prompt_tokens": [64], "active_pairs": [1], "requests_in_flight": [1]}],
    }
    cfg_path = tmp_path / "nixl.json"
    cfg_path.write_text(json.dumps(config))
    omitted = _run_blocked_module(
        "frontier.profiling.collectives.nixl_kv_read_benchmark",
        ["--config", str(cfg_path), "--list-cases"],
    )
    assert omitted.returncode == 2
    assert "--vllm_version is required" in omitted.stderr

    for extra in (["--vllm_version", "v0.28.0"], ["--vllm-version", "step-5-preview"]):
        result = _run_blocked_module(
            "frontier.profiling.collectives.nixl_kv_read_benchmark",
            ["--config", str(cfg_path), "--list-cases", *extra],
        )
        assert result.returncode == 0, result.stderr
        assert "cases 1 passes 1 measurements 1" in result.stdout
    bad = _run_blocked_module(
        "frontier.profiling.collectives.nixl_kv_read_benchmark",
        ["--config", str(cfg_path), "--list-cases", "--vllm-version", ""],
    )
    assert bad.returncode == 2


def test_cpu_overhead_vllm_replay_parent_evidence_cli_and_roundtrip(tmp_path, monkeypatch):
    import hashlib
    from frontier.profiling.cpu_overhead import main as cpu_main

    # Parent evidence flags require --backend vllm.
    with pytest.raises(SystemExit) as wrong_backend:
        cpu_main.parse_args(["--vllm_version", "v0.10.2", "--backend", "sarathi", "--parent_evidence", "parent.json"])
    assert wrong_backend.value.code == 2

    with pytest.raises(SystemExit) as bad_sha:
        cpu_main.parse_args(["--vllm_version", "v0.10.2", "--backend", "vllm", "--parent_input_sha256", "not-hex"])
    assert bad_sha.value.code == 2

    with pytest.raises(SystemExit) as empty_parent:
        cpu_main.parse_args(["--vllm_version", "v0.10.2", "--backend", "vllm", "--parent_evidence", "  "])
    assert empty_parent.value.code == 2

    replay_file = tmp_path / "replay.jsonl"
    record = {
        "model_name": "tiny",
        "batch_size": 1,
        "tensor_parallel_degree": 1,
        "profiling_precision": "FP16",
        "num_prefill_tokens": 256,
        "num_decode_tokens": 3,
        "scheduling_mode": "sync",
        "schedule_ms": 0.1,
        "prepare_inputs_ms": 0.2,
        "sampler_ms": 0.3,
        "process_model_outputs_ms": 0.4,
        "step_wall_time_ms": 1.0,
    }
    replay_file.write_text(json.dumps(record) + "\n", encoding="utf-8")
    digest = hashlib.sha256(replay_file.read_bytes()).hexdigest()
    parent_json = tmp_path / "parent.json"
    parent_json.write_text(json.dumps({
        "vllm_version_label": "v0.28.0",
        "installed_vllm_version": "0.28.0",
        "runtime_versions": {"vllm": "0.28.0"},
        "declared_instrumentation": {
            "kind": "cpu_probe",
            "probe_schema": "vllm_cpu_probe.v1",
            "engine_fingerprint": digest[:16],
        },
        "source_sha256": {"replay.jsonl": digest},
    }), encoding="utf-8")
    out_root = tmp_path / "out"

    base_argv = [
        "cpu_overhead",
        "--backend", "vllm",
        "--vllm-version", "v0.28.0",
        "--vllm_cpu_overhead_input_file", str(replay_file),
        "--parent_evidence", str(parent_json),
        "--parent_input_sha256", digest,
        "--models", "tiny",
        "--num_tensor_parallel_workers", "1",
        "--batch_sizes", "1",
        "--precision", "FP16",
        "--output_dir", str(out_root),
    ]
    monkeypatch.setattr(sys, "argv", base_argv)
    cpu_main.main()
    assert list(out_root.glob("cpu_overhead/*/tiny/cpu_overhead.csv"))

    # Missing parent evidence or wrong sha256 fails closed before writing CSVs.
    bad_out = tmp_path / "bad_out"
    monkeypatch.setattr(sys, "argv", [
        *base_argv[:-1], str(bad_out), "--parent_input_sha256", "0" * 64,
    ])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        cpu_main.main()
    assert not list(bad_out.glob("cpu_overhead/*/tiny/cpu_overhead.csv"))

    monkeypatch.setattr(sys, "argv", [
        *base_argv[:-1], str(tmp_path / "missing_out"), "--parent_evidence", str(tmp_path / "missing.json"),
    ])
    with pytest.raises(FileNotFoundError, match="Parent evidence file"):
        cpu_main.main()


def test_nixl_read_profile_parent_evidence_and_expected_nodes(tmp_path):
    from frontier.attention.memory import AttentionKVCacheSelection, get_attention_kv_transfer_payload
    from frontier.attention.step5_memory import resolve_step5_kv_cache_capacity
    from frontier.config import ReplicaConfig
    from frontier.kv_cache_transfer.nixl_read_cost import NixlReadCost
    from tests.integration.step5_pd import nixl_read_profile
    from tests.integration.step5_pd.frontier_workload import CASES, DEVICES, MODEL

    topology = CASES["h200_32"]
    device, network_device = DEVICES[topology["gpu_type"]]
    tp, dp, block = nixl_read_profile.ENGINE["tensor_parallel_size"], topology["data_parallel_size"], nixl_read_profile.ENGINE["block_size"]
    replica = ReplicaConfig(
        model_name=MODEL, device=device, network_device=network_device,
        attn_tensor_parallel_size=tp, attn_dp=dp, moe_tensor_parallel_size=1,
        moe_expert_parallel_size=tp * dp, attention_backend="STEP5_DSA", kv_cache_dtype="auto",
    )
    capacity = resolve_step5_kv_cache_capacity(
        replica.model_config, block, AttentionKVCacheSelection.from_replica(replica, block_size=block)
    )
    prompt_tokens = 6144
    prefix = (prompt_tokens - 1) // block * block
    payload = get_attention_kv_transfer_payload(
        replica.model_config, capacity, prompt_tokens=prefix, tensor_parallel_size=tp,
        target_reserved_blocks=len(capacity.groups) * (prefix // block),
    )
    avg_mib = round(payload.transfer_bytes_per_rank / 2**20, 3)

    import hashlib

    logs_dir = tmp_path / "nodes"
    server_log_entries = []
    for node in ("n0", "n1"):
        node_dir = logs_dir / node
        node_dir.mkdir(parents=True)
        log_path = node_dir / "server.log"
        log_path.write_text(
            f"[metrics.py:1] KV Transfer metrics: Num successful transfers=4, "
            f"Num failed transfers=0, Avg xfer time (ms)=3.5, Avg MB per transfer={avg_mib}\n"
        )
        server_log_entries.append({
            "node": node,
            "sha256": hashlib.sha256(log_path.read_bytes()).hexdigest(),
        })
    parent = tmp_path / "parent.json"
    parent.write_text(json.dumps({
        "vllm_version_label": "step-5-preview",
        "installed_vllm_version": "0.1.dev22912+g8224bb82f",
        "runtime_versions": {"vllm": "0.1.dev22912+g8224bb82f"},
        "declared_instrumentation": {"kind": "none"},
        "observed_nodes": ["n0", "n1"],
        "server_logs": server_log_entries,
    }))
    deployment = tmp_path / "engine.json"
    deployment.write_text(json.dumps({
        "tensor_parallel_size": 8,
        "vllm_version_label": "step-5-preview",
        "installed_vllm_version": "0.1.dev22912+g8224bb82f",
    }))
    out = tmp_path / "nixl_read_cost.json"

    rc = nixl_read_profile.main([
        "--case", "h200_32",
        "--server-logs", str(logs_dir),
        "--prompt-tokens", str(prompt_tokens),
        "--profile-identity", "fixture-id",
        "--vllm-version", "step-5-preview",
        "--expected-nodes", "2",
        "--parent-evidence", str(parent),
        "--deployment-record", str(deployment),
        "--output", str(out),
    ])
    assert rc == 0
    doc = json.loads(out.read_text())
    assert doc["parent_provenance"]["vllm_version"] == "step-5-preview"
    assert doc["parent_provenance"]["expected_nodes"] == 2
    assert doc["parent_provenance"]["observed_nodes"] == 2
    assert len(doc["parent_provenance"]["server_logs"]) == 2
    assert len(doc["parent_provenance"]["parent_evidence"]) == 1
    assert doc["parent_provenance"]["deployment_record"]["path"] == str(deployment)
    NixlReadCost.from_file(out)

    with pytest.raises(ValueError, match="Expected 4 node server.log"):
        nixl_read_profile.main([
            "--vllm-version", "step-5-preview",
            "--case", "h200_32", "--server-logs", str(logs_dir),
            "--prompt-tokens", str(prompt_tokens), "--profile-identity", "fixture-id",
            "--expected-nodes", "4", "--output", str(tmp_path / "missing_nodes.json"),
        ])

    with pytest.raises(SystemExit) as bad_nodes:
        nixl_read_profile.main([
            "--vllm-version", "step-5-preview",
            "--case", "h200_32", "--server-logs", str(logs_dir),
            "--prompt-tokens", str(prompt_tokens), "--profile-identity", "fixture-id",
            "--expected-nodes", "0", "--output", str(tmp_path / "bad_nodes.json"),
        ])
    assert bad_nodes.value.code == 2


def _parse_json_stdout(stdout: str) -> dict:
    import re
    match = re.search(r"^\{", stdout, re.MULTILINE)
    assert match is not None, f"No JSON object found in stdout:\n{stdout}"
    return json.loads(stdout[match.start():])


@pytest.mark.parametrize("module,base_argv", [
    ("frontier.profiling.linear_op.main", ["--models", "qwen2_dense_test", "--num_tensor_parallel_workers", "1", "--num_tokens_list", "16"]),
    ("frontier.profiling.moe.main", ["--device", "h200", "--models", "Qwen3-30B-A3B-tiny", "--num_tensor_parallel_workers", "1", "--num_tokens_list", "16"]),
    ("frontier.profiling.attention.main", ["--models", "qwen2_dense_test", "--num_tensor_parallel_workers", "1", "--max_seq_len", "64", "--max_model_len", "64", "--precision", "BF16"]),
    ("frontier.profiling.collectives.main", ["--num_gpus", "4", "--num_workers_per_node_combinations", "2", "4"]),
])
def test_all_four_families_dry_run_pure_cpu_with_blocked_torch_and_vllm(
    tmp_path, module, base_argv
):
    dry_root = tmp_path / "unused_output"
    for extra in ([], ["--output_dir", str(dry_root)]):
        omitted = _run_blocked_module(module, [*base_argv, "--dry_run", *extra])
        assert omitted.returncode == 2
        assert "--vllm_version is required" in omitted.stderr

    for flag, expected_version in (
        ("--vllm_version", "v0.28.0"),
        ("--vllm-version", "step-5-preview"),
    ):
        result = _run_blocked_module(module, [*base_argv, "--output_dir", str(dry_root), "--dry_run", flag, expected_version])
        assert result.returncode == 0, result.stderr
        payload = _parse_json_stdout(result.stdout)
        steps = payload["profiled_steps"] if "profiled_steps" in payload else sum(
            model_plan["profiled_steps"] for model_plan in payload["models"].values()
        )
        assert steps > 0
        if "vllm_version" in payload:
            assert payload["vllm_version"] == expected_version
        assert not dry_root.exists()

    empty = _run_blocked_module(module, [*base_argv, "--dry_run", "--vllm-version", ""])
    assert empty.returncode == 2


def test_no_default_vllm_version_references_under_profiling():
    offenders = []
    for path in sorted((ROOT / "frontier/profiling").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "DEFAULT_VLLM_VERSION" or alias.asname == "DEFAULT_VLLM_VERSION":
                        offenders.append(f"{path.relative_to(ROOT)}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "DEFAULT_VLLM_VERSION" or alias.asname == "DEFAULT_VLLM_VERSION":
                        offenders.append(f"{path.relative_to(ROOT)}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.Name) and node.id == "DEFAULT_VLLM_VERSION":
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno} name DEFAULT_VLLM_VERSION")
            elif isinstance(node, ast.Attribute) and node.attr == "DEFAULT_VLLM_VERSION":
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno} attr DEFAULT_VLLM_VERSION")
    assert offenders == [], "Unexpected DEFAULT_VLLM_VERSION references:\n" + "\n".join(offenders)

