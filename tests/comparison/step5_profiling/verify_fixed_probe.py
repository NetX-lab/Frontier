#!/usr/bin/env python3
"""Verify an immutable Step small-probe stage without invoking platform tools."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _option_value(args, option):
    # Generated commands use separate, fully spelled options. argparse would
    # also accept abbreviations or --name=value, possibly overriding a prior value.
    matches = [i for i, arg in enumerate(args) if arg.startswith("--") and arg != "--"
               and option.startswith(arg.partition("=")[0])]
    _require(len(matches) == 1 and args[matches[0]] == option,
             f"expected exactly one explicit {option} argument")
    i = matches[0] + 1
    _require(i < len(args) and not args[i].startswith("-"), f"missing value for {option}")
    return args[i]


def _require_measurement_mode(family: str, args: list[str]) -> None:
    for token in args:
        option = token.partition("=")[0]
        dry = option.startswith("--dr") and ("--dry-run".startswith(option) or "--dry_run".startswith(option))
        help_only = token == "-h" or (len(option) >= 3 and "--help".startswith(option))
        _require(not (dry or help_only), f"{family} producer must run in measurement mode: {token}")


def _extract_job_tag(submission):
    return _option_value(submission[:-1], "--job-tag")  # The final argument is worker shell text.


def verify_sealed_scripts(stage, manifest, *, source_package_module):
    _require(manifest["submit_wrapper_command"] == source_package_module.submit_wrapper_command(stage),
             "submit_wrapper_command differs from stage submit_with_env.sh")
    submit = source_package_module.render_submit_script(manifest["submission_command"])
    wrapper = source_package_module.render_submit_with_env_script(stage, manifest["credential_env"])
    _require((stage / "submit.sh").read_bytes() == submit.encode("utf-8"),
             "submit.sh differs from manifest submission_command")
    _require((stage / "submit_with_env.sh").read_bytes() == wrapper.encode("utf-8"),
             "submit_with_env.sh differs from manifest credential_env")


def verify_launcher_and_scripts(stage, manifest, *, run_id, cloud_output, source_package_module,
                                submit_profiling_job_module, require_canonical_submission=True):
    submission = shlex.split(manifest["submission_command"])
    _require(submission[:4] == ["/data/ycfeng/tmp/stepmind-env/bin/python", "-u", "-B",
                                str(stage / "tests/comparison/step5_profiling/submit_profiling_job.py")],
             "unexpected profile launcher command")
    _require(_extract_job_tag(submission) == run_id, "profile launcher job_tag differs from run_id")
    source_package_module.validate_run_id(run_id)
    _require(submission[-1] == manifest["worker_command"], "launcher worker command differs from manifest")
    _require(("--preemptible" in submission[:-1]) == manifest["preemptible"], "preemptible flag differs from manifest")
    try:
        launcher = submit_profiling_job_module.parse_args(submission[4:])
    except SystemExit as error:
        raise ValueError("invalid profile launcher arguments") from error
    _require(launcher.job_tag == cloud_output.name, "profile launcher job_tag differs from cloud_output")
    fields = {key: manifest[key] for key in ("gpus", "cpus", "mem_gb", "gpu_tag", "charged_group",
                                             "timeout_seconds", "image", "preemptible", "worker_command")}
    for key, value in fields.items():
        _require(getattr(launcher, key) == value, f"profile launcher {key} differs from manifest")
    if require_canonical_submission:
        _require(manifest["submission_command"] == source_package_module.render_submission_command(stage, run_id, **fields),
                 "submission_command differs from canonical profile launcher command")
    verify_sealed_scripts(stage, manifest, source_package_module=source_package_module)


def _split_unquoted_shell_lines(text: str) -> list[str]:
    """Find command boundaries without changing the spelling of quoted arguments."""
    lines = []
    start = 0
    in_single = in_double = escaped = False
    for i, char in enumerate(text):
        if escaped:
            escaped = False
        elif char == "\\" and not in_single:
            escaped = True
        elif char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif char == "\n" and not (in_single or in_double):
            lines.append(text[start:i])
            start = i + 1
    _require(not in_single and not in_double and not escaped, "unterminated quote in worker command")
    if text:
        lines.append(text[start:])  # Keep an empty final command after a trailing delimiter.
    return lines


def _worker_producers(worker_command, cloud_output, expected_setup):
    """Validate every shell line; only canonical producers may follow the checksum check."""
    families = {"frontier.profiling.attention.step5_attn.main": "attention",
                "frontier.profiling.linear_op.main": "linear", "frontier.profiling.moe.main": "moe"}
    setup_prefix = "\n".join(expected_setup) + "\n"
    _require(worker_command.startswith(setup_prefix), "unexpected or missing worker setup commands")
    producer_lines = _split_unquoted_shell_lines(worker_command[len(setup_prefix):])
    q = shlex.quote
    _require(producer_lines, "missing worker producer block")
    for line in producer_lines:
        words = shlex.split(line)
        _require(words[:2] == ["bash", "tests/comparison/step5_profiling/run_on_worker.sh"]
                 and words[2:3] == ["-m"] and words[-4:-1] == ["2>&1", "|", "tee"]
                 and line == shlex.join(words[:-4]) + " 2>&1 | tee " + q(words[-1]),
                 "unexpected worker producer invocation")
        log = Path(words[-1])
        _require(log.parent == cloud_output and log.name.endswith("_worker.log"), "unexpected worker log destination")
        args = words[2:-4]
        _require(len(args) >= 2 and args[1] in families, "unknown worker producer module")
        family = families[args[1]]
        option = "--output-dir" if family == "attention" else "--output_dir"
        _require(_option_value(args, option) == str(cloud_output / family),
                 f"worker {family} {option} differs from cloud_output / {family}")
        yield family, args


def dry_run(command, *, stage, env):
    text = subprocess.check_output(command, cwd=stage, env=env, text=True)
    lines = text.splitlines()
    json_start = lines.index("{")
    return json.loads("\n".join(lines[json_start:])), lines[:json_start]


def verify(stage):
    stage = Path(stage).resolve(strict=True)
    manifest = json.loads((stage / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        actual = hashlib.sha256((stage / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Staged payload checksum differs: {name}")
    expected_files = set(manifest["sha256"]) | {"manifest.json"}
    actual_files = {str(path.relative_to(stage)) for path in stage.rglob("*") if path.is_file()}
    if actual_files != expected_files:
        raise ValueError("Staged file inventory differs from manifest")
    # In standalone mode these helpers are payload: check their hashes before importing.
    for helper in ("source_package.py", "submit_profiling_job.py"):
        _require(f"tests/comparison/step5_profiling/{helper}" in manifest["sha256"], f"missing sealed helper: {helper}")
    if __package__:
        from . import source_package, submit_profiling_job
    else:
        import source_package
        import submit_profiling_job

    p0 = manifest["purpose"] == "P0_ROLE_COMPUTE_PROFILES_NOT_COMPLETE_ADMISSION"
    _require(p0 or manifest["purpose"] == "SMALL_OPERATOR_PROBE_ONLY_NOT_CANONICAL_SERVING_QUALIFICATION",
             "unsupported probe purpose")
    plan = manifest["measurement_plan"] if p0 else None
    resources = (plan["gpu_tag"], plan["charged_group"], 1) if p0 else ("H200", "step_main", 1)
    _require((manifest["gpu_tag"], manifest["charged_group"], manifest["gpus"]) == resources,
             "probe GPU tag, charged group or GPU count differs from plan")
    if p0:
        _require(manifest["preemptible"] is False, "P0 profile must not be preemptible")
    _require(type(manifest["preemptible"]) is bool, "preemptible must be a boolean")
    _require(manifest["timeout_seconds"] == (plan["timeout_seconds"] if p0 else 3600),
             "probe timeout differs from plan")
    run_id = _extract_job_tag(shlex.split(manifest["submission_command"]))
    cloud_output = source_package.validate_cloud_output(manifest["cloud_output"])
    _require(cloud_output == source_package.job_output(source_package.CLOUD_ROOT, run_id),
             "cloud_output must match CLOUD_ROOT / run_id")
    _require(manifest["source_mount"] == str(stage), "source_mount must match stage")
    verify_launcher_and_scripts(stage, manifest, run_id=run_id, cloud_output=cloud_output,
                                source_package_module=source_package, submit_profiling_job_module=submit_profiling_job)
    attention_args = manifest["attention_arguments"]
    _require_measurement_mode("attention", attention_args)
    _require(_option_value(attention_args, "--output-dir") == str(cloud_output / "attention"),
             "attention_arguments --output-dir differs from cloud_output / attention")
    linear_root = cloud_output / "linear"
    for path in manifest["linear_plan"]["csv_paths"].values():
        _require(linear_root in Path(path).parents
                 and Path(os.path.normpath(linear_root)) in Path(os.path.normpath(path)).parents,
                 f"linear CSV path must be under {linear_root}: {path}")
    reference = plan.get("native_reference") if p0 else None
    expected_setup = source_package.render_probe_worker_setup(
        cloud_output, run_id, manifest["workload"]["path"],
        tmp_root="/data/ycfeng/tmp/step5_p0_profiles" if p0 else "/data/ycfeng/tmp/step5_fixed_probe",
        check_gpu=p0, routing_strategy=reference["routing_strategy"] if reference is not None else None)
    producers = list(_worker_producers(manifest["worker_command"], cloud_output, expected_setup))
    for family, args in producers:
        _require_measurement_mode(family, args)
    _require([args[2:] for family, args in producers if family == "attention"] == [attention_args],
             "worker attention invocation differs from attention_arguments")
    if p0:
        commands = manifest["producer_commands"]
        _require([(cmd["family"], cmd["method"]) for cmd in commands] == [
            ("linear", "cuda_event"), ("moe", "cuda_event"), ("linear", "record_function"),
            ("moe", "record_function"), ("attention", "both_native_families")], "unexpected P0 producer sequence")
        for cmd in commands:
            _require_measurement_mode(cmd["family"], cmd["arguments"])
            if cmd["family"] in ("linear", "moe"):
                _require(_option_value(cmd["arguments"], "--profile_method") == cmd["method"],
                         f"P0 {cmd['family']} --profile_method differs from manifest method")
        _require(producers == [(cmd["family"], cmd["arguments"]) for cmd in commands],
                 "worker invocations differ from producer_commands")
    else:
        _require([(family, _option_value(args, "--profile_method") if family == "linear" else "both_native_families")
                  for family, args in producers] == [("attention", "both_native_families"), ("linear", "cuda_event"),
                                                     ("linear", "record_function")], "unexpected fixed probe producers")
    # A plan that names a native reference stages its own plan and model config.
    if reference is not None:
        relative = "data/config/models/stepfun-ai__Step-5-Preview.json"
        committed = subprocess.check_output(
            ["git", "show", f"{plan['model_config_revision']}:{relative}"], cwd=manifest["source"]["repository"])
        if (json.loads((stage / "profile_artifacts/profile_plan.json").read_text()) != plan
                or (stage / relative).read_bytes() != committed or plan["source"] != manifest["source"]):
            raise ValueError("Staged profile plan, source or model config differs from the committed bytes")
    for name in ("submit.sh", "submit_with_env.sh"):
        subprocess.run(["bash", "-n", str(stage / name)], check=True)
    subprocess.run(["bash", "-n"], input=manifest["worker_command"], text=True, check=True)
    env = {**os.environ, "PYTHONPATH": f"{stage}:{stage / 'offline_site'}",
            "PYTHONDONTWRITEBYTECODE": "1", "VLLM_TARGET_DEVICE": "cpu"}
    if reference is not None:
        env.update(VLLM_MOE_ROUTING_SIMULATION_STRATEGY=reference["routing_strategy"],
                   VLLM_MOE_SKIP_PADDING="1")
    command = [sys.executable, "-B", "-m", "frontier.profiling.attention.step5_attn.main",
               *attention_args, "--dry-run"]
    attention, attention_logs = dry_run(command, stage=stage, env=env)
    _require((attention["rows"], attention["gpu_active_rows"]) == (
        manifest["expected_attention_event_rows"], manifest["expected_attention_gpu_active_rows"]),
        "attention row counts differ from plan")
    policy = manifest["measurement_plan"] if p0 else manifest["native_probe_policy"]
    for result_key, policy_key in (("native_max_num_seqs", "max_num_seqs"),
                                   ("native_max_num_batched_tokens", "max_num_batched_tokens"),
                                   ("cudagraph_capture_sizes", "cudagraph_capture_sizes")):
        _require(attention[result_key] == policy[policy_key], f"attention {result_key} differs from policy")
    _require(not attention["enable_chunked_prefill"], "attention chunked prefill must be disabled")
    dry_runs = {}
    logs = {"attention": attention_logs}
    for family, args in producers:
        if family != "linear":
            continue
        method = _option_value(args, "--profile_method")
        _require(method not in dry_runs, "duplicate linear dry-run method")
        result, messages = dry_run([sys.executable, "-B", *args, "--dry_run"], stage=stage, env=env)
        _require(result.get("profile_method") == method, "linear dry run profile_method differs from expected method")
        planned = result["models"]["stepfun-ai/Step-5-Preview"]["plans"]
        _require(sorted(result["num_tokens"]) == manifest["linear_plan"]["num_tokens"], "linear token counts differ")
        _require(planned == manifest["linear_plan"]["plans"], "linear dry-run plan differs from manifest")
        dry_runs[method] = "PASS"
        logs[method] = messages
    _require(set(dry_runs) == {"cuda_event", "record_function"}, "linear dry-run methods differ from plan")
    moe_runs = {}
    if p0:
        role = manifest["measurement_role"]
        _require(attention["role"] == role, "attention measurement role differs from manifest")
        expected = manifest["measurement_plan"]["roles"][role]
        for command in manifest["producer_commands"]:
            if command["family"] != "moe":
                continue
            _require(command["method"] not in moe_runs, "duplicate MoE dry-run method")
            result, messages = dry_run([sys.executable, "-B", *command["arguments"], "--dry_run"],
                                       stage=stage, env=env)
            _require(result.get("profile_method") == command["method"],
                     "MoE dry run profile_method differs from expected method")
            _require(sorted(result["num_tokens"]) == sorted(expected["moe_tokens"]), "MoE token counts differ")
            model = result["models"]["stepfun-ai/Step-5-Preview"]
            _require(model["tensor_parallel_sizes"] == [1], "MoE dry run must use TP1")
            _require(set(model["local_experts_by_expert_parallel_size"]) == {
                str(topology["expert_parallel"]) for topology in plan["serving_topologies_per_role"].values()},
                "MoE expert parallel sizes differ from plan")
            _require(len(model["routed_layer_groups"]) == 2, "MoE dry run must cover two routed layer groups")
            moe_runs[command["method"]] = {"status": "PASS", "profiled_steps": model["profiled_steps"],
                                             "routed_layer_groups": model["routed_layer_groups"]}
            logs["moe_" + command["method"]] = messages
        _require(set(moe_runs) == {"cuda_event", "record_function"}, "MoE dry-run methods differ from plan")
    workload = stage / manifest["workload"]["path"]
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=workload, check=True,
                   stdout=subprocess.PIPE, text=True)
    return {"status": "PASS", "staged_files": len(manifest["sha256"]),
            "stage": str(stage), "manifest_sha256": hashlib.sha256(
                (stage / "manifest.json").read_bytes()).hexdigest(),
            "attention_event_rows": attention["rows"],
            "attention_gpu_active_rows": attention["gpu_active_rows"],
            "linear_rows": 2 * manifest["linear_plan"]["expected_rows_per_method"], "linear_dry_runs": dry_runs,
            **({"moe_dry_runs": moe_runs, "measurement_role": manifest["measurement_role"]} if p0 else {}),
            "dry_run_logs": logs,
            "platform_operations": 0, "admitted": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.stage)
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(text)
    print(text, end="")


if __name__ == "__main__":
    sys.dont_write_bytecode = True  # A sibling import must not add files to the sealed stage.
    main()
