"""Offline reached-shape, immutable-workload and isolated native-policy checks."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from frontier.profiling.common.model_config import ModelConfig
from frontier.profiling.attention.step5_attn import main
from frontier.profiling.attention.step5_attn.inputs import read_profile_inputs

SCRIPTS = Path(__file__).resolve().parents[1] / "comparison/step5_profiling"
sys.path.insert(0, str(SCRIPTS))
import stage_profile_package as job  # noqa: E402


def probe_cells():
    return read_profile_inputs(job.REPO_ROOT / job.PROBE_INPUTS, cudagraph_capture_sizes=(1, 2))


def test_reached_shapes_are_not_a_cartesian_grid_or_qps_batch_guess():
    cells = probe_cells()
    assert len(cells) == 18
    assert {cell.global_layer_id for cell in cells} == {0, 3}
    prefill = [cell for cell in cells if cell.phase == "prefill"]
    assert {(cell.query_lens, cell.context_lens) for cell in prefill} == {
        ((6144,), (0,)), ((16,), (6128,))}
    assert {cell.graph_mode for cell in prefill} == {"none"}
    decode = [cell for cell in cells if cell.phase == "decode"]
    assert {cell.batch_size for cell in decode} == {1, 2}
    assert {cell.context_lens[0] for cell in decode} == {6144, 6656, 7160, 7167}
    assert {cell.graph_mode for cell in decode} == {"full"}
    config = ModelConfig.from_model_name("stepfun-ai/Step-5-Preview")
    for cell in cells:
        workload = cell.workload(config, block_size=16, max_model_len=7168)
        assert max(workload.sequence_lengths) <= 7168
        if cell.global_layer_id == 3:
            assert all(context % config.sparse_config["region_block_size"] == 0
                       for context in cell.context_lens)
    assert max(max(cell.sequence_lens) for cell in cells) == 7168


@pytest.mark.parametrize("records", [[], [{"global_layer_id": 0, "query_lens": [1],
                                         "context_lens": [6144], "phase": "prefill"}]])
def test_explicit_inputs_reject_empty_or_false_prefill(tmp_path, records):
    path = tmp_path / "inputs.json"
    path.write_text(json.dumps(records))
    with pytest.raises(ValueError):
        read_profile_inputs(path, cudagraph_capture_sizes=(1, 2))


def test_explicit_inputs_reject_duplicate_cells(tmp_path):
    path = tmp_path / "inputs.json"
    record = json.loads((job.REPO_ROOT / job.PROBE_INPUTS).read_text())[0]
    path.write_text(json.dumps([record, record]))
    with pytest.raises(ValueError, match="distinct"):
        read_profile_inputs(path, cudagraph_capture_sizes=(1, 2))


def test_probe_manifest_uses_the_existing_producers_and_complete_native_policy(tmp_path, capsys):
    stage = tmp_path / "not_created"
    manifest = job.describe_probe(stage)
    assert not stage.exists()
    assert manifest["purpose"].startswith("SMALL_OPERATOR_PROBE_ONLY")
    assert manifest["gpu_tag"] == "H200" and manifest["charged_group"] == "step_main"
    assert (manifest["gpus"], manifest["cpus"], manifest["mem_gb"]) == (1, 8, 32)
    assert manifest["expected_attention_event_rows"] == 18
    assert manifest["expected_attention_gpu_active_rows"] == 4
    assert manifest["expected_linear_rows"] == 16
    assert manifest["linear_plan"]["num_tokens"] == [1, 2, 16, 6144]
    assert manifest["workload"]["sha256"]["manifest.json"] == job.WORKLOAD_MANIFEST_SHA256
    assert manifest["workload"]["sha256"]["SHA256SUMS"] == job.WORKLOAD_SUMS_SHA256
    assert manifest["workload"]["upstream_commit"] == "68f891b"
    assert not manifest["admitted"] and len(manifest["blocks"]) == 3
    policy = manifest["native_probe_policy"]
    assert policy["max_num_seqs"] == 2
    assert policy["max_num_batched_tokens"] >= policy["max_model_len"] == 7168
    assert policy["cudagraph_capture_sizes"] == [1, 2]
    assert not policy["enable_chunked_prefill"] and not policy["enable_prefix_caching"]
    worker = manifest["worker_command"]
    assert worker.count("-m frontier.profiling.attention.step5_attn.main") == 1
    assert worker.count("-m frontier.profiling.linear_op.main") == 2
    assert worker.count("--max_tokens 6144") == 2
    assert "--max-time-cv 0.05" in worker and "--profile-iterations 10" in worker
    assert "--device h200" in worker and "tee" in worker and "set -euo pipefail" in worker
    assert "--gpu-tag H200 --charged-group step_main" in manifest["submission_command"]
    assert shlex.split(manifest["submission_command"])[-1] == worker
    subprocess.run(["bash", "-n"], input=worker, text=True, check=True)
    main.main([*manifest["attention_arguments"], "--dry-run"])
    result = json.loads(capsys.readouterr().out)
    assert result["rows"] == 18 and result["gpu_active_rows"] == 4
    assert result["native_max_num_seqs"] == 2
    assert result["native_max_num_batched_tokens"] == 14336
    assert not result["enable_chunked_prefill"]


@pytest.mark.parametrize("gpus", [0, 2, 8])
def test_probe_rejects_distributed_allocations(tmp_path, gpus):
    with pytest.raises(ValueError, match="isolated"):
        job.describe_probe(tmp_path, gpus=gpus)


def test_workload_mismatch_rejected_before_staging(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "WORKLOAD_MANIFEST_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="immutable D18"):
        job.describe_probe(tmp_path)
    assert not (tmp_path / "manifest.json").exists()


@pytest.mark.parametrize("driver,compat", [("570.124.06", "1"), ("580.82.07", "0"), ("590.1", "0")])
def test_worker_checks_driver_before_python_without_loading_old_compat_on_new_hosts(tmp_path, driver, compat):
    binaries = tmp_path / "bin"
    binaries.mkdir()
    for name, content in {
        "nvidia-smi": f'#!/bin/bash\necho "{driver}"\n',
        "python3": '#!/bin/bash\nif [ "$1" = "-" ]; then exit 0; fi\n'
                   'echo "COMPAT=$VLLM_ENABLE_CUDA_COMPATIBILITY LD=${LD_LIBRARY_PATH-}"\n',
    }.items():
        path = binaries / name
        path.write_text(content)
        path.chmod(0o755)
    env = {**os.environ, "PATH": f"{binaries}:{os.environ['PATH']}",
           "TMPDIR": str(tmp_path), "LD_LIBRARY_PATH": "/fixture/native/lib"}
    result = subprocess.run(["bash", str(job.REPO_ROOT / "tests/comparison/step5_profiling/run_on_worker.sh"),
                             "-c", "CPU_STUB_ONLY"], env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.index("WORKER_HOST_DRIVER") < result.stdout.index("COMPAT=")
    assert f"COMPAT={compat}" in result.stdout
    assert ("/usr/local/cuda-13.0/compat" in result.stdout) == (compat == "1")


def test_stage_copies_exact_workload_and_hashes_every_payload(tmp_path):
    dependencies = tmp_path / "site"
    dependencies.mkdir()
    (dependencies / "dependency_fixture.py").write_text("# CPU-only package fixture\n")
    stage = tmp_path / "stage"
    manifest = job.stage_probe(stage, dependency_site=dependencies)
    for relative_path, digest in manifest["sha256"].items():
        assert hashlib.sha256((stage / relative_path).read_bytes()).hexdigest() == digest
    for path in (job.REPO_ROOT / job.WORKLOAD).iterdir():
        assert (stage / job.WORKLOAD / path.name).read_bytes() == path.read_bytes()
    assert (stage / job.PROBE_INPUTS).is_file()
    assert (stage / "tests/comparison/step5_profiling/verify_fixed_probe.py").is_file()
    assert (stage / "tests/comparison/step5_profiling/judge_attention_smoke.py").is_file()
    assert not (stage / "task_memory").exists()
    assert not any("stepmind_env.sh" in name for name in manifest["sha256"])
    with pytest.raises(FileExistsError):
        job.stage_probe(stage, dependency_site=dependencies)


def stage_fixed_probe(tmp_path, monkeypatch, cloud_root):
    monkeypatch.delenv("STEPMIND_ENV", raising=False)
    if cloud_root is None:
        monkeypatch.delenv("CLOUD_ROOT", raising=False)
    else:
        monkeypatch.setenv("CLOUD_ROOT", cloud_root)
    stage, site = tmp_path / "stage", tmp_path / "offline deps"
    site.mkdir()
    subprocess.run([sys.executable, "-B", str(SCRIPTS / "stage_profile_package.py"),
                    "--fixed-workload-probe", "--stage", str(stage), "--dependency-site", str(site),
                    "--run-id", "cpu probe"], env={**os.environ, "PYTHONPATH": str(job.REPO_ROOT)},
                   cwd=job.REPO_ROOT, stdout=subprocess.DEVNULL, check=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    verifier = stage / "tests/comparison/step5_profiling/verify_fixed_probe.py"
    return stage, [sys.executable, "-B", str(verifier), "--stage", str(stage)]


@pytest.mark.parametrize("root", [None, "/mnt/codesign-exp/reviewer/team profiles"], ids=["default", "override"])
def test_staged_fixed_probe_verifies_offline(tmp_path, monkeypatch, root):
    stage, verify = stage_fixed_probe(tmp_path, monkeypatch, root)
    result = json.loads(subprocess.check_output(verify, text=True))
    assert result["stage"] == str(stage)
    assert result["status"] == "PASS" and result["platform_operations"] == 0


def test_staged_fixed_probe_rejects_wrong_destinations(tmp_path, monkeypatch):
    root = "/mnt/codesign-exp/reviewer/team profiles"
    stage, verify = stage_fixed_probe(tmp_path, monkeypatch, root)
    path = stage / "manifest.json"
    manifest = json.loads(path.read_text())
    submission = shlex.split(manifest["submission_command"])
    tag = submission.index("--job-tag") + 1
    run_id = submission[tag]
    for configured, claimed_run, destination, error in (
        ("/tmp/out", run_id, f"/tmp/out/{run_id}", "cloud_output must be under"),
        ("/mnt/codesign-exp/../out", run_id, f"/mnt/codesign-exp/../out/{run_id}", "cloud_output must be under"),
        (root, run_id, f"relative/{run_id}", "cloud_output must be absolute"),
        (root, run_id, f"/mnt/codesign-exp/other/{run_id}", "cloud_output must match"),
        (root, "other run", f"{root}/{run_id}", "cloud_output must match"),
        (root, "nested/run", f"{root}/nested/run", "run_id must be a single nonempty path component"),
        (root, "", root, "run_id must be a single nonempty path component"),
    ):
        submission[tag] = claimed_run
        path.write_text(json.dumps({**manifest, "cloud_output": destination, "submission_command": shlex.join(submission)}))
        result = subprocess.run(verify, env={**os.environ, "CLOUD_ROOT": configured}, text=True, capture_output=True)
        assert result.returncode != 0 and error in result.stderr, (destination, result.stderr)


def test_optimized_verifier_rejects_mismatched_root(tmp_path, monkeypatch):
    _, verify = stage_fixed_probe(tmp_path, monkeypatch, "/mnt/codesign-exp/reviewer/team profiles")
    result = subprocess.run(verify, env={**os.environ, "CLOUD_ROOT": "/mnt/codesign-exp/reviewer/other",
                                         "PYTHONOPTIMIZE": "1"}, text=True, capture_output=True)
    assert result.returncode != 0 and "cloud_output must match CLOUD_ROOT / run_id" in result.stderr


def reject_before_dry_run(stage, monkeypatch, error, *, optimized=False):
    import verify_fixed_probe

    with monkeypatch.context() as patch:
        patch.setattr(verify_fixed_probe, "dry_run", lambda *a, **kw: pytest.fail("unexpected dry run"))
        with pytest.raises(ValueError, match=error):
            verify_fixed_probe.verify(stage)
    if optimized:
        verifier = stage / "tests/comparison/step5_profiling/verify_fixed_probe.py"
        result = subprocess.run([sys.executable, "-B", str(verifier), "--stage", str(stage)], cwd=stage.parent,
                                env={**os.environ, "PYTHONOPTIMIZE": "1", "PYTHONPATH": ""},
                                text=True, capture_output=True)
        assert result.returncode != 0 and f"ValueError: {error}" in result.stderr, result.stderr


def test_fixed_probe_binds_sealed_scripts_to_manifest(tmp_path, monkeypatch):
    import source_package
    import submit_profiling_job
    from verify_fixed_probe import verify

    stage, site, run_id = tmp_path / "stage", tmp_path / "site", "review check"
    site.mkdir()
    root_a, root_b = (Path("/mnt/codesign-exp/review") / leaf for leaf in ("a", "b"))
    monkeypatch.setenv("CLOUD_ROOT", str(root_a))
    monkeypatch.setattr(job, "CLOUD_ROOT", root_a)
    monkeypatch.setattr(source_package, "CLOUD_ROOT", root_a)
    manifest = job.stage_probe(stage, run_id, dependency_site=site)
    assert submit_profiling_job.parse_args(shlex.split(manifest["submission_command"])[4:]).job_tag == run_id
    assert verify(stage)["status"] == "PASS"

    path = stage / "manifest.json"
    for key, value, error in (("credential_env", str(tmp_path / "other.sh"), "submit_with_env.sh differs"),
                              ("submit_wrapper_command", "bash other.sh", "submit_wrapper_command differs")):
        path.write_text(json.dumps({**manifest, key: value}))
        reject_before_dry_run(stage, monkeypatch, error)

    # All metadata agrees on destination B, while the intact and correctly hashed scripts launch A.
    monkeypatch.setattr(job, "CLOUD_ROOT", root_b)
    monkeypatch.setattr(source_package, "CLOUD_ROOT", root_b)
    monkeypatch.setenv("CLOUD_ROOT", str(root_b))
    other = job.describe_probe(stage, run_id)
    path.write_text(json.dumps({**other, "sha256": manifest["sha256"]}))
    reject_before_dry_run(stage, monkeypatch, "submit.sh differs from manifest submission_command", optimized=True)


@pytest.mark.parametrize("p0", [True, False], ids=["P0_PREFILL", "fixed"])
def test_sealed_worker_rejects_extra_producer(tmp_path, monkeypatch, p0):
    from source_package import render_submit_script
    from verify_fixed_probe import verify

    stage, site = tmp_path / "stage", tmp_path / "site"
    site.mkdir()
    if p0:
        manifest = job.stage_p0_profiles(stage, "review check", role="PREFILL", dependency_site=site)
        assert len(manifest["producer_commands"]) == 5
        assert verify(stage)["status"] == "PASS"
    else:
        manifest = job.stage_probe(stage, "review check", dependency_site=site)
    worker = manifest["worker_command"]
    linear = next(line for line in worker.splitlines() if " -m frontier.profiling.linear_op.main " in line)
    manifest["worker_command"] = worker + "\n" + linear.replace("bash tests/", "./tests/", 1)
    submission = shlex.split(manifest["submission_command"])
    submission[-1] = manifest["worker_command"]
    manifest["submission_command"] = shlex.join(submission)
    script = stage / "submit.sh"
    script.write_text(render_submit_script(manifest["submission_command"]))
    manifest["sha256"]["submit.sh"] = hashlib.sha256(script.read_bytes()).hexdigest()
    (stage / "manifest.json").write_text(json.dumps(manifest))
    reject_before_dry_run(stage, monkeypatch, "unexpected worker producer invocation", optimized=True)


@pytest.mark.parametrize("option,value,error", [
    ("--job-tag", "-trial", "missing value for --job-tag"),
    ("--cpus", "4", "profile launcher cpus differs from manifest"),
    ("--cpus", "not-an-int", "invalid profile launcher arguments"),
    ("--image", "other", "profile launcher image differs from manifest"),
])
def test_sealed_launcher_options_must_parse_and_match_manifest(tmp_path, monkeypatch, option, value, error):
    stage, site = tmp_path / "stage", tmp_path / "site"
    site.mkdir()
    manifest = job.describe_probe(stage, "review check")
    submission = shlex.split(manifest["submission_command"])
    submission[submission.index(option) + 1] = value
    manifest["submission_command"] = shlex.join(submission)
    job.stage_package(stage, manifest, repo_root=job.REPO_ROOT, dependency_site=site,
                      additional_paths=(job.WORKLOAD, job.PROBE_INPUTS))
    reject_before_dry_run(stage, monkeypatch, error)


def test_sealed_duplicate_job_tag_is_rejected(tmp_path):
    from verify_fixed_probe import verify

    stage, site = tmp_path / "stage", tmp_path / "site"
    site.mkdir()
    manifest = job.describe_probe(stage, "review check")
    args = shlex.split(manifest["submission_command"])
    args[-1:-1] = ["--job-tag", "rerun"]
    manifest["submission_command"] = shlex.join(args)
    job.stage_package(stage, manifest, repo_root=job.REPO_ROOT, dependency_site=site,
                      additional_paths=(job.WORKLOAD, job.PROBE_INPUTS))
    assert (stage / "submit.sh").read_text().endswith(manifest["submission_command"] + "\n")
    with pytest.raises(ValueError, match="exactly one explicit --job-tag"):
        verify(stage)


@pytest.mark.parametrize("options", [[], ["--job-tag"], ["--job-tag=rerun"], ["--job-tag", "--gpus", "1"],
                                     ["--job-tag", "review check", "--job=rerun"]])
def test_job_tag_must_be_one_unambiguous_launcher_option(options):
    from verify_fixed_probe import _extract_job_tag

    with pytest.raises(ValueError, match="--job-tag"):
        _extract_job_tag([*options, "worker mentions --job-tag rerun"])


@pytest.mark.parametrize("field", ["attention_arguments", "csv_paths", "attention", "linear", "moe"])
def test_verifier_rejects_disagreeing_producer_destinations(tmp_path, field):
    from verify_fixed_probe import verify

    stage, site = tmp_path / "stage", tmp_path / "site"
    site.mkdir()
    manifest = job.describe_p0_profiles(stage, "review check", role="PREFILL")
    output = Path(manifest["cloud_output"])
    if field == "attention_arguments":
        args = manifest[field]
        args[args.index("--output-dir") + 1] = str(output / "other")
        error = "attention_arguments --output-dir"
    elif field == "csv_paths":
        manifest["linear_plan"][field]["record_function"] = str(output / "linear/../other.csv")
        error = "linear CSV path must be under"
    else:
        option = "--output-dir" if field == "attention" else "--output_dir"
        original = shlex.join([option, str(output / field)])
        worker = manifest["worker_command"].replace(original, shlex.join([option, str(output / "other")]), 1)
        assert worker != manifest["worker_command"]
        manifest["worker_command"] = worker
        manifest["submission_command"] = shlex.join([*shlex.split(manifest["submission_command"])[:-1], worker])
        error = f"worker {field} {option}"
    inputs = manifest["measurement_plan"]["roles"]["PREFILL"]["input_file"]
    job.stage_package(stage, manifest, repo_root=job.REPO_ROOT, dependency_site=site,
                      additional_paths=(job.WORKLOAD, inputs))
    with pytest.raises(ValueError, match=error):
        verify(stage)


def stage_review_probe(tmp_path, role=None):
    stage, site = tmp_path / "stage", tmp_path / "site"
    site.mkdir()
    if role is None:
        manifest = job.stage_probe(stage, "review check", dependency_site=site)
    else:
        manifest = job.stage_p0_profiles(stage, "review check", role=role, dependency_site=site)
    return stage, manifest


def reseal_script(stage, manifest, name, content):
    (stage / name).write_bytes(content)
    manifest["sha256"][name] = hashlib.sha256(content).hexdigest()
    (stage / "manifest.json").write_text(json.dumps(manifest))


def reseal_submission(stage, manifest, *, worker=None):
    from source_package import render_submit_script

    if worker is not None:
        manifest["worker_command"] = worker
        manifest["submission_command"] = shlex.join([*shlex.split(manifest["submission_command"])[:-1], worker])
    reseal_script(stage, manifest, "submit.sh", render_submit_script(manifest["submission_command"]).encode("utf-8"))


@pytest.mark.parametrize("role,family,flag", [
    (None, "attention", "--dry-run"), (None, "attention", "--dr"),
    (None, "linear", "--dry_run"), (None, "linear", "--dr"),
    ("PREFILL", "moe", "--dry_run"), ("PREFILL", "moe", "--dr"),
    ("PREFILL", "linear", "--dry_run"), ("PREFILL", "attention", "--dry-run"),
])
def test_sealed_producers_require_measurement_mode(tmp_path, monkeypatch, role, family, flag):
    stage, manifest = stage_review_probe(tmp_path, role)
    output_option = "--output-dir" if family == "attention" else "--output_dir"
    destination = shlex.join([output_option, str(Path(manifest["cloud_output"]) / family)])
    worker = manifest["worker_command"].replace(destination, f"{flag} {destination}", 1)
    assert worker != manifest["worker_command"]
    if family == "attention":
        args = manifest["attention_arguments"]
        args.insert(args.index(output_option), flag)
    if role is not None:
        args = next(cmd["arguments"] for cmd in manifest["producer_commands"] if cmd["family"] == family)
        args.insert(args.index(output_option), flag)
    reseal_submission(stage, manifest, worker=worker)
    reject_before_dry_run(stage, monkeypatch, f"{family} producer must run in measurement mode", optimized=True)


@pytest.mark.parametrize("flag", ["--dry", "--dry-", "--dry_r", "--dr=yes", "-h", "--h", "--he", "--help"])
def test_measurement_mode_rejects_planning_and_help_aliases(flag):
    from verify_fixed_probe import _require_measurement_mode

    with pytest.raises(ValueError, match="producer must run in measurement mode"):
        _require_measurement_mode("linear", [flag])


@pytest.mark.parametrize("options", [["--fixed-workload-probe"], ["--p0-role", "PREFILL"]], ids=["fixed", "P0_PREFILL"])
def test_staged_probe_verifies_with_quoted_newlines(tmp_path, monkeypatch, options):
    import source_package
    from verify_fixed_probe import verify

    root = Path("/mnt/codesign-exp/reviewer/team profiles\narchive")
    monkeypatch.setenv("CLOUD_ROOT", str(root))
    monkeypatch.setattr(source_package, "CLOUD_ROOT", root)  # Already imported in this interpreter.
    stage, site = tmp_path / "stage", tmp_path / "site"
    site.mkdir()
    subprocess.run([sys.executable, "-B", str(SCRIPTS / "stage_profile_package.py"), *options,
                    "--stage", str(stage), "--run-id", "review check", "--dependency-site", str(site)],
                   env={**os.environ, "PYTHONPATH": str(job.REPO_ROOT)}, stdout=subprocess.DEVNULL, check=True)
    receipt = verify(stage)
    assert (receipt["status"], receipt["platform_operations"]) == ("PASS", 0)

    verifier = stage / "tests/comparison/step5_profiling/verify_fixed_probe.py"
    monkeypatch.delenv("PYTHONPATH", raising=False)
    receipt = json.loads(subprocess.check_output([sys.executable, "-B", str(verifier), "--stage", str(stage)],
                         cwd=tmp_path, env={**os.environ, "PYTHONOPTIMIZE": "1"}, text=True))
    assert (receipt["status"], receipt["platform_operations"]) == ("PASS", 0)


def test_worker_line_splitter_preserves_quotes_escapes_and_trailing_empty_line():
    from verify_fixed_probe import _split_unquoted_shell_lines

    lines = [shlex.quote("it's a\npath"), '"line one\\\"\nline two"', "escaped\\\nnewline", ""]
    assert _split_unquoted_shell_lines("\n".join(lines)) == lines
    for unfinished in ["'path", '"path', "path\\"]:
        with pytest.raises(ValueError, match="unterminated quote in worker command"):
            _split_unquoted_shell_lines(unfinished)


@pytest.mark.parametrize("role", [None, "PREFILL", "DECODE"], ids=["fixed", "P0_PREFILL", "P0_DECODE"])
def test_sealed_worker_requires_ordered_setup(tmp_path, monkeypatch, role):
    from verify_fixed_probe import verify

    stage, manifest = stage_review_probe(tmp_path, role)
    assert verify(stage)["status"] == "PASS"
    lines = manifest["worker_command"].split("\n")
    assert lines[0] == "set -euo pipefail"
    for changed in (lines[1:], [lines[1], lines[0], *lines[2:]]):
        reseal_submission(stage, manifest, worker="\n".join(changed))
        reject_before_dry_run(stage, monkeypatch, "unexpected or missing worker setup commands", optimized=True)


@pytest.mark.parametrize("change,error", [
    ("mislabel", "P0 moe --profile_method differs from manifest method"),
    ("duplicate", "unexpected P0 producer sequence"),
])
def test_p0_rejects_consistently_resealed_but_wrong_producers(tmp_path, monkeypatch, change, error):
    stage, manifest = stage_review_probe(tmp_path, "PREFILL")
    commands, worker = manifest["producer_commands"], manifest["worker_command"]
    if change == "mislabel":
        moe = next(c for c in commands if (c["family"], c["method"]) == ("moe", "record_function"))
        args = moe["arguments"]
        old = shlex.join(args)
        assert worker.count(old) == 1
        args[args.index("--profile_method") + 1] = "cuda_event"
        worker = worker.replace(old, shlex.join(args))
    else:
        linear = next(c for c in commands if c["family"] == "linear")
        line, = (line for line in worker.splitlines() if shlex.join(linear["arguments"]) in line)
        commands.append(linear)
        worker += "\n" + line
    reseal_submission(stage, manifest, worker=worker)
    reject_before_dry_run(stage, monkeypatch, error, optimized=True)


@pytest.mark.parametrize("module,label", [("linear_op", "linear"), ("moe", "MoE")])
def test_p0_dry_run_must_report_requested_profile_method(tmp_path, monkeypatch, module, label):
    import verify_fixed_probe

    stage, _ = stage_review_probe(tmp_path, "PREFILL")
    real_dry_run = verify_fixed_probe.dry_run

    def wrong_method(command, **kwargs):
        result, logs = real_dry_run(command, **kwargs)
        if f"frontier.profiling.{module}.main" in command and result["profile_method"] == "record_function":
            result["profile_method"] = "cuda_event"
        return result, logs

    monkeypatch.setattr(verify_fixed_probe, "dry_run", wrong_method)
    with pytest.raises(ValueError, match=f"{label} dry run profile_method differs from expected method"):
        verify_fixed_probe.verify(stage)


def test_sealed_launcher_rejects_unquoted_newline(tmp_path, monkeypatch):
    stage, manifest = stage_review_probe(tmp_path)
    submission = manifest["submission_command"]
    manifest["submission_command"] = submission.replace(" --gpus", "\n--gpus", 1)
    assert submission != manifest["submission_command"]
    assert shlex.split(submission) == shlex.split(manifest["submission_command"])
    reseal_submission(stage, manifest)
    reject_before_dry_run(stage, monkeypatch, "submission_command differs from canonical", optimized=True)


@pytest.mark.parametrize("name", ["submit.sh", "submit_with_env.sh"])
def test_fixed_probe_rejects_resealed_crlf(tmp_path, monkeypatch, name):
    stage, manifest = stage_review_probe(tmp_path)
    reseal_script(stage, manifest, name, (stage / name).read_bytes().replace(b"\n", b"\r\n"))
    reject_before_dry_run(stage, monkeypatch, f"{name} differs from manifest", optimized=True)


def test_wrapper_retains_literal_carriage_return_in_credential_path(tmp_path, monkeypatch):
    from source_package import render_submit_with_env_script
    from verify_fixed_probe import verify

    credentials = tmp_path / "cred\r"
    monkeypatch.setattr(job, "STEPMIND_ENV", credentials)
    stage, manifest = stage_review_probe(tmp_path)
    assert manifest["credential_env"] == str(credentials)
    wrapper = (stage / "submit_with_env.sh").read_bytes()
    assert b"cred\r'" in wrapper
    assert wrapper == render_submit_with_env_script(stage, credentials).encode("utf-8")
    assert verify(stage)["status"] == "PASS"


def test_launcher_materializes_h200_resources_without_platform_imports(tmp_path, monkeypatch, preemptible=False):
    path = job.REPO_ROOT / "tests/comparison/step5_profiling/submit_profiling_job.py"
    spec = importlib.util.spec_from_file_location("step5_submit_cpu_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = {}
    resources_module = ModuleType("steptron.exp.base_exp")
    resources_module.ResourceConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    stepmind_module = ModuleType("steptron.utils.stepmind")

    def spawn(resources, **kwargs):
        calls.update(resources=vars(resources), **kwargs)
        return SimpleNamespace(rjob=SimpleNamespace(meta=SimpleNamespace(name="CPU_FIXTURE_NOT_A_JOB")),
                               poll=lambda: "CPU_FIXTURE_ONLY")

    stepmind_module.spawn_tasks = spawn
    monkeypatch.setitem(sys.modules, resources_module.__name__, resources_module)
    monkeypatch.setitem(sys.modules, stepmind_module.__name__, stepmind_module)
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    monkeypatch.setenv("BRAINPP_ACCESS_KEY", "CPU_FIXTURE_NOT_A_CREDENTIAL")
    monkeypatch.setenv("BRAINPP_SECRET_KEY", "CPU_FIXTURE_NOT_A_CREDENTIAL")
    manifest = job.describe_probe(tmp_path / "stage", preemptible=preemptible)
    monkeypatch.chdir(tmp_path)
    argv = shlex.split(manifest["submission_command"])
    monkeypatch.setattr(sys, "argv", argv[3:])
    assert module.main() == 0
    assert calls["charged_group"] == "step_main"
    assert calls["resources"]["positive_tags"] == ["H200"]
    assert calls["resources"]["gpu"] == 1 and calls["resources"]["cpu"] == 8
    assert calls["resources"]["mem_gb"] == 32
    assert calls["resources"]["preemptible"] is manifest["preemptible"] is preemptible
    assert calls["resources"]["image"] == manifest["image"]


def test_preemptible_launcher_materializes_h200_resources_without_platform_imports(tmp_path, monkeypatch):
    test_launcher_materializes_h200_resources_without_platform_imports(tmp_path, monkeypatch, preemptible=True)


def test_dry_run_verifier_retains_normal_cli_log_prefix(monkeypatch):
    path = job.REPO_ROOT / "tests/comparison/step5_profiling/verify_fixed_probe.py"
    spec = importlib.util.spec_from_file_location("step5_verify_cpu_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    text = 'WARNING native runtime remains unqualified\n{\n  "rows": 18\n}\n'
    monkeypatch.setattr(module.subprocess, "check_output", lambda *args, **kwargs: text)
    result, logs = module.dry_run(["CPU_FIXTURE_NOT_A_COMMAND"], stage=job.REPO_ROOT, env={})
    assert result == {"rows": 18}
    assert logs == ["WARNING native runtime remains unqualified"]


@pytest.mark.parametrize("method", ["cuda_event", "record_function"])
def test_actual_fixed_probe_linear_cli_accepts_6144_prefill(method, tmp_path):
    from stage_linear_op_profile import profile_arguments

    tokens = tuple(sorted({cell.num_tokens for cell in probe_cells()}))
    args = profile_arguments(tmp_path, method, tokens=tokens, device="h200")
    result = subprocess.run(
        [sys.executable, "-B", "-m", "frontier.profiling.linear_op.main", *args, "--dry_run"],
        cwd=job.REPO_ROOT, env={**os.environ, "VLLM_TARGET_DEVICE": "cpu"},
        text=True, capture_output=True, check=True,
    )
    lines = result.stdout.splitlines()
    planned = json.loads("\n".join(lines[lines.index("{"):]))
    assert sorted(planned["num_tokens"]) == [1, 2, 16, 6144]
    plans = planned["models"]["stepfun-ai/Step-5-Preview"]["plans"]
    assert [item["padded_n_expanded_embd"] for item in plans] == [1536, 13824]


@pytest.fixture
def staged_vllm_package(tmp_path, monkeypatch):
    """Stage an importable CPU-only vLLM package tree for the native code paths."""
    for name in tuple(sys.modules):
        if name == "vllm" or name.startswith("vllm."):
            monkeypatch.delitem(sys.modules, name)
    root = tmp_path / "installed/vllm"
    names = ("vllm", "vllm.models.step5.nvidia.model", "vllm.forward_context",
              "vllm.model_executor.layers.fused_moe.router.router_factory",
              "vllm.model_executor.layers.fused_moe.router.routing_simulator_router",
              "vllm.model_executor.layers.fused_moe.router.gate_linear",
              "vllm.models.step5.nvidia.layernorm", "vllm.model_executor.layers.fused_moe.oracle.fp8",
              "vllm.model_executor.layers.fused_moe.oracle.unquantized")
    modules = {}
    for name in names:
        relative = Path(*name.split(".")[1:])
        path = root / ("__init__.py" if name == "vllm" else relative.with_suffix(".py"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("class GateLinear:\n    def forward(self, x):\n        return x\n"
                        "def make_step5_rms_norm(*args, **kwargs):\n    return GateLinear()\n"
                        + ('__version__ = "0.0.0-cpu-fixture"\n' if name == "vllm" else ""))
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        monkeypatch.setitem(sys.modules, name, module)
        modules[name] = module
    monkeypatch.setenv("VLLM_MOE_ROUTING_SIMULATION_STRATEGY", "position_cyclic")
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    return root, modules


def test_step_measurement_columns_declare_the_installed_runtime_stack(monkeypatch):
    from frontier.profiling.common.runtime_identity import step5_measurement_columns
    fake_torch = ModuleType("torch")
    fake_torch.__version__, fake_torch.version = "cpu_torch", SimpleNamespace(cuda="cpu_cuda")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr("importlib.metadata.version", lambda name: f"{name}_cpu")
    assert step5_measurement_columns() == {"evidence_kind": "native_measurement",
        "runtime_stack_signature": ("vllm=vllm_cpu;torch=cpu_torch;cuda=cpu_cuda;"
                                    "triton=triton_cpu;flashinfer=flashinfer-python_cpu")}


def test_source_job_seals_file_artifacts_and_propagates_actual_image(tmp_path):
    from source_package import describe_job, stage_package
    repo, dependency = tmp_path / "repo", tmp_path / "dependencies"
    for name in ("frontier", "data/config", "tests/comparison/step5_profiling"):
        (repo / name).mkdir(parents=True)
    dependency.mkdir()
    for name in ("submit_profiling_job.py", "run_on_worker.sh"):
        (repo / "tests/comparison/step5_profiling" / name).write_text("# source fixture\n")
    artifact = tmp_path / "full_receipt.json"
    artifact.write_text('{"schema_version":"native_installed_sources.v1"}')
    stage = tmp_path / "stage"
    image = "explicit-cpu-test@sha256:" + "d" * 64
    manifest = describe_job(stage, "source-fixture", worker_command="true", image=image)
    args = shlex.split(manifest["submission_command"])
    assert args[args.index("--image") + 1] == manifest["image"] == image
    result = stage_package(stage, manifest, repo_root=repo, dependency_site=dependency,
                           additional_files=((artifact, "profile_artifacts/full_receipt.json"),))
    assert result["sha256"]["profile_artifacts/full_receipt.json"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert "--image " + image in (stage / "submit.sh").read_text()


def test_missing_native_adapter_cannot_describe_a_new_generation(tmp_path):
    plan = json.loads((job.REPO_ROOT / "tests/comparison/step5_profiling/p0_profile_plan.json").read_text())
    plan.update(generation="new-source", vllm_version="missing-derived-adapter", native_reference={})
    path = tmp_path / "profile_plan.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="Unsupported|Unknown|adapter|version"):
        job.describe_p0_profiles(tmp_path / "stage", "new-source", role="PREFILL", profile_plan=path)
    assert not (tmp_path / "stage").exists()
