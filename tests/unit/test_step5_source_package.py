"""Import-time path configuration for the Step profiling packages (no submission)."""

import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "comparison/step5_profiling"


def fresh_module(name, monkeypatch):
    # The stagers use bare sibling imports. Don't reload modules held by other tests.
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("value", [None, "", " \t "], ids=["unset", "empty", "whitespace"])
def test_default_package_paths(monkeypatch, value):
    for key in ("CLOUD_ROOT", "STEPMIND_ENV"):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    package = fresh_module("source_package", monkeypatch)
    assert isinstance(package.CLOUD_ROOT, Path) and isinstance(package.STEPMIND_ENV, Path)
    assert package.CLOUD_ROOT == Path("/mnt/codesign-exp/ycfeng/frontier/step5_profiling")
    assert package.STEPMIND_ENV == Path("/data/ycfeng/tmp/step5_native_pd_r1/stepmind_env.sh")


@pytest.fixture
def configured_package(monkeypatch):
    cloud, credentials = Path("/mnt/codesign-exp/out "), Path("/tmp/cred env.sh ")
    monkeypatch.setenv("CLOUD_ROOT", str(cloud))
    monkeypatch.setenv("STEPMIND_ENV", str(credentials))
    package = fresh_module("source_package", monkeypatch)
    assert isinstance(package.CLOUD_ROOT, Path) and isinstance(package.STEPMIND_ENV, Path)
    assert (package.CLOUD_ROOT, package.STEPMIND_ENV) == (cloud, credentials)
    return package


@pytest.fixture
def package_inputs(tmp_path):
    repo = tmp_path / "repo"
    for folder in ("frontier", "data/config", "tests/comparison/step5_profiling"):
        (repo / folder).mkdir(parents=True)
    for script in ("submit_profiling_job.py", "run_on_worker.sh"):
        (repo / "tests/comparison/step5_profiling" / script).touch()
    site = tmp_path / "site"
    site.mkdir()
    return {"repo_root": repo, "dependency_site": site}


def test_stage_uses_configured_job_defaults(configured_package, tmp_path, package_inputs):
    package = configured_package
    stage = tmp_path / "stage"
    manifest = package.describe_job(stage, "smoke", worker_command="true")
    package.stage_package(stage, manifest, **package_inputs)
    for record in (manifest, json.loads((stage / "manifest.json").read_text())):
        assert record["cloud_output"] == str(package.CLOUD_ROOT / "smoke")
        assert record["credential_env"] == str(package.STEPMIND_ENV)
    wrapper = (stage / "submit_with_env.sh").read_text().splitlines()
    assert f"source {shlex.quote(str(package.STEPMIND_ENV))}" in wrapper


@pytest.mark.parametrize("name", ["stage_profile_package", "stage_linear_op_profile", "stage_moe_profile"])
def test_stagers_import_configured_paths(name, configured_package, tmp_path, monkeypatch):
    job = fresh_module(name, monkeypatch)
    stage = tmp_path / "stage"
    assert (job.CLOUD_ROOT, job.STEPMIND_ENV) == (configured_package.CLOUD_ROOT, configured_package.STEPMIND_ENV)
    credentials = tmp_path / "local.sh"
    monkeypatch.setattr(job, "STEPMIND_ENV", credentials)
    monkeypatch.setattr(job, "CLOUD_ROOT", tmp_path / "local cloud")
    if name == "stage_moe_profile":
        manifest = job.describe(stage, "smoke", expert_parallel_sizes=[16], num_tokens=[2],
                                profiled_ep_rank="last_routed")
    else:
        manifest = job.describe_smoke(stage, "smoke")
    assert manifest["credential_env"] == str(credentials)
    assert manifest["cloud_output"] == str(job.CLOUD_ROOT / "smoke")
    assert f"test ! -e {shlex.quote(manifest['cloud_output'])}" in manifest["worker_command"].splitlines()


def check_staged_job(stage, output, credentials):
    manifest = json.loads((stage / "manifest.json").read_text())
    assert manifest["cloud_output"] == str(output)
    assert manifest["credential_env"] == str(credentials)
    assert f"source {shlex.quote(str(credentials))}" in (stage / "submit_with_env.sh").read_text().splitlines()
    assert (stage / "submit.sh").read_text().endswith(manifest["submission_command"] + "\n")
    worker = shlex.split(manifest["submission_command"])[-1]
    assert worker == manifest["worker_command"]
    return manifest, [shlex.split(line) for line in worker.splitlines() if "run_on_worker.sh -m " in line]


@pytest.mark.parametrize("name", ["stage_profile_package", "stage_linear_op_profile", "stage_moe_profile"])
@pytest.mark.parametrize("root,valid", [("/tmp/reviewer-profiles", False), ("/mnt/codesign-exp/../out", False),
                                       ("/mnt/codesign-exp/reviewer/selected at staging", True)])
def test_ordinary_stage_requires_mounted_worker_output(name, root, valid, configured_package, tmp_path, monkeypatch):
    job = fresh_module(name, monkeypatch)
    stage, site, credentials = tmp_path / "stage", tmp_path / "site", tmp_path / "local env.sh "
    site.mkdir()
    monkeypatch.setattr(job, "CLOUD_ROOT", Path(root))
    monkeypatch.setattr(job, "STEPMIND_ENV", credentials)
    run_id = "review check"
    if name == "stage_moe_profile":
        monkeypatch.setattr(sys, "argv", [name, "--stage", str(stage), "--run-id", run_id, "--dependency-site",
                                          str(site), "--expert-parallel-sizes", "16", "--num-tokens", "2"])
        stage_job = job.main
    else:
        def stage_job():
            job.stage_smoke(stage, run_id, dependency_site=site)

    if not valid:
        with pytest.raises(ValueError, match="cloud_output must be under"):
            stage_job()
        assert not stage.exists()
        return
    stage_job()
    output = Path(root) / run_id
    _, commands = check_staged_job(stage, output, credentials)
    attention = name == "stage_profile_package"
    option = "--output-dir" if attention else "--output_dir"
    dest = output / "moe" if name == "stage_moe_profile" else output
    assert [cmd[cmd.index(option) + 1] for cmd in commands] == [str(dest)] * (1 if attention else 2)


@pytest.mark.parametrize("kind", ["fixed", "PREFILL"])
def test_probe_stage_uses_caller_local_paths(kind, configured_package, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    job = fresh_module("stage_profile_package", monkeypatch)
    root = Path("/mnt/codesign-exp/reviewer/selected at staging")
    credentials = tmp_path / "selected credentials.sh "
    assert configured_package.CLOUD_ROOT != root
    monkeypatch.setattr(job, "CLOUD_ROOT", root)
    monkeypatch.setattr(job, "STEPMIND_ENV", credentials)
    stage, site, run_id = tmp_path / "stage", tmp_path / "site", "review check"
    site.mkdir()
    if kind == "fixed":
        job.stage_probe(stage, run_id, dependency_site=site)
    else:
        job.stage_p0_profiles(stage, run_id, role=kind, dependency_site=site)
    output = root / run_id
    manifest, commands = check_staged_job(stage, output, credentials)
    attention = manifest["attention_arguments"]
    assert attention[attention.index("--output-dir") + 1] == str(output / "attention")
    for path in manifest["linear_plan"]["csv_paths"].values():
        assert output / "linear" in Path(path).parents
    destinations = [args[args.index("--output-dir" if "--output-dir" in args else "--output_dir") + 1]
                    for args in commands]
    families = ["attention", "linear", "linear"] + (["moe", "moe"] if kind == "PREFILL" else [])
    assert sorted(destinations) == sorted(str(output / family) for family in families)
    env = {**os.environ, "CLOUD_ROOT": str(root)}
    env.pop("PYTHONPATH", None)
    verifier = stage / "tests/comparison/step5_profiling/verify_fixed_probe.py"
    receipt = subprocess.check_output([sys.executable, "-B", str(verifier), "--stage", str(stage)],
                                      env=env, cwd=tmp_path, text=True)
    assert json.loads(receipt)["status"] == "PASS"


@pytest.mark.parametrize("via_env", [True, False], ids=["env", "argument"])
def test_relative_cloud_root_rejected_before_staging(tmp_path, monkeypatch, via_env):
    relative = "relative output"
    monkeypatch.setenv("CLOUD_ROOT", relative if via_env else "/mnt/codesign-exp/fixture")
    package = fresh_module("source_package", monkeypatch)
    stage = tmp_path / "stage"
    kwargs = {} if via_env else {"cloud_root": relative}
    with pytest.raises(ValueError, match="cloud_root must be an absolute path"):
        package.describe_job(stage, "smoke", worker_command="true", **kwargs)
    assert not stage.exists()


def test_describe_job_defaults_follow_current_package_bindings(configured_package, monkeypatch, tmp_path):
    package = configured_package
    root, credentials = Path("/mnt/codesign-exp/new default"), tmp_path / "new default env.sh "
    monkeypatch.setattr(package, "CLOUD_ROOT", root)
    monkeypatch.setattr(package, "STEPMIND_ENV", credentials)
    manifest = package.describe_job(tmp_path / "stage", "check", worker_command="true")
    assert manifest["cloud_output"] == str(root / "check")
    assert manifest["credential_env"] == str(credentials)


def test_run_id_cannot_be_a_launcher_option(configured_package):
    with pytest.raises(ValueError, match="run_id must be a single nonempty path component"):
        configured_package.validate_run_id("-trial")


@pytest.mark.parametrize("name,options", [
    ("stage_profile_package", ["--fixed-workload-probe"]), ("stage_linear_op_profile", []),
    ("stage_moe_profile", ["--expert-parallel-sizes", "16", "--num-tokens", "2"]),
])
def test_staging_clis_reject_dash_prefixed_tag(name, options, configured_package, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    job = fresh_module(name, monkeypatch)
    stage, site = tmp_path / "stage", tmp_path / "site"
    site.mkdir()
    monkeypatch.setattr(sys, "argv", [name, *options, "--stage", str(stage), "--dependency-site", str(site),
                                      "--run-id=-trial"])
    with pytest.raises(ValueError, match="run_id must be a single nonempty path component"):
        job.main()
    assert not stage.exists()


def test_relative_credentials_are_bound_to_staging_cwd(tmp_path, monkeypatch, package_inputs):
    relative = Path("settings/credential env.sh ")
    credentials = tmp_path / relative
    credentials.parent.mkdir()
    credentials.write_text("STAGING_FIXTURE=ok\n")
    monkeypatch.setenv("CLOUD_ROOT", "/mnt/codesign-exp/fixture")
    monkeypatch.setenv("STEPMIND_ENV", str(relative))
    package = fresh_module("source_package", monkeypatch)
    monkeypatch.chdir(tmp_path)
    stage = tmp_path / "stage"
    manifest = package.describe_job(stage, "smoke", worker_command="true")
    package.stage_package(stage, manifest, **package_inputs)
    assert json.loads((stage / "manifest.json").read_text())["credential_env"] == str(credentials)
    source_line, = (line for line in (stage / "submit_with_env.sh").read_text().splitlines()
                    if line.startswith("source "))
    assert source_line == f"source {shlex.quote(str(credentials))}"
    subprocess.run(["bash", "-ec", source_line + '\n[[ $STAGING_FIXTURE == ok ]]'], cwd=stage, env={}, check=True)
