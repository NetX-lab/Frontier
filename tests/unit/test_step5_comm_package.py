"""Offline S0 job, row-count and platform-resource contract checks."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT_ROOT = Path(__file__).resolve().parents[1] / "integration/step5_pd"
FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "fixtures/vllm_versions/step-5-preview/decode_sequence"

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "tests/integration/step5_comm"


def load(name):
    spec = importlib.util.spec_from_file_location(name, PACKAGE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_s0_preparation_and_submission_dry_run(tmp_path, monkeypatch):
    definition = json.loads((PACKAGE / "s0_run.json").read_text())
    prepare = load("prepare")
    model = tmp_path / prepare.MODEL_CONFIG
    model.parent.mkdir(parents=True)
    model.write_bytes((ROOT / prepare.MODEL_CONFIG).read_bytes())
    def git_output(command, **kwargs):
        return {"ls-files": prepare.MODEL_CONFIG + "\n", "status": "",
                "rev-parse": "test_commit\n"}[command[1]]
    monkeypatch.setattr(prepare.subprocess, "check_output", git_output)
    job = prepare.prepare(definition, tmp_path / "stage", "s0_test", repository=tmp_path)
    assert job["expected"] == {"scenarios": 10, "cases": 100, "measurements": 100,
                               "kernel_rows": 100, "wall_minutes": 20,
                               "gpu_hours": 8 / 3}
    submit = load("submit")
    resources = submit.resource_arguments(job)
    assert resources["gpu"] == 8 and resources["replica"] == 1
    assert resources["positive_tags"] == ["H800"]
    assert resources["preemptible"] is False
    assert resources["extra_requirements"] == []
    assert "custom_resources" not in resources  # Preserve the SDK's RDMA defaults.
    assert resources["task_anti_affinities"] == ["hard/default"]
    assert resources["envs"]["NCCL_DEBUG_SUBSYS"] == "INIT,NET,GRAPH"
    assert job["image"].endswith("69308454cff61240995e0a17b7baf62b84d1e5ac49afd224e718715adb6a7f20")
    assert job["output_dir"] == "/mnt/codesign-exp/ycfeng/frontier/step5_comm/s0_test"
    config = tmp_path / "stage/job.json"
    command = submit.job_command(job, config)
    assert "timeout 1800 bash" in command
    assert load("worker").collective_command(job)[-2:] == ["--config", job["benchmark"]]
    native = load("worker").probe_command(job)
    assert "frontier.profiling.collectives.step5_dispatch_probe" in native
    assert native[-3:] == ["--tokens-per-dp-rank", "8", "1"]
    assert (Path(job["native_probe"]["model_path"]) / "config.json").read_bytes() == model.read_bytes()
    result = subprocess.run([sys.executable, str(PACKAGE / "submit.py"),
                             "--config", str(config), "--dry-run"],
                            check=True, capture_output=True, text=True)
    assert json.loads(result.stdout)["expected"]["measurements"] == 100
    assert not config.with_name("submission_attempt.json").exists()


@pytest.mark.parametrize("adapter,label", [
    (None, "step-5-preview"),
    ("0.28.0", "v0.28.0"),
    ("step5_position_cyclic", "step-5-preview"),
])
def test_worker_commands_use_bound_adapter_or_shared_image_version(adapter, label):
    from frontier.profiling.common import step5_job
    worker = load("worker")
    job = json.loads((PACKAGE / "s0_run.json").read_text())
    job.update(benchmark="benchmark.json", output_dir="output")
    job["native_probe"]["model_path"] = "model"
    if adapter is None:
        assert worker.version_label({}) == step5_job.VLLM_VERSION
    else:
        job["native_binding"] = {"native_runtime_adapter": adapter}
    assert worker.version_label(job) == label
    for command in (worker.collective_command(job), worker.probe_command(job)):
        assert command[command.index("--vllm_version") + 1] == label


@pytest.mark.parametrize("run_id", ["", ".", "..", "../escape", "/absolute"])
def test_run_id_stays_inside_cloud_root(tmp_path, run_id):
    with pytest.raises(ValueError, match="run_id"):
        load("prepare").prepare(json.loads((PACKAGE / "s0_run.json").read_text()),
                                tmp_path, run_id)


def test_worker_does_not_install_or_replace_native_dependencies():
    text = (PACKAGE / "run_on_worker.sh").read_text()
    assert "pip install" not in text
    assert "python3 tests/integration/step5_comm/worker.py" in text
    assert "VLLM_ENABLE_CUDA_COMPATIBILITY=1" in text
    assert "NCCL_IB_HCA=" not in text
    worker = (PACKAGE / "worker.py").read_text()
    assert worker.index("STEP5_COMM_WORKER_LOG") < worker.index("os.dup2")
    assert '"torch_nccl_version": torch.cuda.nccl.version()' in worker
    subprocess.run(["bash", "-n", str(PACKAGE / "run_on_worker.sh")], check=True)


def test_preparation_rejects_uncommitted_source(tmp_path, monkeypatch):
    prepare = load("prepare")
    monkeypatch.setattr(prepare.subprocess, "check_output", lambda *args, **kwargs: " M worker.py\n")
    with pytest.raises(ValueError, match="Commit the source"):
        prepare.prepare(json.loads((PACKAGE / "s0_run.json").read_text()),
                        tmp_path / "stage", "s0_test", repository=tmp_path)
    assert not (tmp_path / "stage").exists()


def test_selected_prepare_propagates_frozen_config_and_separate_local_counts(tmp_path,monkeypatch):
    prepare=load("prepare")
    definition=json.loads((PACKAGE/"s2_run.json").read_text())
    model=tmp_path/prepare.MODEL_CONFIG;model.parent.mkdir(parents=True)
    model.write_bytes((ROOT/prepare.MODEL_CONFIG).read_bytes())
    frozen=tmp_path/"network.json";frozen.write_text('{"evidence_kind":"cpu_fixture"}')
    definition["frozen_model_config"]="network.json"
    names=["moe_dispatch_all_gatherv_fp8","moe_combine_reduce_scatterv"]
    definition["grid"]["native_call_names"]=names
    definition["grid"]["local_work"]=[{"evidence_kind":"cpu_fixture"}]
    monkeypatch.setattr(prepare.subprocess,"check_output",lambda command,**kwargs:
        {"ls-files":prepare.MODEL_CONFIG+"\n","status":"","rev-parse":"cpu_fixture\n"}[command[1]])
    job=prepare.prepare(definition,tmp_path/"stage","selected",repository=tmp_path)
    benchmark=json.loads(Path(job["benchmark"]).read_text())
    assert job["expected"]["cases"] == 2*job["expected"]["scenarios"]
    assert job["expected"]["local_work_rows"] == definition["passes"]
    assert benchmark["grid"]["native_call_names"] == names
    assert benchmark["frozen_model_config_sha256"] == prepare.sha256(frozen)


@pytest.mark.parametrize("stage,scenarios,cases,nodes,dp,minutes", [
    ("s1", 50, 500, 4, 4, 25), ("s2", 46, 460, 2, 2, 12)])
def test_multinode_preparation_freezes_exact_rows_and_launchers(tmp_path, monkeypatch, stage, scenarios, cases, nodes, dp, minutes):
    prepare = load("prepare")
    definition = json.loads((PACKAGE / f"{stage}_run.json").read_text())
    model = tmp_path / prepare.MODEL_CONFIG
    model.parent.mkdir(parents=True)
    model.write_bytes((ROOT / prepare.MODEL_CONFIG).read_bytes())
    monkeypatch.setattr(prepare.subprocess, "check_output", lambda command, **kwargs:
                        {"ls-files": prepare.MODEL_CONFIG + "\n", "status": "",
                         "rev-parse": "frozen\n"}[command[1]])
    job = prepare.prepare(definition, tmp_path / "stage", stage + "_offline", repository=tmp_path)
    assert job["expected"]["scenarios"] == scenarios
    assert job["expected"]["measurements"] == cases * 3
    assert job["expected"]["kernel_rows"] == cases  # Profile each callsite once, not each pass.
    assert job["expected"]["gpu_hours"] == pytest.approx(8 * nodes * minutes / 60)
    assert job["resources"]["gpu"] == job["gpus_per_node"] == 8
    assert job["resources"]["replica"] == nodes
    assert job["engine"]["tensor_parallel_size"] == 8
    assert job["engine"]["data_parallel_size"] == dp
    assert len(job["native_probe"]["tokens_per_dp_rank"]) == dp
    assert job["rendezvous"]["master_port"] != job["rendezvous"]["probe_port"]
    script = Path(job["submission_script"])
    assert prepare.sha256(script) == job["submission_script_sha256"]
    text = script.read_text()
    assert text.index("source ") < text.index("cd ") < text.index('exec "$STEPMIND_PYTHON"')
    subprocess.run(["bash", "-n", str(script)], check=True)
    assert not script.with_name("submission_attempt.json").exists()


@pytest.mark.parametrize("dp,cases", [(4, 11), (2, 11)])
def test_decode_sequence_stages_template_beside_benchmark_and_counts_rows(tmp_path, monkeypatch, dp, cases):
    from frontier.profiling.collectives import decode_sequence as sequence
    prepare = load("prepare")
    template = str((FIXTURE_ROOT / "decode_sequence_template_dp4_b16.json").relative_to(ROOT))
    for relative in (prepare.MODEL_CONFIG, template):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_bytes((ROOT / relative).read_bytes())
    monkeypatch.setattr(prepare.subprocess, "check_output", lambda command, **kwargs:
                        {"ls-files": prepare.MODEL_CONFIG + "\n", "status": "",
                         "rev-parse": "frozen\n"}[command[1]])
    definition = json.loads((PACKAGE / "s1_run.json").read_text())
    definition["engine"]["data_parallel_size"] = dp
    definition["resources"]["replica"] = dp
    definition["native_probe"]["tokens_per_dp_rank"] = [16] * dp
    definition["grid"] = dict(cuda_graph_batch_sizes=list(sequence.WIDTHS),
                              native_call_names=list(sequence.NATIVE_CALL_NAMES))
    dominant = 16 if dp == 4 else 32
    definition["decode_sequence"] = dict(template=template, cases=[
        dict(scenario=f"graph_decode_b{width}", spin_scale=spin, expert_gap_scale=expert)
        for width, spin, expert in [(w, 1., 1.) for w in sequence.WIDTHS] +
                                   [(dominant, s, e) for s, e in sequence.SENSITIVITY_SCALES]])
    job = prepare.prepare(definition, tmp_path / "stage", f"p1_dp{dp}", repository=tmp_path)
    benchmark = json.loads(Path(job["benchmark"]).read_text())
    staged = tmp_path / "stage" / Path(template).name
    assert benchmark["decode_sequence"]["template"] == staged.name
    assert staged.read_bytes() == (ROOT / template).read_bytes()
    assert job["source_hashes"]["stage/" + staged.name] == prepare.sha256(staged)
    assert job["expected"]["sequence_cases"] == cases
    assert job["expected"]["sequence_replays"] == cases * 3 * 3 * 30
    assert job["expected"]["sequence_summary_rows"] == cases * 3 * 3
    assert job["expected"]["sequence_profiled_replays"] == len(sequence.WIDTHS) * 5
    definition["grid"]["native_call_names"] = list(sequence.NATIVE_CALL_NAMES[4:8])
    with pytest.raises(ValueError, match="all ten native_call_names"):
        prepare.prepare(definition, tmp_path / "four_calls", "four_calls", repository=tmp_path)


def test_generated_launcher_loads_credentials_before_the_blocking_submitter(tmp_path, monkeypatch):
    prepare = load("prepare")
    definition = json.loads((PACKAGE / "s0_run.json").read_text())
    auth = tmp_path / "auth environment.sh"
    auth.write_text(f'export STEPMIND_PYTHON="{sys.executable}"\nexport AUTH_LOADED_FIRST=yes\ncd /\n')
    definition["credential_environment"] = str(auth)
    model = tmp_path / prepare.MODEL_CONFIG
    model.parent.mkdir(parents=True)
    model.write_bytes((ROOT / prepare.MODEL_CONFIG).read_bytes())
    fake_submit = tmp_path / "tests/integration/step5_comm/submit.py"
    fake_submit.parent.mkdir(parents=True)
    fake_submit.write_text('import os,sys\nassert os.environ["AUTH_LOADED_FIRST"] == "yes"\n'
                           f'assert os.getcwd() == {str(tmp_path)!r}\n'
                           'assert sys.argv[1] == "--config"\nprint("CREDENTIALS_FIRST_PASS")\n')
    monkeypatch.setattr(prepare.subprocess, "check_output", lambda command, **kwargs:
                        {"ls-files": prepare.MODEL_CONFIG + "\n", "status": "",
                         "rev-parse": "frozen\n"}[command[1]])
    job = prepare.prepare(definition, tmp_path / "stage", "offline", repository=tmp_path)
    result = subprocess.run(["bash", job["submission_script"]], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "CREDENTIALS_FIRST_PASS"


def test_finite_definition_is_selected_and_rejects_missing_authentic_inputs(tmp_path):
    from frontier.profiling.collectives.vllm_forward_collectives import ModelShape,ServingParallelism,scenarios_from_grid,forward_collectives
    definition=json.loads((PACKAGE/"step5_position_model_run.json").read_text())
    parallel=ServingParallelism.from_engine(definition["engine"])
    model=ModelShape.from_hf_config(json.loads((ROOT/load("prepare").MODEL_CONFIG).read_text()))
    scenarios=scenarios_from_grid(parallel,definition["grid"])
    assert len(scenarios) == 12 and len(definition["grid"]["local_work"]) == 30
    assert sum(len(forward_collectives(model,parallel,s,native_call_names=definition["grid"]["native_call_names"])) for s in scenarios) == 60
    with pytest.raises(ValueError,match="authentic inputs"):
        load("prepare").prepare(definition,tmp_path/"stage","unprepared",repository=tmp_path)
    assert not (tmp_path/"stage").exists()


def test_bound_preparation_worker_and_probe_use_one_sealed_source(tmp_path,monkeypatch):
    from tests.unit.test_step5_fixed_probe import installed_profile_receipt
    from frontier.profiling.common.runtime_identity import file_sha256
    path,_,manifest=installed_profile_receipt.__wrapped__(tmp_path,monkeypatch)
    prepare=load("prepare");model=tmp_path/prepare.MODEL_CONFIG;model.parent.mkdir(parents=True)
    model.write_bytes((ROOT/prepare.MODEL_CONFIG).read_bytes())
    staged=path.parent/prepare.MODEL_CONFIG;staged.write_bytes(model.read_bytes())
    manifest["sha256"][prepare.MODEL_CONFIG]=file_sha256(staged)
    manifest["native_binding"]["model_config_sha256"]=file_sha256(model)
    path.write_text(json.dumps(manifest))
    inputs=tmp_path/"inputs.json"
    inputs.write_text(json.dumps(dict(schema_version="moe.position_cyclic.inputs.v1",routing_runtime_path="position_cyclic",
        inputs=[dict(moe_input_id="tail16",gathered_physical_rows=17,source_frames=[
            dict(source_lane_id=i,query_lens=q,context_lens=c,physical_rows=n,gating_runtime_context="standalone_legacy")
            for i,q,c,n in ((0,[16],[6128],16),(1,[],[],1))])])))
    frozen=tmp_path/"frozen.json";frozen.write_text('{"evidence_kind":"cpu_fixture"}')
    definition=json.loads((PACKAGE/"s2_run.json").read_text())
    definition.update(profile_manifest=str(path),image=manifest["image"],routing_input_file=str(inputs),
        frozen_model_config=str(frozen),native_environment={"VLLM_MOE_SKIP_PADDING":"1"})
    definition["grid"]["native_call_names"]=["moe_combine_reduce_scatterv"]
    definition["native_probe"].update(moe_input_ids=["tail16"])
    monkeypatch.setattr(prepare.subprocess,"check_output",lambda command,**kw:
        {"status":"","ls-files":prepare.MODEL_CONFIG+"\n","rev-parse":"cpu_fixture"}[command[1]])
    job=prepare.prepare(definition,tmp_path/"collection","bound",repository=tmp_path)
    worker=load("worker");benchmark=json.loads(Path(job["benchmark"]).read_text())
    worker.verify_sources(job)
    command=worker.probe_command(job,{"node_count":2,"node_rank":0,"master_addr":"192.0.2.1"})
    assert "--tokens-per-dp-rank" not in command
    assert command[command.index("--moe-input-ids")+1] == "tail16"
    assert benchmark["profile_manifest"] == job["profile_manifest"] == str(path)
    assert benchmark["input_vectors"] == job["native_probe"]["input_vectors"] == {"tail16":[16,1]}
    assert benchmark["grid"]["native_call_names"] == ["moe_combine_reduce_scatterv"]
    assert worker.verify_native_binding(job,path)["status"] == "PASS"
    from types import SimpleNamespace
    job["output_dir"]=str(tmp_path/"worker_output");output=Path(job["output_dir"]);output.mkdir()
    calls=[]
    monkeypatch.setattr(worker,"verify_native_binding",lambda *a:(_ for _ in ()).throw(ValueError("bad_binding")))
    monkeypatch.setattr(worker,"run_phase",lambda *a:calls.append(a[4]))
    monkeypatch.setattr(worker,"runtime_manifest",lambda *a:{"status":"PASS"})
    monkeypatch.setattr(worker,"local_module",lambda *a:SimpleNamespace(snapshot=lambda:{"status":"PASS"},
        check_logs=lambda *a:{"status":"UNVERIFIED"},validate=lambda *a:{"status":"UNVERIFIED"}))
    for name,value in job["native_environment"].items(): monkeypatch.setenv(name,value)
    monkeypatch.setenv("FRONTIER_STEP5_PROFILE_MANIFEST",job["profile_manifest"])
    worker.run_job(job,dict(node_rank=0,node_count=2,master_addr="192.0.2.1"),output,tmp_path/"coordination",1.)
    assert calls == ["collective","native_probe"]
    assert json.loads((output/"job.json").read_text()) == job
    assert json.loads((output/"native_binding.json").read_text())["status"] == "UNVERIFIED"
    Path(job["native_probe"]["routing_input_file"]).write_text("changed")
    with pytest.raises(ValueError,match="Source changed"): worker.verify_sources(job)
