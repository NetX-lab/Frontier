"""Freeze the single-shape queue diagnostic using existing Step worker mechanics."""
from pathlib import Path
import hashlib
import importlib.util
import json
import shlex
import sys

repo = Path(sys.argv[1]).resolve()
stage = repo / 'task_memory/step5_comm/d31_item5_queue01'
sys.path.insert(0, str(repo))

def load(name):
    path = repo / f'tests/integration/step5_comm/{name}.py'
    spec = importlib.util.spec_from_file_location(f'queue_stage_{name}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

source = repo / 'task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_item5_collective_recovery04/stage'
original = json.loads((source / 'before5/job.json').read_text())
benchmark = json.loads((source / 'before5/benchmark.json').read_text())
definition = {key: benchmark[key] for key in ('engine', 'gpus_per_node', 'warmup_calls', 'repeats', 'passes', 'shuffle_seed')}
definition.update(description='D31 b16 BF16 dispatch queue-matched diagnostic; no price admission',
    image=original['image'], resources={**original['resources'], 'timeout_seconds':900},
    rendezvous=original['rendezvous'], calls_per_repeat=5,
    grid={'scenarios':[dict(name='graph_decode_b16', tokens_per_dp_rank=[16]*4,
        logit_rows_per_dp_rank=[16]*4, cuda_graph=True)],
        'native_call_names':['moe_dispatch_all_gatherv_bf16']},
    native_probe=dict(layers=[3,88], tokens_per_dp_rank=[16]*4),
    expected_wall_minutes=15, expected_gpu_hours=8,
    credential_environment='/data/ycfeng/tmp/step5_native_pd_r1/stepmind_env.sh')
stage.mkdir(parents=True, exist_ok=False)
job = load('prepare').prepare(definition, stage/'diagnostic',
    'd31_h200_dp4_queue_b16_20261029a', repository=repo)
config_path = Path(job['benchmark'])
config = json.loads(config_path.read_text())
config.update(diagnostic_repeats=3, phases=[
    dict(name='before5', calls_per_repeat=5), dict(name='single1', calls_per_repeat=1),
    dict(name='after5', calls_per_repeat=5)])
config_path.write_text(json.dumps(config, indent=2)+'\n')
job['benchmark_sha256'] = hashlib.sha256(config_path.read_bytes()).hexdigest()
job['expected'].update(measurements=9, kernel_rows=0, diagnostic_rows=9,
    per_rank_diagnostic_samples=27)
(stage/'diagnostic/job.json').write_text(json.dumps(job, indent=2)+'\n')
for name in ['run_collective_on_worker.sh','inspect_image.py','expected_image_sources.json']:
    (stage/name).write_bytes((source/name).read_bytes())
worker = (source/'collective_worker.py').read_text()
old = '''    worker.run_phase(job, node, output, coordination, COLLECTIVE_PHASE,
                     worker.collective_command(job, node), deadline)'''
new = '''    command = worker.collective_command(job, node)
    module_index = command.index("frontier.profiling.collectives.vllm_collective_benchmark")
    command[module_index - 1:module_index + 1] = [
        str(REPO_ROOT / "tests/integration/step5_comm/queued_replay_diagnostic.py")]
    worker.run_phase(job, node, output, coordination, COLLECTIVE_PHASE, command, deadline)'''
if worker.count(old) != 1:
    raise ValueError('Expected one collective command in the verified stage04 worker')
(stage/'collective_worker.py').write_text(worker.replace(old,new))
(stage/'run_sequence.sh').write_text('\n'.join([
    '#!/usr/bin/env bash','set -euo pipefail','set +x',
    'export VLLM_MOE_ROUTING_SIMULATION_STRATEGY=position_cyclic',
    f'python3 {shlex.quote(str(stage/"inspect_image.py"))}',
    shlex.join(['bash', str(stage/'run_collective_on_worker.sh'),str(stage/'diagnostic/job.json')]),'']))
resources = load('submit').resource_arguments(job)
sequence = dict(repository=str(repo),sequence=str(stage),jobs=[str(stage/'diagnostic/job.json')],
    image=job['image'],resources=resources,
    command=shlex.join(['timeout','900','bash',str(stage/'run_sequence.sh')]),
    charged_group='step_main',expected_wall_minutes=15,expected_gpu_hours=8,
    expected_measurements=[9],expected_diagnostic_rows=[9],expected_node_exits=4,
    launch_scope='single_b16_bf16_dispatch_queue_diagnostic',native_probe_execution='not_run')
(stage/'sequence.json').write_text(json.dumps(sequence,indent=2)+'\n')
submit=(source/'submit_sequence.py').read_text().replace(
    'd31-h200-dp4-burst-1029d','d31-h200-dp4-queue-1029a').replace(
    'Submit the frozen four-invocation D31 recovery once; no schema extension.',
    'Submit the frozen D31 single-shape queue diagnostic once.')
(stage/'submit_sequence.py').write_text(submit)
(stage/'submit_with_env.sh').write_text('\n'.join([
    '#!/usr/bin/env bash','set -euo pipefail','set +x',
    'source /data/ycfeng/tmp/step5_native_pd_r1/stepmind_env.sh',
    f'exec "$STEPMIND_PYTHON" -u {shlex.quote(str(stage/"submit_sequence.py"))}','']))
(stage/'sequence_sha256.json').write_text(json.dumps({
    str(path.relative_to(stage)):hashlib.sha256(path.read_bytes()).hexdigest()
    for path in stage.rglob('*') if path.is_file()},indent=2)+'\n')
load('worker').verify_sources(job)
print(json.dumps(sequence,indent=2))
