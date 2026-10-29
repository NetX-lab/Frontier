"""Compose the decided finite DECODE curve measurement from existing stage owners."""
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import shlex
import subprocess

from frontier.profiling.moe.inputs import MoERoutingProfileInput, MoESourceFrame, SCHEMA_VERSION
from frontier.profiling.common.step5_job import stage_package, describe_job
from frontier.profiling.step5.job import describe_p0_profiles, WORKLOAD, REPO_ROOT

root = Path('/data/ycfeng/tmp/step5_item2b_curves_20261029_04')
stage = root / 'stage'
run_id = 'item2b_curves_decode_dp4_20261029_04'
publication = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-22_step5_position_routing/image_publication')
assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=REPO_ROOT).strip()
commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO_ROOT,text=True).strip()

def record(label, sources):
    frames = tuple(MoESourceFrame(lane, (1,)*len(values), tuple(values),16,'standalone_legacy')
                   for lane,values in enumerate(sources))
    return MoERoutingProfileInput('item2b_decode_dp4_'+label,frames,64,'operator_curves').to_json()

def contexts(live, a_counts):
    return [[6160]*a+[6161]*(n-a) for n,a in zip(live,a_counts)]

train=[record('vertex_a',contexts([16]*4,[16]*4)),record('vertex_b',contexts([16]*4,[0]*4))]
for n in range(8,16):
    train.append(record('pair_09_mixed' if n==9 else f'pair_{n:02d}',
                        contexts([n]*4,[5,4,5,4] if n==9 else [n]*4)))
train.extend([record('pair_01_empty_sources',[[6160],[],[],[]]),record('all_dummy',[[],[],[],[]])])
heldout=[]
for n,counts,permutation in ((9,[8,7,6,5],[2,3,0,1]),(16,[13,11,9,7],[3,0,1,2])):
    sources=contexts([n]*4,counts)
    for lane,values in enumerate(sources):
        random.Random(1000+10*n+lane).shuffle(values)
    heldout.extend([record(f'h{n:02d}_order',sources),
                    record(f'h{n:02d}_lane',[list(reversed(sources[i])) for i in permutation])])
assert len(train)==12 and len(heldout)==4
(root/'inputs').mkdir(exist_ok=False)
for split,items in (('train',train),('heldout',heldout)):
    with (root/'inputs'/f'decode_dp4_{split}.json').open('x') as f:
        json.dump({'schema_version':SCHEMA_VERSION,'routing_runtime_path':'position_cyclic','inputs':items},f,indent=2)
        f.write('\n')

plan=json.loads((REPO_ROOT/'frontier/profiling/step5/h200_profile_plan.json').read_text())
plan['serving_topologies_per_role']={'h200_64':plan['serving_topologies_per_role']['h200_64']}
plan['roles']={'DECODE':plan['roles']['DECODE']}
plan['roles']['DECODE'].update(linear_tokens=[16],moe_tokens=[64],moe_input_file=str(root/'inputs/decode_dp4_train.json'))
plan.update(generation=run_id,vllm_version='step5_position_cyclic',source={'repository':str(REPO_ROOT),'commit':commit},
            model_config_revision=commit,
            model_config_sha256=hashlib.sha256((REPO_ROOT/'data/config/models/stepfun-ai__Step-5-Preview.json').read_bytes()).hexdigest(),
            native_reference={'image':os.environ['STEP5_POSITION_CYCLIC_IMAGE'],
                              'base_image':'a.z01.normandyfunc.com/docker-public/vllm/vllm-openai@sha256:69308454cff61240995e0a17b7baf62b84d1e5ac49afd224e718715adb6a7f20',
                              'routing_strategy':'position_cyclic'},
            image_paths={'installed_package':'/usr/local/lib/python3.12/dist-packages/vllm'},
            image_source_hashes=str(publication/'installed_source_sha256.txt'),
            native_source_receipt=str(publication/'native_installed_sources.json'),
            native_derivation_manifest=str(publication/'derivation_manifest.json'),
            coverage_limits=[
                'Only DECODE TP8/DP4/EP32, source physical widths16 each, gathered64, residues6160/6161.',
                'Training source live counts0,1,8..16; four held-out inputs remain separate.',
                'No PREFILL, DP2, other widths/residues, interior padding holes or canonical coverage.',
                'No linear, attention, collective, host, serving or whole-step timing measurements.',
                'Native rows, CV, kernel counts, held-out latency and runtime coverage remain unverified.'])
plan_path=root/'profile_plan.json'
with plan_path.open('x') as f:
    json.dump(plan,f,indent=2);f.write('\n')
full=describe_p0_profiles(stage,run_id,role='DECODE',profile_plan=plan_path)
with (root/'descriptor.json').open('x') as f:
    json.dump(full,f,indent=2);f.write('\n')
commands=[]
for split in ('train','heldout'):
    for original in full['producer_commands']:
        if original['family']!='moe':
            continue
        command=copy.deepcopy(original)
        command['split']=split
        args=command['arguments']
        args[args.index('--routing_input_file')+1]='profile_artifacts/moe_inputs.json' if split=='train' else 'profile_artifacts/moe_inputs_heldout.json'
        args[args.index('--output_dir')+1]=str(Path(full['cloud_output'])/split/'moe')
        commands.append(command)
worker=[]
for line in full['worker_command'].splitlines():
    if line.startswith('bash tests/integration/step5_profiling/run_on_worker.sh '):
        break
    worker.append(line)
# Offline dependency imports must succeed before the unchanged wrapper's fallback.
worker.append("python3 -c 'import pandas, dateutil, pytz, tzdata, yaml, tqdm, six; from frontier.execution_time_predictor.step5_cost import step5_native_expert_features; from frontier.execution_time_predictor.moe_dataset_training import position_moe_operator_facts; print(\"OFFLINE_DEPENDENCIES_READY\", pandas.__version__)'")
for command in commands:
    log=Path(full['cloud_output'])/f"{command['split']}_{command['method']}_worker.log"
    worker.append(shlex.join(['bash','tests/integration/step5_profiling/run_on_worker.sh',*command['arguments']])+' 2>&1 | tee '+shlex.quote(str(log)))
resources=describe_job(stage,run_id,worker_command='\n'.join(worker),gpus=1,gpu_tag='H200',charged_group='step_main',
                       preemptible=False,timeout_seconds=plan['timeout_seconds'],image=plan['native_reference']['image'])
manifest={**full,**resources,'producer_commands':commands,'purpose':'D31_FINITE_DECODE_OPERATOR_CURVES',
          'expected_cells':{'train':864,'heldout':288},'admitted':False}
for key in ('attention_arguments','expected_attention_event_rows','expected_attention_gpu_active_rows','expected_attention_candidates','linear_plan'):
    manifest.pop(key)
paths=(WORKLOAD,'tests/comparison/dp_placement_pp/vllm_replay.py','tests/comparison/stage_admission_pp/vllm_burst_driver.py')
files=[(plan[key],'profile_artifacts/'+name) for key,name in (
    ('image_source_hashes','installed_source_pins.txt'),('native_source_receipt','native_installed_sources.json'),
    ('native_derivation_manifest','derivation_manifest.json'))]
files.extend([(plan_path,'profile_artifacts/profile_plan.json'),(root/'inputs/decode_dp4_train.json','profile_artifacts/moe_inputs.json'),
              (root/'inputs/decode_dp4_heldout.json','profile_artifacts/moe_inputs_heldout.json')])
result=stage_package(stage,manifest,repo_root=REPO_ROOT,dependency_site='/data/ycfeng/tmp/d31_item2b_env_20261029/offline_site',
                     additional_paths=paths,additional_files=files)
print(json.dumps({'stage':str(stage),'source':result['source'],'image':result['image'],'gpus':result['gpus'],
                  'commands':len(commands),'files':len(result['sha256']),'expected_cells':result['expected_cells']},indent=2))
