from pathlib import Path
from datetime import datetime, timezone
import json, socket
from steptron.utils.stepmind import get_rjob_client

root = Path('/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02')
ready = json.loads((root / 'ready_packages02.json').read_text())
tags = {p['run_id'] for p in ready['packages']}
client = get_rjob_client()
items, cursor, pages = [], None, 0
while True:
    args = dict(group=client.group, version=client.version, namespace=client.namespace,
                plural=client.plural, label_selector='kubebrain.brainpp.cn/creator=i-fengyicheng',
                limit=100, _request_timeout=25)
    if cursor:
        args['_continue'] = cursor
    response = client.api.list_namespaced_custom_object(**args)
    items.extend(response['items'])
    pages += 1
    cursor = response.get('metadata', {}).get('continue')
    if not cursor:
        break
jobs, duplicates, active_h200, active_task_h200 = [], [], 0, 0
for item in items:
    meta, tasks, status = item['metadata'], item.get('spec', {}).get('taskSpecs', {}), item.get('status', {})
    row = {'name': meta['name'], 'creator': meta.get('labels', {}).get('kubebrain.brainpp.cn/creator'),
           'phase': status.get('phase'), 'preemptible': meta.get('labels', {}).get('quotagroup.brainpp.cn/preemptible'),
           'created_at': meta.get('creationTimestamp'), 'tasks': []}
    matched, task_owned = False, False
    for label, task in tasks.items():
        template = task.get('template', {})
        pod, ann = template.get('spec', {}), template.get('metadata', {}).get('annotations', {})
        containers = pod.get('containers', [])
        env = {e['name']: e.get('value') for c in containers for e in c.get('env', []) if e['name'] in ('EXP_ID', 'PYTHONPATH')}
        exp = env.get('EXP_ID', '') or ''
        matched = matched or any(exp.split('/')[0] == tag or exp.split('/')[0].startswith(tag + '_') for tag in tags)
        mount = ann.get('kubebrain.brainpp.cn/filestore-volume', '')
        task_owned = task_owned or 'd31_' in mount or any(t in exp for t in ('d31', 'item2b'))
        gpu = sum(int(c.get('resources', {}).get('limits', {}).get('nvidia.com/gpu', 0)) for c in containers) * int(task.get('replicas', 1))
        row['tasks'].append({'name': label, 'experiment_id': exp, 'mount': mount, 'image': [c.get('image') for c in containers],
                             'gpus': gpu, 'replicas': task.get('replicas'), 'nodeSelector': pod.get('nodeSelector', {}),
                             'charged_group': template.get('metadata', {}).get('labels', {}).get('quotagroup.brainpp.cn/name')})
        h200 = 'H200' in task.get('positiveTags', []) or 'H200' in json.dumps(pod.get('affinity', {})) or 'H200' in json.dumps(pod.get('nodeSelector', {}))
        if h200 and str(row['phase']).lower() not in ('succeeded', 'failed', 'stopped', 'deleted'):
            active_h200 += gpu
            if task_owned:
                active_task_h200 += gpu
    if matched:
        duplicates.append(row)
    if matched or str(row['phase']).lower() not in ('succeeded', 'failed', 'stopped', 'deleted'):
        jobs.append(row)
local = [p['run_id'] for p in ready['packages'] if (Path(p['ops']) / 'submission.json').exists()]
requested, authorized = ready['total_gpus'], ready['authorized_gpus']
receipt = {'queried_at_utc': datetime.now(timezone.utc).isoformat(), 'host': socket.gethostname(),
           'creator_filter': 'i-fengyicheng', 'pages': pages, 'examined_jobs': len(items), 'duplicate_packages': duplicates,
           'existing_local_submissions': local, 'active_personal_h200_gpus': active_h200, 'active_task_h200_gpus': active_task_h200,
           'requested_gpus': requested, 'authorized_gpus': authorized, 'jobs': jobs,
           'status': 'PASS' if not duplicates and not local and active_task_h200 + requested <= authorized else 'EXISTING_OR_RESOURCE_CONFLICT'}
(root / 'platform_preflight02.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps({k: v for k, v in receipt.items() if k != 'jobs'}))
if receipt['status'] != 'PASS':
    raise SystemExit(2)
