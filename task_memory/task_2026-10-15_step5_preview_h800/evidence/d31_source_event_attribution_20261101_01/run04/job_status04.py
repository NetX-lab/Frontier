import json, os
from steptron.utils.stepmind import get_rjob_client

client = get_rjob_client()
job = client.api.get_namespaced_custom_object(group=client.group, version=client.version, namespace=client.namespace,
                                              plural=client.plural, name=os.environ['STEPMIND_JOB'], _request_timeout=25)
status = job.get('status', {})
print(json.dumps({
    'name': job['metadata']['name'],
    'creator': job['metadata']['labels'].get('kubebrain.brainpp.cn/creator'),
    'preemptible': job['metadata']['labels'].get('quotagroup.brainpp.cn/preemptible'),
    'queue': job['metadata'].get('annotations', {}).get('stepmind.com/queue-name'),
    'phase': status.get('phase'), 'conditions': [c.get('type') + ':' + str(c.get('status')) for c in status.get('conditions', [])][-4:],
    'mounts': {name: task['template']['metadata'].get('annotations', {}).get('kubebrain.brainpp.cn/filestore-volume')
               for name, task in job['spec']['taskSpecs'].items()},
    'gpus': {name: task['template']['spec']['containers'][0].get('resources', {}).get('limits', {}).get('nvidia.com/gpu')
             for name, task in job['spec']['taskSpecs'].items()},
}, ensure_ascii=False))
