"""Coordinate an original-model native P/D run using the existing replay harness.

Optional config keys: `mode` (default `light`) selects the serving mode, `serve_observers`
(absent for clean native runs) holds the per-role recorder inputs, `replay_script` (default
`pd_replay.py` in `harness_dir`) is the client driver started on the prefill head with the
pd_replay arguments, and `evidence_dir` names a task-local directory that receives a copy of
each node's small records and the replay outputs after the run. `role_profiler_config` maps a
role to the vLLM `--profiler-config` of its servers; each node copies its worker-local
`torch_profiler_dir` into `torch_trace/` of its node record after its server stops.
The lifecycle setting `host_step_probe` enables the diagnostic host-step probe in the role
servers; each node gzips the probe's per-process step records into `host_probe/` of its
node record after its server stops.

`diagnostics` (absent for runs without diagnostics) holds the passive monitor settings that
the stage builder copies from the run definition; see `native_pd_diagnostics.KEYS`. The
monitor writes to `diagnostics/<lifecycle>/nodes/<host>/` under the NFS stage, with a
bounded server log tail, heartbeat, failure record and per-process stack dumps.
The complete server stdout spool is worker-local; an independent reader copies
it to the existing cloud `server.log`.

`lifecycles` (absent for a single-lifecycle run) lists server lifecycles that run in order
in one job; see `lifecycle_runs`. Each server runs in its own process group, and a lifecycle
ends only when every process of that group has exited, so the probe files are complete and
the next lifecycle's servers find the device memory free.
"""

import argparse
import contextlib
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback


def validate_promotion_receipt(config):
    """Validate the issued receipt before either check-only or submission."""
    binding = config.get('promotion_receipt')
    if binding is None:
        return None
    content = Path(binding['path']).read_bytes()
    if hashlib.sha256(content).hexdigest() != binding['sha256']:
        raise ValueError('Promotion receipt SHA-256 differs from the build binding')
    receipt = json.loads(content)
    issued = datetime.fromisoformat(receipt['issued_utc'])
    built = datetime.fromisoformat(binding['build_utc'])
    if (issued.tzinfo is None or built.tzinfo is None or not issued < built
            or not built <= datetime.now(timezone.utc)):
        raise ValueError('Promotion receipt issued_utc must be earlier than the build (both timezone-aware)')
    if receipt['predicate']['result'] is not True:
        raise ValueError('Promotion receipt does not qualify the 32-to-64 predicate')
    return binding.copy()


def write_run_manifest(config, authorization):
    """Bind actual clean sources and staged inputs before the native job launches."""
    import yaml

    def git(path, *args):
        return subprocess.run(['git', '--no-optional-locks', '-C', str(path), *args],
                              check=True, capture_output=True, text=True).stdout.strip()

    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    if not authorization.strip():
        raise ValueError('The native run requires the actual root/user authorization')
    validate_promotion_receipt(config)
    case_dir = Path(config['case_dir']).resolve()
    case = yaml.safe_load((case_dir / 'manifest.yaml').read_text())
    engine = json.loads((case_dir / 'inputs/engine.json').read_text())
    execution = json.loads((case_dir / 'inputs/native_config.json').read_text())
    if (engine != config['engine'] or execution != config
            or engine['vllm_version'] != '0.28.0' or config['mode'] != 'clean'):
        raise ValueError('Canonical native clean engine/config mismatch')
    source = Path(case['groundtruth_checkout_path']).resolve()
    source_commit = git(source, 'rev-parse', 'HEAD')
    source_dirty = git(source, 'status', '--short')
    if (source_commit != case['groundtruth_commit']
            or source_commit != engine['native_reference']['source_sha'] or source_dirty):
        raise ValueError(f'Native source must match the pinned clean checkout: {source_commit}, {source_dirty}')
    harness = Path(config['harness_worktree']).resolve()
    harness_commit = git(harness, 'rev-parse', 'HEAD')
    dirty = git(harness, 'status', '--short').splitlines()
    if dirty:
        raise ValueError(f'Commit the actual native harness before launch: {dirty}')
    stage = Path(config['script']).resolve().parent
    inputs = {'manifest.yaml': digest(case_dir / 'manifest.yaml')}
    for name in ('engine.json', 'native_config.json'):
        relative = f'inputs/{name}'
        inputs[relative] = digest(case_dir / relative)
    for name, expected in case['workload_sha256'].items():
        relative = f'inputs/trace/{name}'
        if digest(case_dir / relative) != expected or digest(stage / 'trace' / name) != expected:
            raise ValueError(f'Frozen canonical workload changed: {name}')
        inputs[relative] = expected
        inputs[str(stage / 'trace' / name)] = expected
    modules = {}
    for name, target in config['harness_files'].items():
        committed = subprocess.run(['git', '-C', str(harness), 'show', f'{harness_commit}:{name}'],
                                   check=True, capture_output=True).stdout
        expected = hashlib.sha256(committed).hexdigest()
        path = stage / target
        if digest(path) != expected:
            raise ValueError(f'Staged harness differs from its actual commit: {name}')
        modules[name] = expected
        inputs[str(path)] = expected
    for name, expected in config['model_hashes'].items():
        path = Path(config['model_dir']) / name
        if digest(path) != expected:
            raise ValueError(f'Original model metadata changed: {name}')
        inputs[str(path)] = expected
    for name, expected in config.get('retained_files', {}).items():
        if digest(stage / name) != expected:
            raise ValueError(f'Retained native launch dependency changed: {name}')
        inputs[str(stage / name)] = expected
    run_dir = case_dir / 'runs' / 'groundtruth_clean' / config['run_tag']
    manifest = dict(case_id=case['case_id'], run_tag=config['run_tag'],
        run_generation=case['run_generation'], mode='clean',
        written_before_launch_utc=datetime.now(timezone.utc).isoformat(),
        groundtruth_checkout_path=str(source), groundtruth_commit=source_commit,
        groundtruth_branch=git(source, 'branch', '--show-current'), groundtruth_tree_dirty=False,
        harness_worktree=str(harness), harness_commit=harness_commit,
        harness_branch=git(harness, 'branch', '--show-current'), harness_tree_dirty_paths=dirty,
        engine_config='inputs/engine.json', trace_dir='inputs/trace',
        execution_config='inputs/native_config.json', inputs_sha256=inputs, harness_sha256=modules,
        resources={key: config[key] for key in ('gpu_type', 'replica', 'gpu', 'charged_group',
                   'image', 'cpu', 'mem_gb', 'timeout_seconds', 'replay_timeout_s')} |
                  {'gpus': config['replica'] * config['gpu']}, authorization=authorization)
    if 'preemptible' in config:
        manifest['resources']['preemptible'] = config['preemptible']
    if 'promotion_receipt' in config:
        manifest['promotion_receipt'] = validate_promotion_receipt(config)
    run_dir.mkdir(parents=True, exist_ok=False)
    path = run_dir / 'run_manifest.json'
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    return path


def write_launcher_receipt(config, rjob_name, config_path):
    """Bind the controller's actual submission identity to its prelaunch inputs."""
    if not rjob_name:
        raise ValueError('The actual submitted RJob name is required')
    root = Path(config['case_dir']) / 'runs' / 'groundtruth_clean' / config['run_tag']
    manifest_path = root / 'run_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    path = root / 'launcher_receipt.json'
    path.write_text(json.dumps(dict(rjob_name=rjob_name, run_generation=manifest['run_generation'],
        run_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        execution_config_sha256=hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
        recorded_at_utc=datetime.now(timezone.utc).isoformat()), indent=2, sort_keys=True) + '\n')
    return path


def stage_run_manifest(config, root):
    """Retain the already-written pre-launch evidence alongside native outputs."""
    case_dir = Path(config['case_dir'])
    source = case_dir / 'runs' / 'groundtruth_clean' / config['run_tag'] / 'run_manifest.json'
    manifest = json.loads(source.read_text())
    cloud_case = root.parents[2]
    for name in (n for n in manifest['inputs_sha256'] if not Path(n).is_absolute()):
        destination = cloud_case / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(case_dir / name, destination)
    shutil.copy2(source, root / 'run_manifest.json')
    receipt = source.parent / 'launcher_receipt.json'
    # The controller can record submission after the worker starts. Admission
    # still requires the receipt; a missing copy must not stop native work.
    if receipt.is_file():
        shutil.copy2(receipt, root / receipt.name)


def node_plan(config, peers, host, devices):
    """Map observed hosts to internal-DP heads and headless peers in each role."""
    peers = sorted(peers, key=lambda peer: peer['host'])
    engine = dict(config['engine'])
    local = config['data_parallel_size_local']
    dp = engine['data_parallel_size']
    if dp % local or len(peers) != 2 * (dp // local):
        raise ValueError('P/D node count must match the declared local DP partition')
    if (len({peer['host'] for peer in peers}) != len(peers)
            or len({peer['ip'] for peer in peers}) != len(peers)):
        raise ValueError('P/D requires distinct observed hosts and node addresses')
    count = engine['tensor_parallel_size'] * local
    if len(devices) != count or len(set(devices)) != count:
        raise ValueError('Visible device count must match TP times local DP size')
    position = [peer['host'] for peer in peers].index(host)
    nodes_per_role = dp // local
    role = ('prefill', 'decode')[position // nodes_per_role]
    block_counts = config.get('role_num_gpu_blocks_override', {})
    if (type(block_counts) is not dict or set(block_counts) - {'prefill', 'decode'}
            or any(type(value) is not int or value <= 0 for value in block_counts.values())):
        raise ValueError('Role GPU block overrides require positive integer counts')
    if role in block_counts:
        engine['num_gpu_blocks_override'] = block_counts[role]
    iteration_counts = config.get('role_profiler_max_iterations', {})
    if (type(iteration_counts) is not dict or set(iteration_counts) - {'prefill', 'decode'}
            or any(type(value) is not int or value <= 0 for value in iteration_counts.values())):
        raise ValueError('Role profiler iteration overrides require positive integer counts')
    profilers = config.get('role_profiler_config', {})
    if (type(profilers) is not dict or set(profilers) - {'prefill', 'decode'}
            or any(not Path(value.get('torch_profiler_dir', '')).is_absolute()
                   for value in profilers.values())):
        raise ValueError('Role profiler configs require an absolute worker-local trace directory')
    if role in profilers:
        engine['profiler_config'] = profilers[role]
    lane = position % nodes_per_role * local
    profiler = engine.get('profiler_config') or {}
    if (engine.get('worker_extension_cls') == 'native_serve_profile.NativeServeProfile'
            and profiler.get('profiler') == 'torch'
            and isinstance(profiler.get('torch_profiler_dir'), str)
            and Path(profiler['torch_profiler_dir']).is_absolute()):
        engine['profiler_config'] = profiler | {
            'torch_profiler_dir': str(Path(profiler['torch_profiler_dir']) / role / f'dp{lane}')}
        if role in iteration_counts:
            engine['profiler_config']['max_iterations'] = iteration_counts[role]
    heads = dict(zip(('prefill', 'decode'), (peers[0], peers[nodes_per_role])))
    engine.update(host=peers[position]['ip'], data_parallel_size_local=local,
                  data_parallel_address=heads[role]['ip'],
                  data_parallel_rpc_port=config['dp_rpc_ports'][role],
                  role_devices={role: devices}, headless=lane != 0)
    if lane:
        engine['data_parallel_start_rank'] = lane
    elif 'data_parallel_start_rank' in engine:
        raise ValueError('An internal-DP API head cannot specify a start rank')
    engine['kv_transfer'] = engine['kv_transfer'] | {'side_channel_host': engine['host']}
    return dict(position=position, role=role, lane=lane, engine=engine,
                heads=heads, peers=peers,
                 urls={name: f"http://{peer['ip']}:{config['http_ports'][name]}"
                       for name, peer in heads.items()})


def pd_state_environment(config, role, scratch, stage, inherited):
    """Activate opt-in diagnostic hooks only in role servers, never clean replay clients."""
    settings = config.get('pd_state_observation')
    if settings is None:
        return inherited, {}
    settings = settings | {
        'role': role, 'output_dir': str(scratch / 'pd_state')}
    changed = {
        'STEP5_PD_STATE_OBSERVATION': json.dumps(settings, sort_keys=True),
        'PYTHONPATH': os.pathsep.join([str(stage / 'r2_bootstrap'), str(stage),
                                      inherited.get('PYTHONPATH', '')]).rstrip(os.pathsep)}
    return inherited | changed, changed


def host_probe_environment(config, role, scratch, stage, inherited):
    """Activate the diagnostic host-step probe only in role servers, never replay clients.

    The probe variable is owned here: an inherited value never reaches a server, so only a
    lifecycle that enables `host_step_probe` is instrumented.
    """
    env = {key: value for key, value in inherited.items() if key != 'STEP5_HOST_STEP_PROBE'}
    if not config.get('host_step_probe'):
        return env, {}
    changed = {
        'STEP5_HOST_STEP_PROBE': json.dumps({'role': role, 'output_dir': str(scratch / 'host_probe')},
                                            sort_keys=True),
        'PYTHONPATH': os.pathsep.join([str(stage / 'host_probe_bootstrap'),
                                      env.get('PYTHONPATH', '')]).rstrip(os.pathsep)}
    return env | changed, changed


def lifecycle_runs(config):
    """Name, configuration and stage-relative trace directory of each server lifecycle.

    A run without `lifecycles` is one unnamed lifecycle that writes to the run's output and
    evidence directories and replays `trace/`. A listed lifecycle `{name, settings}` adds
    its `settings` to the run configuration, writes to `lifecycles/<name>/` of the output and
    evidence directories and replays `trace/<name>/`.
    """
    if 'host_step_probe' in config:
        raise ValueError('Enable the host-step probe in the probing lifecycle settings')
    lifecycles = config.get('lifecycles')
    if lifecycles is None:
        return [(None, config, 'trace')]
    return [(lifecycle['name'], config | lifecycle['settings'] | {
        'output_dir': str(Path(config['output_dir']) / 'lifecycles' / lifecycle['name']),
        'evidence_dir': str(Path(config['evidence_dir']) / 'lifecycles' / lifecycle['name'])},
        f"trace/{lifecycle['name']}") for lifecycle in lifecycles]


def group_members(group):
    """Live processes of a process group; a zombie holds no device memory."""
    members = []
    for stat in Path('/proc').glob('[0-9]*/stat'):
        try:
            state, _, member_group = stat.read_text().rsplit(')', 1)[1].split()[:3]
        except OSError:
            continue
        if int(member_group) == group and state != 'Z':
            members.append(int(stat.parent.name))
    return members


def end_process_group(group, timeout_s):
    """Wait for every process the server started, then kill the ones that remain."""
    for kill in (False, True):
        if kill:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)
        deadline = time.monotonic() + timeout_s
        while (members := group_members(group)) and time.monotonic() < deadline:
            time.sleep(1)
        if not members:
            return {'killed': kill, 'remaining': []}
    return {'killed': True, 'remaining': members}


def run(config):
    """Run each server lifecycle in order; stop at the first one that fails."""
    for _, settings, trace in lifecycle_runs(config):
        exit_code = run_lifecycle(settings, Path(config['script']).parent / trace)
        if exit_code:
            return exit_code
    return 0


def run_lifecycle(config, trace):
    stage = Path(config['script']).parent
    sys.path[:0] = [str(stage), str(Path(config['harness_dir']))]
    from probe_nixl_read import SYSFS_INFINIBAND, gid_table, roce_v2_ipv4_ports
    from probe_runtime_inventory import primary_ipv4, read_text, sha256, weight_candidates, write_json
    from pd_replay import instance_devices, instance_env, kv_transfer_config
    from vllm_replay import NATIVE_WORKER_EXTENSIONS, adapter_record, runtime_version, server_command, stop_server

    host = socket.gethostname()
    observation = None
    if 'diagnostics' in config:
        if __package__:
            from . import native_pd_diagnostics as diagnostics
        else:
            import native_pd_diagnostics as diagnostics
        observation = diagnostics.start(config, stage, host)

    def observe(**values):
        if observation is not None:
            observation.update(**values)

    root = Path(config['output_dir'])
    if not root.resolve().is_relative_to('/mnt/codesign-exp/ycfeng'):
        raise ValueError('P/D output must remain inside the personal cloud root')
    mode = config.get('mode', 'light')
    observers = config.get('serve_observers')
    node = root / 'nodes' / host
    node.mkdir(parents=True, exist_ok=False)
    with (node / 'worker.log').open('w', buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    result = dict(host=host, qualification_verified=False, observation_errors=[], shutdown_timings={})
    timings = result['shutdown_timings']
    server = replay = None
    plan = None
    exit_code = 1
    stop_heartbeat = threading.Event()
    peer_heartbeats = {}

    def record(name):
        result['stage'] = name
        observe(stage=name)
        try:
            write_json(node / 'result.json', result)
        except Exception:
            error = traceback.format_exc()
            result['observation_errors'].append(error)
            print('NATIVE_PD_OBSERVATION_ERROR', error, flush=True)
        print('NATIVE_PD_STAGE', name, flush=True)

    def write_heartbeat(count):
        write_json(node / 'heartbeat.json', dict(count=count, utc=datetime.now(timezone.utc).isoformat()))

    def keep_heartbeat():
        count = 1
        while not stop_heartbeat.wait(config['heartbeat_interval_s']):
            count += 1
            try:
                write_heartbeat(count)
            except Exception:
                # A node that cannot publish its heartbeat is judged by its
                # peers through the staleness limit.
                result['observation_errors'].append(traceback.format_exc())
                print('NATIVE_PD_OBSERVATION_ERROR', result['observation_errors'][-1], flush=True)

    heartbeat = threading.Thread(target=keep_heartbeat, name='native-pd-heartbeat', daemon=True)

    def stale_peers():
        """Name undrained peers whose heartbeat has not changed within the configured limit.

        Change is measured on this node's monotonic clock, so peer clock skew
        does not matter.
        """
        now = time.monotonic()
        stale = []
        for path in root.glob('nodes/*/heartbeat.json'):
            peer = path.parent
            if peer.name == host or (peer / 'drained.json').exists():
                continue
            beat = path.read_bytes()
            if peer.name not in peer_heartbeats or peer_heartbeats[peer.name][0] != beat:
                peer_heartbeats[peer.name] = (beat, now)
            elif now - peer_heartbeats[peer.name][1] > config['peer_heartbeat_timeout_s']:
                stale.append(peer.name)
        return sorted(stale)

    def await_condition(condition, timeout, *, native_required=False):
        deadline = time.monotonic() + timeout
        observe(deadline_s=deadline)
        try:
            while True:
                failed = list(root.glob('nodes/*/failed.json'))
                if failed:
                    raise RuntimeError(f'Native P/D peer failed: {failed}')
                stale = stale_peers()
                if stale:
                    raise RuntimeError(f"Native P/D peer heartbeat unchanged for more than "
                                       f"{config['peer_heartbeat_timeout_s']} s: {stale}")
                if native_required and server.poll() is not None:
                    observe(trigger='early_exit')
                    result['native_exit_before_requested_stop'] = server.returncode
                    raise RuntimeError(f'Native server exited early: {server.returncode}')
                if condition():
                    return
                if time.monotonic() >= deadline:
                    observe(trigger='deadline')
                    raise TimeoutError('Native P/D rendezvous or workload deadline exceeded')
                time.sleep(1)
        finally:
            observe(deadline_s=None)

    try:
        scratch = Path(tempfile.mkdtemp(prefix='native_pd_'))
        for name, child in config['cache_environment'].items():
            os.environ[name] = str(scratch / child)
        model = Path(config['model_dir'])
        result['model_hashes'] = {path.name: sha256(path) for path in model.iterdir()}
        if result['model_hashes'] != config['model_hashes']:
            raise ValueError('Original metadata allowlist or hash mismatch')
        package = Path(config['installed_package'])
        result['native_source_hashes'] = {}
        for name, expected in config['expected_source_hashes'].items():
            result['native_source_hashes'][name] = sha256(package.parent / name)
            if result['native_source_hashes'][name] != expected:
                raise ValueError(f'Locked native source mismatch: {name}')
        record('rendezvous')
        # The first heartbeat precedes ready.json, so every peer that passes
        # the rendezvous is under the staleness check.
        write_heartbeat(1)
        heartbeat.start()
        write_json(node / 'ready.json', dict(host=host, ip=primary_ipv4()))
        await_condition(lambda: len(list(root.glob('nodes/*/ready.json'))) == config['replica'],
                        config['peer_wait_seconds'])
        peers = [json.loads(path.read_text()) for path in root.glob('nodes/*/ready.json')]
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        devices = visible.split(',') if visible else [str(index) for index in range(config['gpu'])]
        plan = node_plan(config, peers, host, devices)
        drain_paths = [root / 'nodes' / peer['host'] / 'drained.json' for peer in plan['peers']]
        result['plan'] = plan
        if plan['position'] == 0 and 'case_dir' in config:
            try:
                stage_run_manifest(config, root)
            except Exception:
                result['observation_errors'].append(traceback.format_exc())
                print('NATIVE_PD_OBSERVATION_ERROR', result['observation_errors'][-1], flush=True)
        role = plan['role']
        observe(role=role, lane=plan['lane'])
        rdma = {device.name: {port.name: dict(state=read_text(port / 'state'),
                 link_layer=read_text(port / 'link_layer'), gids=gid_table(port))
                 for port in (device / 'ports').glob('*')}
                 for device in SYSFS_INFINIBAND.glob('*')}
        result['ucx_devices'] = roce_v2_ipv4_ports(rdma)
        if not result['ucx_devices']:
            raise RuntimeError('No ACTIVE RoCE v2 IPv4 port')
        os.environ['UCX_NET_DEVICES'] = ','.join(result['ucx_devices'])
        try:
            result['nvidia_smi'] = subprocess.check_output(['nvidia-smi', '-L'], text=True)
            result['versions'] = {name: importlib.metadata.version(name)
                                  for name in ('torch', 'vllm', 'aiohttp')}
        except Exception:
            result['observation_errors'].append(traceback.format_exc())
        from frontier.profiling.common.vllm_compat import check_vllm_version
        check_vllm_version(adapter_record(runtime_version(plan["engine"]))["version_label"])
        selected = instance_devices(dict(os.environ), engine=plan['engine'], role=role)
        observer = None if observers is None else observers[role]
        env, changed = instance_env(mode, plan['engine'], node, dict(os.environ),
                                    selected[role], observer=observer, role=role)
        env['VLLM_ENGINE_READY_TIMEOUT_S'] = str(config['startup_timeout_s'])
        changed['VLLM_ENGINE_READY_TIMEOUT_S'] = env['VLLM_ENGINE_READY_TIMEOUT_S']
        if plan['engine'].get('worker_extension_cls') in NATIVE_WORKER_EXTENSIONS:
            fields = ('FRONTIER_NATIVE_SERVING_EVIDENCE_DIR',
                      'FRONTIER_NATIVE_RUN_GENERATION', 'FRONTIER_NATIVE_ROLE')
            for name in fields:
                env.pop(name, None)
            try:
                source = (Path(config['case_dir']) / 'runs' / 'groundtruth_clean' /
                          config['run_tag'] / 'run_manifest.json')
                generation = json.loads(source.read_text())['run_generation']
                if not isinstance(generation, str) or not generation:
                    raise ValueError('Actual prelaunch run generation must be a nonempty string')
                values = dict(zip(fields, (str(node), generation, role)))
                module_hash = sha256(Path(config['harness_dir']) /
                    NATIVE_WORKER_EXTENSIONS[plan['engine']['worker_extension_cls']])
                env.update(values)
                changed.update(values)
                if 'serving_profile_limits' in config:
                    env['FRONTIER_NATIVE_PROFILE_LIMITS'] = json.dumps(config['serving_profile_limits'])
                    changed['FRONTIER_NATIVE_PROFILE_LIMITS'] = env['FRONTIER_NATIVE_PROFILE_LIMITS']
                result['serving_instrumentation'] = dict(
                    extension=plan['engine']['worker_extension_cls'],
                    module_sha256=module_hash,
                    native_python_callables_wrapped=True, device_completion_observed=False,
                    overhead_measured=False,
                    counter_semantics='Successful native host returns; serving/profile/dummy/capture separate')
            except Exception:
                result['observation_errors'].append(traceback.format_exc())
                print('NATIVE_PD_OBSERVATION_ERROR', result['observation_errors'][-1], flush=True)
        env, state_env = pd_state_environment(config, role, scratch, stage, env)
        changed.update(state_env)
        env, probe_env = host_probe_environment(config, role, scratch, stage, env)
        changed.update(probe_env)
        if observation is None:
            env.pop('STEP5_NATIVE_PD_DIAGNOSTICS', None)
        else:
            env, diagnostics_env = diagnostics.environment(config, stage, observation.local, env)
            changed.update(diagnostics_env)
        port = config['http_ports'][role]
        command = server_command(plan['engine'], model, port) + [
            '--kv-transfer-config', json.dumps(kv_transfer_config(plan['engine'], role, port))]
        result.update(server_command=command, server_env_set=changed)
        record('native_start')
        server_log = (node / 'server.log').open('w') if observation is None else observation.server_log
        with server_log as log:
            server = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True)
        observe(group=server.pid, headless=bool(plan['lane']), server_launch_s=time.monotonic(), startup_ready=False)
        if 'case_dir' in config and mode == 'clean':
            try:
                manifest_path = (Path(config['case_dir']) / 'runs' / 'groundtruth_clean' /
                                 config['run_tag'] / 'run_manifest.json')
                manifest = json.loads(manifest_path.read_text())
                result.update(server_pid=server.pid, server_started_at_utc=datetime.now(timezone.utc).isoformat(),
                              run_manifest_sha256=sha256(manifest_path), run_generation=manifest['run_generation'])
                record('native_launched')
            except Exception:
                result['observation_errors'].append(traceback.format_exc())
                print('NATIVE_PD_OBSERVATION_ERROR', result['observation_errors'][-1], flush=True)
        if plan['lane'] == 0:
            import urllib.request

            def healthy():
                try:
                    with urllib.request.urlopen(plan['urls'][role] + '/health', timeout=2) as response:
                        return response.status == 200
                except OSError:
                    return False

            await_condition(healthy, config['startup_timeout_s'], native_required=True)
            observe(startup_ready=True)
            ready = dict(role=role, url=plan['urls'][role])
            if 'server_pid' in result:
                ready.update({key: result[key] for key in ('server_pid', 'server_started_at_utc',
                             'run_manifest_sha256', 'run_generation')})
                ready.update(ready_at_utc=datetime.now(timezone.utc).isoformat(), health_status=200)
            write_json(node / 'server_ready.json', ready)
        record('await_replay')
        if plan['position'] == 0:
            await_condition(lambda: len(list(root.glob('nodes/*/server_ready.json'))) == 2,
                            config['startup_timeout_s'], native_required=True)
            replay_script = config.get('replay_script', str(Path(config['harness_dir']) / 'pd_replay.py'))
            replay_command = [sys.executable, replay_script,
                '--engine-config', str(stage / 'engine.json'), '--trace-dir', str(trace),
                '--output-dir', str(root / ('run' if 'case_dir' in config else 'replay')),
                '--mode', mode, '--model-dir', str(model),
                '--prefill-url', plan['urls']['prefill'], '--decode-url', plan['urls']['decode'],
                '--proxy-port', str(config['proxy_port']),
                '--startup-timeout-s', str(config['startup_timeout_s']),
                '--drain-s', str(config['drain_seconds'])]
            if config.get('pair_warmup'):
                replay_command.append('--pair-warmup')
            for field in ('idle_timeout_s', 'idle_poll_s'):
                if field in config:
                    replay_command += ['--' + field.replace('_', '-'), str(config[field])]
            if observers is not None:
                replay_command += ['--observer-config', str(stage / 'serve_observers.json')]
            result['replay_command'] = replay_command
            record('replay')
            with (node / 'replay.log').open('w') as log:
                replay = subprocess.Popen(replay_command, stdout=log, stderr=subprocess.STDOUT)
            await_condition(lambda: replay.poll() is not None, config['replay_timeout_s'],
                            native_required=True)
            write_json(root / 'replay_finished.json', dict(returncode=replay.returncode))
        else:
            await_condition(lambda: (root / 'replay_finished.json').is_file(),
                            config['startup_timeout_s'] + config['replay_timeout_s'],
                            native_required=True)
        exit_code = json.loads((root / 'replay_finished.json').read_text())['returncode']
        record('drain_returned')
        write_json(node / 'drained.json', dict(role=role, lane=plan['lane']))
        if plan['lane'] == 0:
            timings['drain_quorum_wait'] = dict(start_monotonic=time.monotonic())
            try:
                await_condition(lambda: all(path.is_file() for path in drain_paths),
                                config['peer_wait_seconds'], native_required=True)
            finally:
                timings['drain_quorum_wait']['end_monotonic'] = time.monotonic()
    except BaseException:
        exit_code = 1
        result['exception'] = traceback.format_exc()
        failure = dict(host=host, error=result['exception'])
        if observation is not None:
            observation.failure(failure)
        write_json(node / 'failed.json', failure)
        print(result['exception'], flush=True)
    finally:
        # This node has drained or failed, so its peers no longer check its heartbeat.
        stop_heartbeat.set()
        if heartbeat.is_alive():
            heartbeat.join()
        observe(stopping=True, deadline_s=None)

        def stop_observed(process):
            observe(deadline_s=time.monotonic() + config['stop_timeout_s'])
            try:
                return stop_server(process, config['stop_timeout_s'])
            finally:
                observe(deadline_s=None)

        if replay is not None and replay.poll() is None:
            result['replay_stop'] = stop_observed(replay)
        if server is not None:
            result['shutdown_order'] = dict(drained_before_stop=(node / 'drained.json').is_file(),
                all_nodes_drained_before_head_stop=sorted(p.parent.name for p in drain_paths if p.is_file())
                    if plan is not None and plan['lane'] == 0 else [],
                native_returned_before_requested_stop=server.poll() is not None)
            if plan['lane'] and not (node / 'failed.json').exists():
                head_stopped = root / 'nodes' / plan['heads'][plan['role']]['host'] / 'native_stopped.json'
                timings['head_marker_wait'] = dict(start_monotonic=time.monotonic())
                deadline = timings['head_marker_wait']['start_monotonic'] + config['peer_wait_seconds']
                observe(deadline_s=deadline)
                while not head_stopped.exists() and time.monotonic() < deadline:
                    if server.poll() not in (None, 0):
                        break
                    time.sleep(1)
                timings['head_marker_wait']['end_monotonic'] = time.monotonic()
                result['shutdown_order']['head_stopped_before_headless_stop'] = head_stopped.exists()
                if not head_stopped.exists():
                    result['observation_errors'].append('Head shutdown marker missing; native stop order unverified')
            result['shutdown_order']['native_returned_before_requested_stop'] = server.poll() is not None
            timings['native_stop'] = dict(start_monotonic=time.monotonic())
            try:
                result['server_stop'] = stop_observed(server)
            finally:
                timings['native_stop']['end_monotonic'] = time.monotonic()
            observe(deadline_s=time.monotonic() + config['stop_timeout_s'])
            result['server_group_exit'] = end_process_group(server.pid, config['stop_timeout_s'])
            if result['server_group_exit']['remaining']:
                observe(trigger='deadline')
            observe(deadline_s=None)
            if result['server_stop']['returncode'] != 0 or result['server_group_exit']['remaining']:
                exit_code = 1
            write_json(node / 'native_stopped.json',
                       result['server_stop'] | {'shutdown_order': result['shutdown_order']})
            if 'profiler_config' in plan['engine']:
                try:
                    shutil.copytree(plan['engine']['profiler_config']['torch_profiler_dir'],
                                    node / 'torch_trace')
                except Exception:
                    error = traceback.format_exc()
                    result['observation_errors'].append(error)
                    print('NATIVE_PD_OBSERVATION_ERROR', error, flush=True)
        try:
            result['weight_audit'] = weight_candidates([scratch / 'hf', model],
                                                        tuple(config['weight_suffixes']))
        except Exception:
            result['observation_errors'].append(traceback.format_exc())
        try:
            if 'pd_state_observation' in config and (scratch / 'pd_state').is_dir():
                shutil.copytree(scratch / 'pd_state', node / 'pd_state', dirs_exist_ok=True)
            if 'pd_state_observation' in config and server is not None and (
                    'native_exit_before_requested_stop' in result or result['server_stop']['returncode'] != 0):
                output = node / 'pd_state'
                output.mkdir(exist_ok=True)
                (output / 'native_lifecycle.jsonl').write_text(json.dumps({
                    'event': 'native_error', 'role': plan['role'], 'host': host,
                    'pid': os.getpid(), 'monotonic_ns': time.monotonic_ns(),
                    'message': 'Native server exited before the required lifecycle completed',
                    'native_exit_before_requested_stop': result.get('native_exit_before_requested_stop'),
                    'server_stop': result['server_stop']}) + '\n')
        except Exception:
            error = traceback.format_exc()
            result['observation_errors'].append(error)
            print('PD_STATE_OBSERVATION_ERROR', error, flush=True)
        try:
            if config.get('host_step_probe') and (scratch / 'host_probe').is_dir():
                (node / 'host_probe').mkdir(exist_ok=True)
                for path in sorted((scratch / 'host_probe').glob('*.jsonl')):
                    with path.open('rb') as source, gzip.open(
                            node / 'host_probe' / (path.name + '.gz'), 'wb') as target:
                        shutil.copyfileobj(source, target)
        except Exception:
            error = traceback.format_exc()
            result['observation_errors'].append(error)
            print('HOST_STEP_PROBE_ERROR', error, flush=True)
        result['workload_returncode'] = exit_code
        record('finished')
        if observation is not None:
            # Complete the cloud server log copy before the node record goes to evidence.
            observation.finish(exit_code)
        if 'evidence_dir' in config:
            try:
                evidence = Path(config['evidence_dir'])
                shutil.copytree(node, evidence / 'nodes' / host, dirs_exist_ok=True)
                if plan is not None and plan['position'] == 0 and (root / 'replay').is_dir():
                    shutil.copytree(root / 'replay', evidence / 'replay', dirs_exist_ok=True)
            except Exception:
                error = traceback.format_exc()
                result['observation_errors'].append(error)
                print('NATIVE_PD_OBSERVATION_ERROR', error, flush=True)
                record('finished')
    return exit_code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    raise SystemExit(run(json.loads(parser.parse_args().config.read_text())))
