"""Profile H200_64 Simulator construction and its first position-priced forward groups.

Step 1 of option B in position_run_options06.md; makes no coverage claim. Uses a copy of
the accepted normal cache under this root, refuses any model fit, and stops after the
given number of forward groups, on SIGTERM or on SIGINT. cProfile covers the main thread.
Writes construction.pstats, run.pstats and profile_state.json.
"""
import cProfile
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from frontier.config import SimulationConfig
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.execution_time_predictor.sklearn_moe_execution_time_predictor import SklearnMoEExecutionTimePredictor
from frontier.simulator import Simulator
from frontier.utils.random import set_seeds

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04/h200_64/normal_init02')
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify')
COMMIT = '604385e0447c5d8bbe177ca941439f8b5b8b9a93'


class ProfileStopped(BaseException):
    """Ends the profiled phase; derived from BaseException so no `except Exception` absorbs it."""


def stamp():
    return datetime.now(timezone.utc).isoformat()


def main(group_limit):
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip() == COMMIT
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=REPO).strip()
    cache = ROOT / 'cache'
    source_cache = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((SOURCE / 'cache').glob('*.pkl'))}
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(cache.glob('*.pkl'))} == source_cache
    argv = json.loads((SOURCE / 'command.json').read_text())
    assert argv[argv.index('--replica_config_moe_routing_distribution_type') + 1] == 'position_cyclic'
    argv[argv.index('--metrics_config_cache_dir') + 1] = str(cache)
    argv[argv.index('--metrics_config_output_dir') + 1] = str(ROOT / 'metrics')
    argv[argv.index('--log_level') + 1] = 'warning'
    (ROOT / 'command.json').write_text(json.dumps(argv, indent=2) + '\n')
    state = dict(status='RUNNING', purpose='PROFILE_ONLY_NO_COVERAGE_CLAIM', candidate_commit=COMMIT, pid=os.getpid(),
                 started_at_utc=stamp(), group_limit=group_limit, copied_cache_models=len(source_cache),
                 construction_seconds=None, groups=[], position_calls=0)

    def save():
        temporary = ROOT / 'profile_state.json.pending'
        temporary.write_text(json.dumps(state, indent=1) + '\n')
        temporary.replace(ROOT / 'profile_state.json')

    def request_stop(signum, frame):
        raise ProfileStopped(signal.Signals(signum).name)

    def refuse_fit(self, execution_time_predictor_config):
        raise RuntimeError('Profiling cache miss reached estimator creation; no model was fitted')

    original_position = SklearnMoEExecutionTimePredictor._predict_step5_position_execution
    seen = set()
    run_started = [None]

    def count_position(self, batch, lane, **kwargs):
        key = (self._cluster_type.name, lane.routing_source.source_lanes[0].forward_group_id)
        if key not in seen:
            if len(seen) == group_limit:
                raise ProfileStopped('group_limit')
            seen.add(key)
            state['groups'].append(dict(role=key[0], forward_group_id=key[1],
                gathered_physical_rows=lane.routing_source.gathered_physical_rows,
                first_call_seconds=time.monotonic() - run_started[0], position_calls_before=state['position_calls']))
            save()
        state['position_calls'] += 1
        return original_position(self, batch, lane, **kwargs)

    save()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    ExecutionTimePredictionModelManager._create_estimator_and_params = refuse_fit
    SklearnMoEExecutionTimePredictor._predict_step5_position_execution = count_position
    phase, profile = 'construction', cProfile.Profile()
    try:
        sys.argv = argv[3:]
        started = time.monotonic()
        profile.enable()
        config = SimulationConfig.create_from_cli_args()
        set_seeds(config.seed)
        simulator = Simulator(config)
        profile.disable()
        profile.dump_stats(ROOT / 'construction.pstats')
        state['construction_seconds'] = time.monotonic() - started
        save()
        phase, profile = 'run', cProfile.Profile()
        run_started[0] = time.monotonic()
        profile.enable()
        simulator.run()
        state.update(status='RUN_FINISHED_BEFORE_GROUP_LIMIT')
    except ProfileStopped as stop:
        state.update(status='STOPPED', stop_reason=str(stop), stopped_phase=phase)
    except Exception as error:
        state.update(status='FAILED', failed_phase=phase, exception_type=type(error).__name__, error=str(error))
        raise
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        profile.disable()
        profile.dump_stats(ROOT / f'{phase}.pstats')
        if phase == 'run':
            state['run_seconds'] = time.monotonic() - run_started[0]
        state['finished_at_utc'] = stamp()
        save()
    return 0 if state['status'] == 'STOPPED' and state['stop_reason'] == 'group_limit' else 1


if __name__ == '__main__':
    raise SystemExit(main(int(sys.argv[1])))
