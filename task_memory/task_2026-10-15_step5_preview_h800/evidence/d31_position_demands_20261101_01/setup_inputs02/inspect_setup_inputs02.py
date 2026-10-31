"""Check the cache inputs affected by Simulator setup without constructing models."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from frontier.config import SimulationConfig, get_quantization_manager, global_vars
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.execution_time_predictor.prediction_model_identity import _serialize_selected_layer_cache_identity

ROOT = Path(__file__).resolve().parent
INPUT_ROOT = Path('/data/ycfeng/tmp/d31_input_integration_20261031_01')
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031')
COMMIT = 'cabcff41ad79be34adff4e971288e26a717f5b36'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshots(clusters):
    probe = ExecutionTimePredictionModelManager.__new__(ExecutionTimePredictionModelManager)
    values = {}
    for role, cluster in clusters.items():
        replica = cluster.replica_config
        contracts = probe._resolve_ffn_layer_contracts(role, replica, replica.model_config.is_moe)
        values[str(role)] = dict(
            cluster_num_replicas_present="cluster_num_replicas" in vars(replica),
            cluster_num_replicas=vars(replica).get("cluster_num_replicas"),
            hash_relevant_config=probe._get_hash_relevant_config(cluster.execution_time_predictor_config),
            quant_signature=replica.model_config.get_quant_signature(),
            ffn_layer_identities=[(family, _serialize_selected_layer_cache_identity(contract))
                for family, contract in contracts])
    return values


def main():
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip() == COMMIT
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=REPO).strip()
    output = ROOT / 'setup_inputs02'
    output.mkdir(exist_ok=False)
    result = dict(purpose='SIMULATOR_SETUP_CACHE_INPUTS_CHECK', started_at_utc=stamp(),
        candidate_commit=COMMIT, entry_sha256=digest(__file__), python=sys.version,
        python_executable=sys.executable, model_fits=0, manager_constructions=0,
        simulator_constructions=0, position_queries=0, original_cache_writes=0,
        observed_original_cache_loads=False, cases={})
    for case in ('h200_32', 'h200_64'):
        source = INPUT_ROOT / case / 'normal_init02/command.json'
        command = json.loads(source.read_text())
        assert command[:4] == [sys.executable, '-B', '-m', 'frontier.main']
        command[command.index('--metrics_config_output_dir') + 1] = str(output / case / 'metrics')
        sys.argv = command[3:]
        config = SimulationConfig.create_from_cli_args()
        clusters = config.get_clusters()
        before = snapshots(clusters)
        for cluster in clusters.values():
            cluster.replica_config.cluster_num_replicas = int(cluster.num_replicas)
        configs = {cluster.replica_config.model_config.get_name(): cluster.replica_config.model_config
            for cluster in clusters.values()}
        assert len(configs) == 1
        quantization = get_quantization_manager()
        quantization.configure_from_model_config(next(iter(configs.values())))
        global_vars.set_quantization_manager(quantization)
        after = snapshots(clusters)
        for role in before:
            for field in ('hash_relevant_config', 'quant_signature', 'ffn_layer_identities'):
                assert before[role][field] == after[role][field], (case, role, field)
        result['cases'][case] = dict(source_command=str(source), source_command_sha256=digest(source),
            before=before, after=after, result='PASS',
            limitation='This checks setup inputs only; the existing consumer must verify actual cache loads and Simulator initialization.')
    result.update(status='PASS', finished_at_utc=stamp(), checked_roles=4)
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(status=result['status'], checked_roles=4, model_fits=0,
        manager_constructions=0, simulator_constructions=0, position_queries=0)), flush=True)


if __name__ == '__main__':
    main()
