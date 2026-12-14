"""Dump H200 training identities, measured coordinates and step costs for a tree comparison.

Run from the tree under test, with it and tests/unit on PYTHONPATH. The argument
is a private output directory; all fitted models and metrics are written there.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from frontier.config import global_vars
from frontier.entities import DummyForwardBatch
from frontier.entities.batch import DecodeCudaGraphMetadata, KVBlockTableWrites, KVCacheBlockZeroing
from frontier.execution_time_predictor.dsv4_operator_predictor import OPERATOR_MODEL_PREFIX
from frontier.execution_time_predictor.prediction_model_registry import PredictionModelRegistry
from frontier.execution_time_predictor.sklearn_execution_time_predictor import SklearnExecutionTimePredictor
from frontier.training.linear_op_trainer import LinearOpTrainer
from frontier.types import ClusterType
from test_dsv4_operator_consumer import construct
from test_dsv4_runner_consumer import layer, real_forward

OPERATORS = ('kv_cache_block_zero', 'dsv4_block_table_write', 'dsv4_input_preparation', 'dsv4_sampling')


def dump(root):
    root.mkdir(parents=True, exist_ok=True)
    registry = PredictionModelRegistry()
    trainer = object.__new__(LinearOpTrainer)
    hashes = {}
    original = SklearnExecutionTimePredictor._get_model_hash

    def record_hash(self, model_name, df=None):
        independent = original(self, model_name, df)
        if df is not None:
            precision = self._model_config.get_default_precision()
            family = self._active_measurement_type
            trainer.execution_time_predictor_config = self._config
            trainer._measurement_type, trainer._profiling_precision = family, precision
            hashes[model_name] = [independent, registry._get_model_hash(
                model_name, df, self._config, precision.name, family), trainer._get_model_hash(model_name, df)]
        return independent

    with patch.multiple(global_vars, KV_CONNECTOR='none', VLLM_VERSION='v0.28.0',
                        DECODE_CUDA_GRAPH_MODE='full_and_piecewise'), patch.object(
            SklearnExecutionTimePredictor, '_get_model_hash', record_hash):
        predictor = construct(root)
        predictions = {}
        for name, model in predictor._models.items():
            if not name.startswith(OPERATOR_MODEL_PREFIX) or not any(scope in name for scope in OPERATORS):
                continue
            for kind, fitted in [('cost', model), ('count', model._frontier_kernel_count_model)]:
                lookup = fitted._frontier_exact_lookup
                keys = sorted(lookup)
                frame = pd.DataFrame(keys, columns=fitted._frontier_feature_names)
                predictions[name + '/' + kind] = list(zip(keys, (lookup[k] for k in keys), fitted.predict(frame)))
        steps = {}
        for role in (ClusterType.MONOLITHIC, ClusterType.PREFILL, ClusterType.DECODE):
            predictor._cluster_type = role
            for mode in ('FULL', 'PIECEWISE', 'NONE'):
                for dummy in (False, True):
                    if dummy:
                        batch = DummyForwardBatch(0, 0, 0)
                        if mode != 'NONE':
                            batch.decode_cuda_graph_metadata = DecodeCudaGraphMetadata(
                                'full_and_piecewise', mode, False, 1, 8, 1, 8)
                    else:
                        # Use a measured geometry for each mode, including the first-chunk tail.
                        batch = real_forward(ClusterType.PREFILL if mode == 'NONE' else ClusterType.DECODE,
                                             first_tail=mode == 'PIECEWISE')
                        batch.cache_block_zeroing = KVCacheBlockZeroing((1,), 1002240)
                        batch.kv_block_table_writes = KVBlockTableWrites(((0, 'compressed', 1),), ())
                    batch._cluster_type = role
                    records = [layer(predictor, batch, index) for index in range(predictor._model_config.num_layers)]
                    costs = {name: [(i, r.op_times[name], r._dsv4_kernel_counts[name], r._dsv4_operator_gap_ms[name])
                                    for i, r in enumerate(records) if name in r.op_times] for name in OPERATORS}
                    costs['total_seconds'] = predictor._assemble_stage(records, first_layer_id=0).total_time
                    steps[f'{role.name}/{mode}/{"dummy" if dummy else "real"}'] = costs
    for name, value in [('hashes', hashes), ('coordinates', predictions), ('steps', steps)]:
        (root / f'{name}.json').write_text(json.dumps(value, sort_keys=True, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    dump(parser.parse_args().output)
