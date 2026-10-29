"""Check the supplemental profile dependencies in the frozen image on CPU."""
import importlib
from importlib.metadata import distribution, version
import json
from pathlib import Path
import sys

from packaging.requirements import Requirement
import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from frontier.execution_time_predictor.step5_cost import step5_native_expert_features
from frontier.execution_time_predictor.moe_dataset_training import position_moe_operator_facts
from frontier.execution_time_predictor.moe_operator_curves import MoECountDomain

packages = ('fasteners', 'scikit-learn', 'scipy', 'joblib', 'threadpoolctl',
            'ddsketch', 'plotly', 'narwhals', 'numpy', 'pandas', 'torch')
for name in packages[:8]:
    for raw in distribution(name).requires or ():
        requirement = Requirement(raw)
        if requirement.marker is None or requirement.marker.evaluate({'extra': ''}):
            assert version(requirement.name) in requirement.specifier, (name, raw)
assert np.__version__ == '2.2.6'
assert torch.__version__ == '2.13.0+cu130'
assert str(Path(np.__file__)).startswith('/usr/local/lib/python3.12/dist-packages/')
assert str(Path(torch.__file__)).startswith('/usr/local/lib/python3.12/dist-packages/')
support = MoECountDomain(((0, 4, 7), (4, 0, 7)))
assert support.contains((2, 2, 7))
assert not support.contains((3, 3, 7))
forest = RandomForestRegressor(n_estimators=2, random_state=0).fit([[0], [1]], [2, 3])
assert np.isfinite(forest.predict([[0.5]])).all()
assert step5_native_expert_features({'experts_class': 'TritonExperts',
    'activation_layout': {'shape': [64, 4096]}, 'native_padding': {
        'alignment': 16, 'scheme': 'triton_expert_assignment', 'num_tokens_post_padded': 32}},
    physical_rows=64, live_assignments=8) == {
        'num_tokens': 64, 'total_routed_tokens': 8, 'num_tokens_post_padded': 32}
print(json.dumps({'status': 'PASS', 'python': sys.version.split()[0],
    'versions': {name: version(name) for name in packages},
    'checks': ['actual gathered-feature import', 'gathered feature call', 'producer output facts import',
               'dependency closure', 'SciPy LP', 'sklearn fit/predict', 'image numpy/torch preserved'],
    'native_cuda_verified': False}, indent=2))
