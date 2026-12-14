"""Single-row inference for trained operator costs."""

from joblib import effective_n_jobs
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.utils.validation import check_is_fitted


def predict_regressor(estimator, features):
    """Avoid joblib dispatch for a single dense row in a sequential forest."""
    if (
        type(estimator) is not RandomForestRegressor
        or not isinstance(features, (pd.DataFrame, np.ndarray))
        or features.ndim != 2
        or len(features) != 1
        or getattr(estimator, "n_outputs_", None) != 1
        or estimator.verbose
        or estimator.n_jobs not in (None, 1)
        or effective_n_jobs(estimator.n_jobs) != 1
    ):
        return estimator.predict(features)

    # Match sklearn's forest validation, float32 split inputs, and ordered
    # float64 accumulation. A decision tree returns one value for this row.
    check_is_fitted(estimator)
    row = estimator._validate_X_predict(features)
    if not isinstance(row, np.ndarray):
        return estimator.predict(features)
    total = 0.0
    for tree in estimator.estimators_:
        total += tree.tree_.predict(row).item()
    return np.array([total / len(estimator.estimators_)])
