"""Compare three operator timing predictors on the archived C6 H200 measurements."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay
from sklearn.ensemble import RandomForestRegressor

from frontier.moe_load_imbalance import (
    MOE_LOAD_IMBALANCE_FEATURES, block_size_m_for_tokens,
)

METRIC = 'time_stats.moe_grouped_gemm.'
COORD = ['num_tokens', 'active', 'total_routed_tokens']


def native(train, test):
    """Positive-work native rule: scaled affine projection and simplex interpolation."""
    train = train.sort_values(COORD)
    coords = train[COORD].to_numpy(float)
    assert not train.duplicated(COORD).any()
    labels = train.truth_us.to_numpy()
    scale = np.ptp(coords, axis=0)
    scale[scale == 0] = 1
    x = (coords - coords[0]) / scale
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    basis = vt[s > max(x.shape) * np.finfo(float).eps * s[0]]
    # Both frozen tables span at least two dimensions. No 1-D path is needed here.
    assert len(basis) >= 2
    tri = Delaunay(x @ basis.T)
    exact = dict(zip(map(tuple, coords), labels))
    for q in test[COORD].to_numpy(float):
        if tuple(q) in exact:
            yield 'exact', max(1, round(1000 * exact[tuple(q)])) / 1000
            continue
        norm = (q - coords[0]) / scale
        projected = norm @ basis.T
        if np.max(np.abs(norm - projected @ basis)) > 1e-9:
            yield 'outside_affine_support', np.nan
            continue
        i = int(tri.find_simplex(projected, tol=1e-9))
        if i < 0:
            yield 'outside_hull', np.nan
            continue
        t = tri.transform[i]
        w = t[:-1] @ (projected - t[-1])
        w = np.append(w, 1 - w.sum())
        if not np.all(np.isfinite(w) & (w >= -1e-9) & (w <= 1 + 1e-9)):
            yield 'outside_simplex', np.nan
            continue
        w = w.clip(min=0)
        us = (w / w.sum()) @ labels[tri.simplices[i]]
        yield 'interpolation', max(1, round(1000 * us)) / 1000


def forest(train, test, cols, padded=False):
    rf = RandomForestRegressor(n_estimators=250, max_depth=16, min_samples_split=2, random_state=0)
    rf.fit(train[cols], train.truth_us)
    exact = train.groupby(cols, dropna=False).truth_us.mean().to_dict()
    ranges = json.loads(train.loc[train.num_tokens.idxmax(), METRIC + 'block_size_m_ranges'])
    for (_, row), reg in zip(test.iterrows(), rf.predict(test[cols])):
        if padded:
            if row.num_tokens > ranges[-1][1]:
                yield 'unknown_block_size', np.nan
                continue
            assert block_size_m_for_tokens(ranges, row.num_tokens) == row[METRIC + 'block_size_m']
        key = tuple(row[c] for c in cols)
        yield ('exact', exact[key]) if key in exact else ('forest', reg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table')
    parser.add_argument('output', help='Per-point output CSV')
    args = parser.parse_args()
    df = pd.read_csv(args.table, float_precision='round_trip')
    assert len(df) == 902 and not df.duplicated(['num_tokens', 'load_distribution']).any()
    assert all(set(df[c]) == {v} for c, v in {
        'measurement_type': 'KERNEL_ONLY', 'profiling_precision': 'BF16',
        'num_experts_per_device': 32, 'num_experts': 128, 'router_topk': 8,
        'num_tensor_parallel_workers': 1, 'expert_parallel_size': 4,
        'hidden_dim': 4096, 'expert_hidden_dim': 1536, METRIC+'kernel_count': 4,
        METRIC+'count': 20, 'moe_grouped_gemm_backend': 'vllm_fused', 'seed': 0,
    }.items())
    assert set(df.load_distribution) == {'balanced', 'uniform'}
    df['truth_us'] = df[METRIC + 'median'] * 1000
    df['sd_us'] = df[METRIC + 'std'] * 1000
    df['active'] = (df.expert_utilization * 32).astype(int)
    assert (df.active == df.expert_utilization * 32).all() and (df.active > 0).all()
    m, a, n = df.total_routed_tokens, df.active, df.num_tokens
    assert ((m >= a) & (m <= n * np.minimum(a, 8))).all() and (df.truth_us > 0).all()
    # For a fixed number of active experts, even counts minimize the sum of squares.
    q, r = m // a, m % a
    squares = 32 * (m / 32)**2 * (1 + df.load_imbalance_cv**2)
    even = df.load_distribution == 'balanced'
    assert np.allclose(squares[even], ((a-r)*q*q + r*(q+1)**2)[even], rtol=1e-12)
    sizes = np.sort(n.unique())
    anchors = sorted(set(sizes[:-2:4]) | {sizes[-3]})
    test = df[~n.isin(anchors)].sort_values(['num_tokens', 'load_distribution'])
    models = ['native', 'frontier14', 'frontier2']
    assert (len(anchors), len(test), test.num_tokens.nunique()) == (113, 676, 338)
    tables = []
    for policy in ['balanced', 'mixed']:
        routes = {v: 'uniform' if policy == 'mixed' and i % 2 else 'balanced' for i, v in enumerate(anchors)}
        train = df[df.load_distribution == n.map(routes)].sort_values('num_tokens')
        assert len(train) == 113 and set(train.num_tokens).isdisjoint(test.num_tokens)
        out = test[['num_tokens', 'active', 'total_routed_tokens', 'load_distribution', 'truth_us', 'sd_us']].copy()
        out['policy'] = policy
        out['tail_probe'] = out.num_tokens.isin(sizes[-2:])
        predictions = [native(train, test), forest(train, test, list(MOE_LOAD_IMBALANCE_FEATURES)),
                       forest(train, test, ['total_routed_tokens', METRIC+'num_tokens_post_padded'], padded=True)]
        for name, predictions_for_model in zip(models, predictions):
            out[name+'_how'], out[name+'_us'] = zip(*predictions_for_model)
            out[name+'_ae_us'] = (out[name+'_us'] - out.truth_us).abs()
            out[name+'_ape_pct'] = 100 * out[name+'_ae_us'] / out.truth_us
        out['common'] = out[[m+'_us' for m in models]].notna().all(axis=1)
        tables.append(out)
    pd.concat(tables).to_csv(args.output, index=False)


if __name__ == '__main__':
    main()
