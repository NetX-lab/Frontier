import numpy as np
import pytest

from fused_allreduce_norm import OP, arguments, operands, trace_signature


@pytest.mark.parametrize('tp,max_tokens', [(2, 4096), (4, 512)])
@pytest.mark.parametrize('explicit', [True, False])
def test_native_arguments_and_reference(tp, max_tokens, explicit):
    ranks = [operands(tp, rank, explicit) for rank in range(tp)]
    x, residual, gamma = ranks[0][0]
    out = np.empty_like(x) if explicit else None
    args = arguments(tp, x, residual, gamma, out)
    assert all(a is b for a, b in zip(args[:3], (x, residual, gamma)))
    assert args[3:9] == (1e-6, tp, True, True, max_tokens, 1)
    assert args[9] is out and args[10:] == (None, None, None, 0.0)
    assert x.shape == residual.shape == (512, 2048) and gamma.shape == (2048,)
    assert not np.array_equal(x, ranks[1][0][0])
    assert bool(residual.any()) != explicit
    combined = np.stack([inputs[0] for inputs, _ in ranks]).astype(np.float64).sum(axis=0) + residual
    norm = combined * gamma / np.sqrt(np.mean(combined**2, axis=-1)[:, None] + 1e-6)
    for _, (expected_sum, expected_norm) in ranks:
        np.testing.assert_array_equal(expected_sum, combined)
        np.testing.assert_allclose(expected_norm, norm, rtol=3e-7)


def event(category, name, ts, dur, **args):
    return dict(cat=category, name=name, ts=ts, dur=dur, pid=1, tid=2, args=args)


def test_trace_keeps_launch_order_duplicates_and_unknown_kernels():
    fields = {'Input Dims': [], 'Input Strides': [], 'Input type': [], 'Concrete Inputs': []}
    events = [event('cpu_op', OP, 0, 10, **fields)]
    for correlation, name in enumerate(('twoShot', 'unclassified', 'unclassified'), 1):
        events.extend([event('cuda_driver', 'cuLaunchKernelEx', correlation, 1, correlation=correlation),
                       event('kernel', name, 20-correlation, 1, correlation=correlation)])
    signature = trace_signature(events[::-1])
    assert signature == {'operator': OP, 'operator_args': fields,
                         'correlated_kernels': ['twoShot', 'unclassified', 'unclassified']}
    with pytest.raises(ValueError, match='Incomplete'):
        trace_signature(events[:-1])
    with pytest.raises(ValueError, match='outside'):
        trace_signature(events + [event('kernel', 'unowned', 99, 1, correlation=999)])
