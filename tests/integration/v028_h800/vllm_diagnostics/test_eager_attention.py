"""CPU checks: fixed layouts and method/event order; fake clock values are not measurements."""
from types import SimpleNamespace

import numpy as np
import pytest

from vllm_diagnostics.eager_attention import ROWS, check_layout, operands, row_id, sample_pairs


class Tensor:
    """Two-byte NumPy storage with the torch view/introspection operations used here."""
    dtype = 'torch.bfloat16'

    def __init__(self, array, base):
        self.array, self.base = array, base
        self.shape = array.shape

    def __getitem__(self, key):
        return Tensor(self.array[key], self.base)

    def view(self, *shape):
        return Tensor(self.array.reshape(shape), self.base)

    def stride(self):
        return [s // 2 for s in self.array.strides]

    def storage_offset(self):
        return (self.array.ctypes.data - self.base.ctypes.data) // 2


def empty(shape):
    array = np.empty(shape, dtype=np.uint16)
    return Tensor(array, array)


@pytest.mark.parametrize('geometry,row', ROWS.items())
def test_serving_layout(geometry, row):
    queries, cached = geometry
    tokens = sum(queries)
    assert row_id(list(queries), list(cached)) == row
    q, k, v = operands(empty, tokens)
    for name, tensor in zip(('query', 'key', 'value', 'output'), (q, k, v, q)):
        check_layout(name, tensor, tokens, 0)
    assert v.base.shape == (tokens, 6144)
    with pytest.raises(ValueError, match='value'):
        check_layout('value', k, tokens, 0)
    with pytest.raises(ValueError, match='value'):
        check_layout('value', Tensor(v.base[:, :1024].reshape(tokens, 8, 128), v.base), tokens, 0)


@pytest.mark.parametrize('geometry', [([1], [512]), ([4095, 1], [0, 515]), ([1, 4095], [512, 0])])
def test_other_rows_rejected(geometry):
    with pytest.raises(ValueError, match='geometry'):
        row_id(*geometry)


def test_control_and_role_brackets():
    log = []
    stream = SimpleNamespace(synchronize=lambda: log.append('sync'))
    impl = SimpleNamespace(do_kv_cache_update=lambda: log.append('kv'), forward=lambda: log.append('fa'))
    original = impl.forward
    labels = iter(range(16))

    class Event:
        def __init__(self):
            self.label = next(labels)

        def record(self, target):
            assert target is stream
            log.append(self.label)

        def elapsed_time(self, end):
            assert log[-1] == 'sync' and end.label == self.label + 1
            return self.label + 0.5

    def forward():
        log.append('control' if impl.forward is original else 'observed')
        impl.do_kv_cache_update()
        impl.forward()

    samples = sample_pairs(impl, forward, stream, Event, 2)
    assert log == [*range(16), 'sync', 0, 'control', 'kv', 'fa', 1,
                   2, 'observed', 4, 'kv', 5, 6, 'fa', 7, 3,
                   10, 'observed', 12, 'kv', 13, 14, 'fa', 15, 11,
                   8, 'control', 'kv', 'fa', 9, 'sync']
    assert impl.forward is original
    assert samples == [dict(order=['control', 'observed'], control_ms=0.5, observed_ms=2.5,
                            observed_methods=['do_kv_cache_update', 'forward'], kv_write_ms=4.5, fa3_ms=6.5),
                       dict(order=['observed', 'control'], control_ms=8.5, observed_ms=10.5,
                            observed_methods=['do_kv_cache_update', 'forward'], kv_write_ms=12.5, fa3_ms=14.5)]
