"""Trace keys for NumPy functions and their bound arguments."""

from functools import partial

import numpy as np

from pysayme import trace as tr

# pylint: disable=protected-access


def test_numpy_callable_names():
    assert tr._numpy_callable(np.sum) == "numpy.sum"
    assert tr._numpy_callable(np.sqrt) == "numpy.sqrt"
    assert tr._numpy_callable(np.add.reduce) == "numpy.add.reduce"
    assert tr._numpy_callable(np.linalg.solve) == "numpy.linalg.solve"


def test_unknown_state_is_not_named():
    def custom(value):
        return value

    custom.__module__ = "numpy"
    custom.__name__ = "sum"
    unknown = np.frompyfunc(custom, 1, 1)
    assert tr._numpy_callable(custom) is None
    assert tr._numpy_callable(unknown) is None
    assert tr._numpy_callable(unknown.reduce) is None
    assert tr._numpy_callable(partial(np.sum, axis=0)) is None
    assert tr._numpy_callable(np.arange(3).sum) is None


def _key(value):
    scalars, arrays = [], []
    tr._walk(value, "op", scalars, arrays)
    return scalars, arrays


def test_ufunc_methods_and_partial_state():
    assert _key(np.add.reduce) == _key(np.add.reduce)
    assert _key(np.add.reduce) != _key(np.multiply.reduce)
    assert _key(np.add.reduce) != _key(np.add.accumulate)
    numbers = np.arange(4, dtype=np.float32)
    key = _key(partial(np.sum, numbers))
    assert key == _key(partial(np.sum, numbers.copy()))
    assert key != _key(partial(np.sum, numbers[::-1]))
    assert key != _key(partial(np.sum, numbers, axis=0))
    assert key != _key(partial(np.mean, numbers))
