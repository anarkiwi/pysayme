"""Stable comparison of test parameters."""

import dataclasses
import enum
from pathlib import Path

import numpy as np
import pytest

from pysayme import fingerprint_value as key
from pysayme import trace


@dataclasses.dataclass
class Plan:
    """One configuration value."""

    size: int


class Mode(enum.IntEnum):
    """Enum distinct from its integer code."""

    FAST = 2


def test_type_and_value():
    values = [
        2,
        2.0,
        2 + 0j,
        Mode.FAST,
        Plan(2),
        Plan(3),
        [2],
        (2,),
        {2},
        frozenset({2}),
        "2",
        b"2",
        Path("2"),
        True,
        None,
        np.int32(2),
        np.array(2),
    ]
    keys = set(map(key, values))
    assert None not in keys
    assert len(keys) == len(values)


def test_dict_order_and_array_layout():
    data = np.arange(6).reshape(2, 3)
    result = key({"x": data, "y": Plan(3)})
    assert result is not None
    assert result == key({"x": np.asfortranarray(data), "y": Plan(3)})
    assert result != key({"y": Plan(3), "x": data})
    for other in (data.ravel(), data.astype(float), data + 1):
        assert result != key({"x": other, "y": Plan(3)})


def test_unkeyable():
    class Secret(list):
        """A value with no safe text representation."""

        def __repr__(self):
            return pytest.fail("must never call repr")

    cycle = []
    cycle.append(cycle)
    for value in (Secret(), [Secret()], cycle, np.array([Secret()], dtype=object)):
        assert key(value) is None


@pytest.mark.parametrize(
    ("other", "scope"),
    [("a.py::C::t[1]", "class"), ("a.py::f", "module"), ("b.py::t", "session")],
)
def test_shared_fixture(other, scope):
    call = {
        "op": "test",
        "seconds": 1.0,
        "inputs": [],
        "params": "a=1",
        "site": "test",
        "nbytes": 0,
    }
    (group,) = trace.cross_tests(
        [{**call, "scope": name} for name in ("a.py::C::t[0]", other)]
    )
    assert group["fixture_scope"] == scope


def test_function_captures_defaults_and_code():
    def factory(scale, offset=1, start=0):
        def transform(data, base=offset, *, initial=start):
            return [value * scale + base for value in data[initial:]]

        return transform

    digest = key(factory(2))
    assert digest is not None
    assert digest == key(factory(2))
    assert digest != key(factory(3))
    assert digest != key(factory(2, 3))
    assert digest != key(factory(2, start=1))
    assert key(factory(object())) is None
    assert key(lambda x: x + 1) != key(lambda x: x + 2)
