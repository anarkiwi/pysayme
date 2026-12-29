"""Exercise lazy scalar reuse and Python dispatch at the guard boundary."""

import math
import operator

import pytest

from tools.lab.guarded import Specialization


def test_input_identity_and_replacement():
    calls = []

    def difference(left, right):
        calls.append((left, right))
        return left - right

    large = 2**2048 + 1
    equal = int.from_bytes(large.to_bytes(257))
    assert equal == large and equal is not large
    compute = Specialization(difference, (int, int))
    for left, right in ((large, 3), (large, 3), (large, 4), (equal, 4), (large, 3)):
        assert compute(left, right) == left - right
    assert calls == [(large, 3), (large, 4), (equal, 4), (large, 3)]
    assert (compute.hits, compute.misses, compute.fallbacks) == (1, 4, 0)


def test_signed_zero():
    compute = Specialization(operator.neg, (float,))
    positive, negative = 0.0, -0.0
    for value in (positive, negative, negative, positive):
        assert math.copysign(1, compute(value)) == math.copysign(1, -value)
    assert (compute.hits, compute.misses) == (1, 3)


@pytest.mark.parametrize("expected,other", [(bool, int), (int, bool)])
def test_boolean_dispatch(expected, other):
    compute = Specialization(operator.and_, (expected, expected))
    for kind in (expected, expected, other, other):
        result = compute(kind(1), kind(0))
        assert result == 0 and result.__class__ is kind
    assert (compute.hits, compute.misses, compute.fallbacks) == (1, 1, 2)


def test_reflected_dispatch():
    events = []

    class Offset(int):
        """Reflected addition with an observable per-call side effect."""

        def __radd__(self, left):
            events.append(left)
            return int(self) + left + len(events)

    compute = Specialization(operator.add, (int, int))
    assert compute(3, 5) == 8
    offset = Offset(5)
    assert compute(3, offset) == 9
    assert compute(3, offset) == 10
    assert events == [3, 3]
    assert compute.fallbacks == 2


def test_exception_timing():
    divisors = []

    def reciprocal(value):
        divisors.append(value)
        return 1 / value

    compute = Specialization(reciprocal, (complex,))
    assert not divisors
    assert compute(1j) == -1j
    for _ in range(2):
        with pytest.raises(ZeroDivisionError):
            compute(0j)
    assert divisors == [1j, 0j, 0j]
    assert compute(2j) == -0.5j
