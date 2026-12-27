"""Vectorize mode: every rewrite it prints gives what its loop gives.

Each form (`vecforms`) is run beside its loop (`vecrun`) over empty, one-element and
longer arrays, arrays of unequal length and every numeric dtype. A loop that raises on
an input does not accept it, so nothing is asked of the rewrite there. What is known
to differ is pinned at the end."""

import numpy as np
import pytest

from vecforms import DTYPES, FORMS, KNOWN, arguments, lengths
from vecrun import Raised, both, differs, same, scan, check


def refuses(source, kinds, dtype):
    """Whether the loop of `source` raises a TypeError on arrays of `dtype` it has
    elements of to work on: an operator the dtype does not have."""
    want = both(source, arguments(kinds, dtype, (6,) * len(kinds)))[1]
    return isinstance(want, Raised) and isinstance(want.error, TypeError)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", FORMS)
def test_rewrite_equals_its_loop(name, dtype):
    source, kinds = FORMS[name]
    assert scan(source), "the form is not found, so nothing was compared"
    if dtype in KNOWN.get(name, ()):
        return
    for sizes in lengths(kinds):
        for seed in (0, 1):
            found, want, got = both(source, arguments(kinds, dtype, sizes, seed))
            if isinstance(want, Raised):
                continue
            assert found, sizes
            if isinstance(got, Raised) and isinstance(got.error, TypeError):
                # an empty loop never applies the operator the rewrite applies to
                # an empty array
                assert refuses(source, kinds, dtype), (sizes, got)
                continue
            try:
                same(got, want)
            except AssertionError as error:
                raise AssertionError(
                    f"{sizes} seed {seed}: {[f.after for f in found]}\n{error}"
                ) from error


#: forms whose loop raises on an empty array, or needs arrays of unequal length
SIZES = {
    "extremes_of_a_comprehension": {1, 6},
    "builtin_extremes": {1, 6},
    "zip_strict": {2, 3},
}


@pytest.mark.parametrize("name", FORMS)
def test_every_form_runs_on_some_input(name):
    source, kinds = FORMS[name]
    ran = [
        (dtype, sizes)
        for dtype in DTYPES
        for sizes in lengths(kinds)
        if not isinstance(both(source, arguments(kinds, dtype, sizes))[1], Raised)
    ]
    assert {n for _, sizes in ran for n in sizes} >= SIZES.get(name, {0, 1, 6})
    assert len({dtype for dtype, _ in ran}) >= 2 or name in ("real_imag", "cmath")


# -- what is known not to match, and why ----------------------------------------------
def test_known_integer_width_differs_from_the_loop():
    """A Python int in the loop (an accumulator's seed, the index, an element of
    ``tolist()``) takes the element's width or has none; numpy's reductions widen to
    64 bits and `arange` is 64 bits wide."""
    big = lambda: [np.full(4, 100, dtype=np.int8)]  # pylint: disable=C3001
    assert differs(FORMS["product"][0], big)
    assert differs(FORMS["index_as_value"][0], big)
    assert differs(
        """
        def f(x: np.ndarray):
            return [v ** 40 for v in x.tolist()]
        """,
        lambda: [np.arange(1, 9)],
    )


def test_known_dot_of_bool_arrays_differs_from_the_loop():
    assert differs(FORMS["dot"][0], lambda: [np.ones(3, bool), np.ones(3, bool)])


def test_known_recurrence_into_a_narrower_output_differs_from_the_loop():
    source = """
        def f(x: np.ndarray):
            out = np.zeros(len(x), dtype=int)
            for i in range(1, len(x)):
                out[i] = out[i - 1] + x[i]
            return out
        """
    assert differs(source, lambda: [np.full(5, 0.6)])


def test_known_aliased_parameters_differ_from_the_loop():
    def alias():
        x = np.arange(1.0, 8.0)
        return [x, x]

    assert differs(FORMS["map_store_into_a_parameter"][0], alias)


def test_known_operator_the_dtype_lacks_raises_on_an_empty_array():
    _, want, got = both(FORMS["stencil"][0], lambda: [np.zeros(0, bool)])
    assert want == ([], 0) and isinstance(got.error, TypeError)


def test_known_two_dimensional_array_differs_from_the_loop():
    assert differs(FORMS["sum"][0], lambda: [np.ones((3, 2)), 0.0])


def test_known_extreme_of_an_array_with_a_nan_differs_from_the_loop():
    """`max` and `min` keep what they hold against a NaN; numpy's return the NaN."""
    nan = lambda: [np.array([1.0, np.nan, 0.5])]  # pylint: disable=C3001
    assert differs(FORMS["builtin_extremes"][0], nan)
    assert differs(FORMS["extremes_of_a_comprehension"][0], nan)
    assert differs(FORMS["builtin_reducers"][0], nan)


def test_known_name_of_no_kind_is_taken_to_be_one_value():
    source = """
        def f(x: np.ndarray, w):
            return [v * w for v in x]
        """
    assert check(source, lambda: [np.arange(3.0), 2.5])
    assert differs(source, lambda: [np.arange(3.0), np.arange(2.0)])
