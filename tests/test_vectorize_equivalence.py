"""Vectorize mode: every rewrite it prints gives what its loop gives.

Each form (`vecforms`) is run beside its loop (`vecrun`) over empty, one-element and
longer arrays, arrays of unequal length and every numeric dtype. A loop that raises on
an input does not accept it, so nothing is asked of the rewrite there. What is known
to differ is pinned at the end."""

import textwrap

import numpy as np
import pytest

from vecforms import DTYPES, FORMS, KNOWN, arguments, lengths
from vecrun import Raised, afters, both, differs, same, scan, check

from pysayme.vecexpr import BINARY, MATH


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
    threes = lambda: [np.full(40, 3, dtype=np.int8)] * 2  # pylint: disable=C3001
    assert differs(FORMS["dot"][0], threes)
    assert differs(
        """
        def f(x: np.ndarray):
            return [v ** 40 for v in x.tolist()]
        """,
        lambda: [np.arange(1, 9)],
    )


DOT = """
    def f(x: {x}, y: np.ndarray):
        acc = 0
        for i in range(len(x)):
            acc += {left} * y[i]
        return acc
    """


@pytest.mark.parametrize(
    "x, left, after",
    [
        ("np.ndarray", "x[i]", "acc += np.sum(x * y[:len(x)])"),
        ("NDArray", "x[i]", "acc += np.sum(x * y[:len(x)])"),
        ("NDArray[np.bool_]", "x[i]", "acc += np.sum(x * y[:len(x)])"),
        ("NDArray[np.generic]", "x[i]", "acc += np.sum(x * y[:len(x)])"),
        ("NDArray[float]", "x[i]", "acc += np.sum(x * y[:len(x)])"),
        ("np.ndarray[tuple[int], np.float64]", "x[i]", "acc += np.sum(x * y[:len(x)])"),
        ("NDArray[np.float64 | np.bool_]", "x[i]", "acc += np.sum(x * y[:len(x)])"),
        (
            "NDArray[np.float64] | NDArray[np.bool_]",
            "x[i]",
            "acc += np.sum(x * y[:len(x)])",
        ),
        ("np.ndarray", "(not x[i])", "acc += np.sum(np.logical_not(x) * y[:len(x)])"),
        ("np.ndarray", "(x[i] > 0)", "acc += np.sum((x > 0) * y[:len(x)])"),
        ("np.ndarray", "x[i].astype(bool)", None),
        ("np.ndarray", "bool(x[i])", "acc += np.sum(x.astype(bool) * y[:len(x)])"),
        ("NDArray[np.float64]", "x[i]", "acc += np.dot(x, y[:len(x)])"),
        ("NDArray[np.integer] | None", "x[i]", "acc += np.dot(x, y[:len(x)])"),
        ("'npt.NDArray[np.uint8]'", "x[i]", "acc += np.dot(x, y[:len(x)])"),
        (
            "np.ndarray[tuple[int], np.dtype[np.int64]]",
            "x[i]",
            "acc += np.dot(x, y[:len(x)])",
        ),
        ("NDArray[np.float64]", "-x[i].real", "acc += np.dot(-x.real, y[:len(x)])"),
        ("np.ndarray", "(x[i] + 1)", "acc += np.dot(x + 1, y[:len(x)])"),
        ("np.ndarray", "(x[i] / 3)", "acc += np.dot(x / 3, y[:len(x)])"),
        ("np.ndarray", "int(x[i])", "acc += np.dot(x.astype(int), y[:len(x)])"),
        ("np.ndarray", "i", "acc += np.dot(np.arange(len(x)), y[:len(x)])"),
        (
            "np.ndarray",
            "math.exp(x[i])",
            "acc += np.dot(np.exp(np.asarray(x, float)), y[:len(x)])",
        ),
    ],
)
def test_a_sum_of_products_is_np_dot_only_of_what_holds_no_bool(x, left, after):
    """Of two bool arrays `np.dot` is whether any product holds; the loop counts."""
    source = "from numpy.typing import NDArray\nimport numpy.typing as npt\n"
    source += textwrap.dedent(DOT).format(x=x, left=left)
    assert afters(source) == ([after] if after else [])
    annotated = "[" in x and "np.dot" in (after or "")
    for dtype in ("float64", "int8") + ("bool",) * (not annotated) if after else ():
        assert check(source, arguments("xy", dtype, (5, 7)))


@pytest.mark.parametrize(
    "made, proved",
    [
        ("np.asarray(x, float)", True),
        ("np.array(x, dtype=np.int64)", True),
        ("np.array(x, dtype='float32')", True),
        ("x.astype(np.float32)", True),
        ("np.zeros(len(x))", True),
        ("np.ones(len(x), int)", True),
        ("np.arange(len(x))", True),
        ("np.abs(x - 1)", True),
        ("np.asarray(x / 2)", True),
        ("x * 2.5", True),
        ("np.asarray(x)", False),
        ("np.asarray(x, bool)", False),
        ("np.array(x, dtype=np.bool_)", False),
        ("np.array(x, dtype=x.dtype)", False),
        ("x.astype(bool)", False),
        ("np.zeros(len(x), bool)", False),
        ("np.zeros_like(x)", False),
        ("np.full(len(x), True)", False),
        ("np.arange(2, dtype=bool)[: len(x)]", False),
        ("np.abs(x)", False),
        ("np.asarray([True] * 3)[: len(x)]", False),
        ("x * t", False),
        ("x | x", False),
        ("np.logical_not(x)", False),
    ],
)
def test_an_array_holds_no_bool_when_what_makes_it_says_so(made, proved):
    source = f"""
        def f(x: np.ndarray, y: np.ndarray, t=True):
            a = {made}
            return sum(v * w for v, w in zip(a, y))
        """
    assert afters(source) == [
        (
            "np.dot(a[:len(y)], y[:len(a)])"
            if proved
            else "np.sum(a[:len(y)] * y[:len(a)])"
        )
    ]
    ran = [
        not isinstance(both(source, make)[1], Raised) and bool(check(source, make))
        for make in (arguments("xy", d, (3, 3)) for d in ("bool", "int8", "float64"))
    ]
    assert ran[0]


@pytest.mark.parametrize(
    "rebound",
    ["a = a > 0", "a += 1", "for a in [a]: pass", "a = t"],
)
def test_a_name_bound_to_anything_else_may_hold_bools(rebound):
    assert afters(f"""
        def f(a: NDArray[np.float64], y: np.ndarray, t):
            {rebound}
            return sum(v * w for v, w in zip(a, y, strict=True))
        """) in (["np.sum(a * y)"], [])


def test_a_name_made_from_one_that_holds_no_bool_holds_none():
    source = """
        def f(x: np.ndarray, y: np.ndarray):
            a = np.asarray(x, float)
            c = a[1:] - 1
            d = {last}
            return sum(v * w for v, w in zip(c, d, strict=True))
        """
    assert afters(source.format(last="y[1:] > 0")) == ["np.dot(c, d)"]
    assert check(source.format(last="y[1:] > 0"), arguments("xy", "bool", (4, 4)))
    assert afters(source.format(last="c > 0")) == ["np.dot(c, d)"]
    assert afters(source.format(last="x > 0; c = d")) == ["np.sum(c * d)"]


def test_the_functions_math_becomes_keep_a_number_a_number():
    """`np.dot` is printed for one of these applied to what holds no bool."""
    for name, becomes in MATH.items():
        fn = getattr(np, becomes)
        for dtype in DTYPES[:-2]:
            x = np.ones(3, dtype)
            got = fn(x, np.ones(3, bool)) if name in BINARY else fn(x)
            assert got.dtype != bool, (name, dtype)


def test_np_dot_of_bool_arrays_is_not_the_loop_s_count():
    """What the rule spares the rewrite: `np.dot` of two bool arrays."""
    x = np.array([True, True, False])
    assert np.dot(x, x) is np.True_ and np.sum(x * x) == 2
    found, want, got = both(FORMS["dot"][0], lambda: [x, x])
    assert [f.target for f in found] == ["dot"] and want == got == 2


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
