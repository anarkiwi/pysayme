"""Vectorize mode: what each rewrite must hold to, one rule at a time.

A ``zip`` stops with its shortest operand, a loop leaves its accumulator behind, an
output may be one of the inputs, a list is not an array, and an expression numpy reads
otherwise stays silent. Each loop is run beside its rewrite (`vecrun`)."""

import numpy as np
import pytest

from vecforms import arguments
from vecrun import Raised, afters, both, check, floats, scan


# -- zip stops with its shortest operand ----------------------------------------------
@pytest.mark.parametrize(
    "operands, after",
    [
        ("x, y", "x[:len(y)] * y[:len(x)]"),
        ("x, y[1:]", "x[:max(len(y) - 1, 0)] * y[1:len(x) + 1]"),
        ("x, x[1:]", "x[:-1] * x[1:]"),
        ("x[:-1], x[1:]", "x[:-1] * x[1:]"),
        ("x[2:], x", "x[2:] * x[:-2]"),
        ("x, x", "x * x"),
        ("x, y, strict=True", "x * y"),
        ("x, y[1:], strict=True", "x * y[1:]"),
        ("x, y, strict=False", "x[:len(y)] * y[:len(x)]"),
        ("x[::2], y", "x[::2][:len(y)] * y[:len(x[::2])]"),
        ("x[1:5], x", "x[1:5][:len(x)] * x[:len(x[1:5])]"),
        ("x[-3:], x", "x[-3:][:len(x)] * x[:len(x[-3:])]"),
    ],
)
def test_zip_is_cut_to_its_shortest_operand(operands, after):
    source = f"""
        def f(x: np.ndarray, y: np.ndarray):
            return [a * b for a, b in zip({operands})]
        """
    assert afters(source) == [after]
    for sizes in (
        (0, 0),
        (1, 1),
        (4, 4),
        (0, 3),
        (3, 0),
        (2, 6),
        (6, 2),
        (5, 6),
        (6, 5),
    ):
        check(source, floats(*sizes))


def test_zip_of_three_names_the_other_two_lengths():
    source = """
        def f(x: np.ndarray, y: np.ndarray, z: np.ndarray):
            out = []
            for a, b, c in zip(x, y, z):
                out.append(a + b * c)
            return out
        """
    assert afters(source) == [
        "out.extend(x[:min(len(y), len(z))] + "
        "y[:min(len(x), len(z))] * z[:min(len(x), len(y))])"
    ]


def test_strict_zip_raises_as_the_loop_does_on_unequal_lengths():
    source = """
        def f(x: np.ndarray, y: np.ndarray):
            return [a * b for a, b in zip(x, y, strict=True)]
        """
    for sizes in ((3, 5), (5, 3), (0, 2)):
        _, want, got = both(source, floats(*sizes))
        assert isinstance(want, Raised) and isinstance(got, Raised)


@pytest.mark.parametrize("operands", ["x, y, strict=flag", "x, y, fill=0", "x, *rest"])
def test_zip_that_is_not_understood_stays_quiet(operands):
    assert not scan(f"""
        def f(x: np.ndarray, y: np.ndarray, flag, rest):
            return [a * b for a, b in zip({operands})]
        """)


# -- what a loop leaves behind --------------------------------------------------------
SCAN_HEAD = """
        def f(x: np.ndarray, t):
            acc = t
            out = [0.25]
"""
SCAN_LOOP = """
            for v in x:
                acc {op}= v
                out.append(acc)
"""


@pytest.mark.parametrize("op, total", [("+", "np.sum(x)"), ("*", "np.prod(x)")])
@pytest.mark.parametrize(
    "tail, live",
    [
        ("return out", False),
        ("return out, acc", True),
        ("out.append(acc * 2)\n            return out", True),
        ("acc = 0\n            return out, acc", False),
        ("return out, (lambda: acc)", True),
        (
            "def peek():\n                return acc\n            return out, peek()",
            True,
        ),
        ("def other(acc):\n                return acc\n            return out", False),
    ],
)
def test_scan_leaves_the_accumulator_the_loop_does(op, total, tail, live):
    source = SCAN_HEAD + SCAN_LOOP.format(op=op) + f"            {tail}\n"
    (after,) = afters(source)
    scan_form = f"out.extend(acc {op} np.cum{'sum' if op == '+' else 'prod'}(x))"
    assert after == scan_form + (f"; acc {op}= {total}" if live else "")
    if "lambda" not in tail:
        for n in (0, 1, 2, 9):
            assert check(source, lambda n=n: [*floats(n)(), 1.5])


@pytest.mark.parametrize(
    "source",
    [
        # carried into the next pass of an enclosing loop
        """
        def f(x: np.ndarray, t):
            acc, out = t, []
            for _ in range(3):
                for v in x:
                    acc += v
                    out.append(acc)
            return out
        """,
        # a name of the enclosing function
        """
        def f(x: np.ndarray, t):
            acc, out = t, []
            def run(x: np.ndarray):
                nonlocal acc
                for v in x:
                    acc += v
                    out.append(acc)
            run(x)
            return out, acc
        """,
        # a module's name, which any importer reads
        """
        acc, out = 1.5, []
        x = np.arange(100.0)
        for v in x:
            acc += v
            out.append(acc)

        def f(x, t):
            return out, acc
        """,
    ],
)
def test_scan_accumulator_that_may_be_read_is_assigned(source):
    (after,) = afters(source)
    assert after == "out.extend(acc + np.cumsum(x)); acc += np.sum(x)"
    for n in (0, 1, 7):
        check(source, lambda n=n: [*floats(n)(), 1.5])


def test_stored_scan_of_its_own_output_needs_a_dead_accumulator():
    source = """
        def f(x: np.ndarray, t):
            acc = t
            for i in range(len(x)):
                acc += x[i]
                x[i] = acc
            return x{rest}
        """
    assert afters(source.format(rest="")) == ["x[:] = acc + np.cumsum(x)"]
    for n in (0, 1, 7):
        check(source.format(rest=""), lambda n=n: [*floats(n)(), 1.5])
    assert not scan(source.format(rest=", acc"))


def test_scan_that_reads_its_accumulator_stays_quiet():
    assert not scan("""
        def f(x: np.ndarray):
            acc, out = 1.0, []
            for v in x:
                acc += v * acc
                out.append(acc)
            return out
        """)


@pytest.mark.parametrize("tail", ["return out, i", "print(i)\n            return out"])
def test_loop_variable_read_after_the_loop_stays_quiet(tail):
    source = """
        def f(x: np.ndarray):
            out = []
            for i in range(len(x)):
                out.append(x[i] * 2)
            {tail}
        """
    assert not scan(source.format(tail=tail))
    assert scan(source.format(tail="return out"))
    assert scan(source.format(tail="i = 0\n            return out, i"))


def test_loop_variable_read_around_an_enclosing_loop_stays_quiet():
    source = """
        def f(x: np.ndarray, m: np.ndarray):
            out, v = [], 0.0
            for _ in range(3):
                {before}
                for v in x:
                    out.append(v * 2)
            return out
        """
    assert not scan(source.format(before="out.append(v)"))
    assert scan(source.format(before="out.append(1.0)"))


def test_nest_variable_or_accumulator_read_after_the_nest_stays_quiet():
    source = """
        def f(x: np.ndarray, y: np.ndarray):
            out = np.zeros(len(x))
            for i in range(len(x)):
                acc = 0.0
                for j in range(len(y)):
                    acc += x[i] - y[j]
                out[i] = acc
            return out{rest}
        """
    assert "np.sum(" in afters(source.format(rest=""))[0]
    for rest in (", acc", ", i", ", j"):
        assert "np.sum(" not in "".join(afters(source.format(rest=rest)))


# -- an output that is one of the inputs ----------------------------------------------
STORE = """
        def f(x: np.ndarray):
            {made}
            for i in range(1, len(x)):
                o[i] = x[i - 1] * 2
            return o
        """


@pytest.mark.parametrize(
    "made, found",
    [
        ("o = np.zeros(len(x))", True),
        ("o = np.empty_like(x)", True),
        ("o = x.copy()", True),
        ("o = x * 0", True),
        ("o = np.array(x)", True),
        ("o = [0.0] * len(x)", True),
        ("o = x", False),
        ("o = x[:]", False),
        ("o = np.asarray(x)", False),
        ("o = np.array(x, copy=False)", False),
        ("o = x.reshape(-1)", False),
        ("o = np.zeros(len(x))\n            o = x", False),
    ],
)
def test_store_into_what_may_be_a_view_of_a_read_array_stays_quiet(made, found):
    source = STORE.format(made=made)
    assert bool(scan(source)) == found
    for n in (0, 1, 2, 7):
        check(source, floats(n))


def test_store_into_a_view_made_from_another_parameter_stays_quiet():
    assert not scan("""
        def f(x: np.ndarray, y: np.ndarray):
            o = y[1:]
            for i in range(len(o)):
                o[i] = x[i] * 2
            return o
        """)


def test_read_of_an_array_made_here_cannot_see_a_parameter_stored_into():
    source = """
        def f(x: np.ndarray, o: np.ndarray):
            y = x * 2
            for i in range(1, len(x)):
                o[i] = y[i - 1] + 1
            return o
        """
    assert scan(source)

    def alias():
        x = np.arange(1.0, 8.0)
        return [x, x]

    assert check(source, alias)


@pytest.mark.parametrize(
    "made",
    ["counts = {}", "counts = dict()", "counts = np.zeros(len(x)).tolist() or {}", ""],
)
def test_store_into_what_may_not_be_a_sequence_stays_quiet(made):
    assert not scan(f"""
        def f(x: np.ndarray, counts):
            {made}
            for i in range(len(x)):
                counts[i] = x[i] * 2
            return counts
        """)


NEST_STORE = """
        def f(m: np.ndarray):
            {made}
            for i in range(1, m.shape[0]):
                for j in range(m.shape[1]):
                    o[i, j] = {value}
            return o
        """


@pytest.mark.parametrize(
    "made, value, found",
    [
        ("o = np.zeros(m.shape)", "m[i - 1, j] + m[i, j]", True),
        ("o = m", "o[i, j] * 2 + i", True),
        ("o = m", "m[i, j] * 2 + i", False),
        ("o = m", "o[i - 1, j] + 1", False),
        ("o = m.copy()", "o[i - 1, j] + m[i, j]", False),
        ("o = m.copy()", "o[i, j - 1] + m[i, j]", False),
        ("o = m.copy()", "o[i, 0] + m[i, j]", False),
        ("o = m.T", "m[i - 1, j] + 1", False),
        ("o = [[0.0] * m.shape[1] for _ in m]", "m[i, j] * 2", False),
    ],
)
def test_nest_reads_of_its_own_output(made, value, found):
    source = NEST_STORE.format(made=made, value=value)
    assert bool(scan(source)) == found
    for rows in (0, 1, 2, 5):
        check(source, lambda rows=rows: [np.arange(rows * 3.0).reshape(rows, 3)])


# -- lists where an array is expected -------------------------------------------------
def test_array_like_parameter_is_not_known_to_be_an_array():
    source = """
        from numpy.typing import ArrayLike

        def f(x: ArrayLike):
            {first}
            return [v * 2 for v in x], sum(v * v for v in x)
        """
    assert not scan(source.format(first="pass"))
    converted = source.format(first="x = np.asarray(x)")
    assert len(scan(converted)) == 2
    for given in ([], [3], [1, 2, 3], (0.5, 1.5), np.arange(4.0)):
        assert check(converted, lambda given=given: [given])


@pytest.mark.parametrize("made", ["x.tolist()", "list(x)", "sorted(x)", "tuple(x)"])
def test_list_made_from_an_array_is_made_an_array_again(made):
    source = f"""
        def f(x: np.ndarray, y: np.ndarray):
            xs = {made}
            out = []
            for v in xs:
                out.append(v * 2)
            return out, [a + b for a, b in zip(xs, y)], sum(v * v for v in xs)
        """
    assert set(afters(source)) - {"np.sort(x)"} == {
        "np.asarray(xs)[:len(y)] + y[:len(xs)]",
        "np.sum(np.asarray(xs) * np.asarray(xs))",
        "out.extend(np.asarray(xs) * 2)",
    }
    for sizes in ((0, 0), (1, 3), (5, 2)):
        check(source, floats(*sizes))


# -- what bounds the loop -------------------------------------------------------------
@pytest.mark.parametrize(
    "setup, found",
    [
        ("n = len(x)", True),
        ("n = x.size", True),
        ("n = len(x)\n            n = 3", False),
        ("n = len(x)\n            n -= 1", False),
        ("n = len(x)\n            x = np.concatenate([x, x])", False),
        ("n = len(x)\n            x.resize(2 * n, refcheck=False)", False),
        ("for n in (len(x),):\n                pass", False),
        ("global n\n            n = len(x)", False),
    ],
)
def test_length_held_in_a_name_bounds_the_loop_only_while_it_is_the_length(
    setup, found
):
    source = f"""
        def f(x: np.ndarray, y: np.ndarray):
            {setup}
            return [x[i] * y[i] for i in range(n)]
        """
    assert bool(scan(source)) == found
    for sizes in ((0, 0), (1, 1), (4, 9)):
        check(source, floats(*sizes))


def test_length_of_an_array_bound_in_a_loop_is_not_trusted():
    assert not scan("""
        def f(chunks):
            out = []
            for c in chunks:
                x = np.asarray(c)
                n = len(x)
                x = x[::2]
                for i in range(n):
                    out.append(x[i] * 2)
            return out
        """)


@pytest.mark.parametrize(
    "head", ["for i, v in enumerate(x, start=1):", "for i, v in enumerate(x, 1):"]
)
def test_enumerate_from_a_start_stays_quiet(head):
    assert not scan(f"""
        def f(x: np.ndarray):
            out = []
            {head}
                out.append(v * i)
            return out
        """)


# -- expressions ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "body",
    [
        "math.log(v, 2)",
        "math.hypot(v, v, v)",
        "math.atan2(v)",
        "cmath.log(v, 2)",
        "v and w",
        "v or 1.0",
        "(v > 0) and w",
        "v * x[idx]",
        "x[1:3] * v",
        "np.sqrt(v, out=None)",
    ],
)
def test_expression_numpy_would_take_otherwise_stays_quiet(body):
    assert not scan(f"""
        def f(x: np.ndarray, w, idx: np.ndarray):
            return [{body} for v in x]
        """)


@pytest.mark.parametrize(
    "body, after",
    [
        ("math.sin(v) * math.sin(t)", "np.sin(np.asarray(x, float)) * math.sin(t)"),
        ("math.atan2(v, t)", "np.arctan2(np.asarray(x, float), float(t))"),
        ("math.pow(v, 2)", "np.float_power(np.asarray(x, float), 2)"),
        ("math.floor(v)", "np.floor(np.asarray(x, float)).astype(int)"),
        ("cmath.sqrt(v)", "np.sqrt(np.asarray(x, complex))"),
        ("cmath.phase(v)", "np.angle(np.asarray(x, complex))"),
        ("max(v, t)", "np.where(t > x, t, x)"),
        ("min(t, v)", "np.where(x < t, x, t)"),
        ("not v > t", "np.logical_not(x > t)"),
        ("float(t) * int(v)", "float(t) * x.astype(int)"),
    ],
)
def test_expression_forms(body, after):
    source = f"""
        def f(x: np.ndarray, t):
            return np.array([{body} for v in x])
        """
    assert afters(source) == [after]
    for dtype in ("float64", "int8", "float32"):
        for n in (0, 1, 6):
            assert check(source, arguments("xt", dtype, (n,)))


def test_min_and_max_of_two_keep_the_first_argument_against_a_nan():
    source = """
        def f(x: np.ndarray):
            return [max(0.0, v) + min(v, 1.0) * 2 + max(v, -1.0) * 4 for v in x]
        """
    assert check(source, lambda: [np.array([np.nan, -2.0, 0.5, np.nan, 3.0])])


@pytest.mark.parametrize(
    "guard, body, after",
    [
        ("v > t", "acc += 1", "acc += np.count_nonzero(x > t)"),
        ("v > t", "acc += 2", "acc += 2 * np.count_nonzero(x > t)"),
        ("v > t", "acc += t", "acc += t * np.count_nonzero(x > t)"),
        ("v", "acc += v", "acc += np.sum(x[x != 0])"),
        ("v > t", "acc += v * t", "acc += np.sum((x * t)[x > t])"),
        ("not v", "acc += 1", "acc += np.count_nonzero(np.logical_not(x))"),
    ],
)
def test_guarded_accumulation(guard, body, after):
    source = f"""
        def f(x: np.ndarray, t):
            acc = 0.5
            for v in x:
                if {guard}:
                    {body}
            return acc
        """
    assert afters(source) == [after]
    for dtype in ("float64", "int64", "bool"):
        for n in (0, 1, 6):
            assert check(source, arguments("xt", dtype, (n,)))


@pytest.mark.parametrize("body", ["out.append(1)", "out.append(t)"])
@pytest.mark.parametrize("guard", ["v > 0", "t"])
def test_guard_or_value_that_does_not_vary_stays_quiet(guard, body):
    assert not scan(f"""
        def f(x: np.ndarray, t):
            out = []
            for v in x:
                if {guard}:
                    {body}
            return out
        """)
    assert not scan(f"""
        def f(x: np.ndarray, t):
            return [{body[11:-1]} for v in x if {guard}]
        """)


def test_sum_of_a_scaled_array_is_not_a_dot_product():
    assert afters("""
        def f(x: np.ndarray, k):
            acc = 0.0
            for v in x:
                acc += k * v
            return acc + sum(v * 2.0 for v in x)
        """) == ["np.sum(x * 2.0)", "acc += np.sum(k * x)"]


def test_and_reduction_of_no_elements_leaves_the_accumulator():
    source = """
        def f(x: np.ndarray):
            acc = 6
            for v in x:
                acc &= v
            return acc
        """
    assert afters(source) == ["if len(x): acc &= np.bitwise_and.reduce(x)"]
    for dtype in ("bool", "int8", "int64"):
        for n in (0, 1, 5):
            assert check(source, arguments("x", dtype, (n,)))


@pytest.mark.parametrize(
    "compare", ["{x} > best", "{x} >= best", "best > {x}", "best >= {x}"]
)
@pytest.mark.parametrize("position", [True, False])
@pytest.mark.parametrize("lo", [0, 2])
def test_running_extreme_matches_the_loop_on_ties_nans_and_a_high_start(
    compare, position, lo
):
    source = f"""
        def f(x: np.ndarray, best):
            at = -7
            for i in range({lo}, len(x)):
                if {compare.format(x="x[i]")}:
                    best = x[i]{"; at = i" if position else ""}
            return best, at
        """
    assert [f.idiom for f in scan(source)] == ["ARGEXT"]
    nan = np.nan
    for xs in (
        [],
        [1.0],
        [1.0, 3.0, 3.0, 2.0],
        [3.0, 1.0, 3.0, 1.0, 1.0],
        [nan, 2.0, nan, 2.0, 0.0],
        [nan, nan, nan],
        [0.0, 0.0, 0.0, 0.0],
    ):
        for best in (-9.0, 0.0, 2.0, 3.0, 9.0, nan):
            assert check(source, lambda xs=xs, best=best: [np.array(xs), best])


# -- nests ----------------------------------------------------------------------------
def test_nest_axis_the_value_does_not_vary_along_is_not_summed_or_appended():
    head = """
        def f(x: np.ndarray, n):
            out = {out}
            for k in range(len(x)):
                acc = 0.0
                for j in range(n):
                    acc += {value}
                {store}
            return out
        """
    stored = {"out": "np.zeros(len(x))", "store": "out[k] = acc"}
    appended = {"out": "[]", "store": "out.append(acc)"}
    assert not scan(head.format(value="x[k]", **stored))
    assert not [
        f for f in scan(head.format(value="j * 2.0", **appended)) if "extend" in f.after
    ]
    for form in (stored, appended):
        source = head.format(value="x[k] * j", **form)
        assert scan(source)
        for n in (-2, 0, 1, 5):
            check(source, lambda n=n: [np.arange(1.0, 5.0), n])
    source = head.format(value="j * 2.0", **stored)
    assert scan(source)
    for n in (0, 4):
        check(source, lambda n=n: [np.arange(1.0, 5.0), n])
