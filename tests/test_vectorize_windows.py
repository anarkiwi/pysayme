"""Vectorize mode: every slice a rewrite prints holds the elements its loop touches.

Each loop is run beside its rewrite over array lengths down to empty, for every start,
end and offset of the index, so a slice bound taken from the wrong array or the wrong
end fails here."""

import textwrap

import numpy as np
import pytest

from test_vectorize import HEAD, scan

from pysayme import Config, vectorize

# name -> (setup, loop body reading the element `{r}`, name holding the result)
WINDOWS = {
    "append": ("out = []", "out.append({r} * 2)", "out"),
    "append_more": ("out = [7.0, 8.0]", "out.append({r} * 2)", "out"),
    "store": ("out = np.full(len(x), -1.0)", "out[i] = {r} * 2", "out"),
    "positions": ("out = []", "if {r} > 0:\n    out.append(i)", "out"),
    "positions_more": ("out = [0]", "if {r} > 0:\n    out.append(i)", "out"),
    "reduce": ("acc = 0.5", "acc += {r}", "acc"),
    "running": (
        "acc = 0.5\nout = np.full(len(x), -1.0)",
        "acc += {r}\nout[i] = acc",
        "out",
    ),
    "weighted": ("out = []", "out.append({r} * i)", "out"),
}


def run_window(setup, head, body, result, arrays):
    """``(finding or None, loop result, rewrite result)`` of one loop, both run on
    `arrays` after `setup`; the rewrite result is None when nothing is found."""
    loop = f"{head}\n{textwrap.indent(body, '    ')}"
    args = ", ".join(f"{name}: np.ndarray" for name in arrays)
    block = textwrap.indent(f"{setup}\n{loop}\nreturn {result}", "    ")
    source = f"def f({args}):\n{block}\n"
    found = vectorize.scan(HEAD + source, "m.py", Config())
    assert len(found) <= 1
    ns = {}
    exec(HEAD + source, ns)  # pylint: disable=exec-used
    want = ns["f"](*(a.copy() for a in arrays.values()))
    if not found:
        return None, want, None
    scope = {"np": np, **{k: a.copy() for k, a in arrays.items()}}
    after = found[0].after.split("  #")[0]
    exec(f"{setup}\n{after}", scope)  # pylint: disable=exec-used
    return found[0], want, scope[result]


def shifted(index, off):
    return f"{index} + {off}" if off > 0 else f"{index} - {-off}" if off else index


def same(got, want):
    np.testing.assert_allclose(np.asarray(got, float), np.asarray(want, float))


@pytest.mark.parametrize("shape", WINDOWS)
@pytest.mark.parametrize("other", [False, True], ids=["bounding", "other"])
@pytest.mark.parametrize("off", [-2, -1, 0, 1, 2])
@pytest.mark.parametrize("hi", [0, 1, 2])
@pytest.mark.parametrize("lo", [0, 1, 2])
def test_offset_read_is_rewritten_to_the_elements_the_loop_reads(
    shape, other, off, hi, lo
):
    setup, body, result = WINDOWS[shape]
    start = f"{lo}, " if lo else ""
    stop = f"len(x) - {hi}" if hi else "len(x)"
    name = "y" if other else "x"
    body = body.format(r=f"{name}[{shifted('i', off)}]")
    head = f"for i in range({start}{stop}):"
    # a read below zero wraps to the far end; one past the bounding array's end raises
    legal = lo + off >= 0 and (other or off <= hi)
    rng = np.random.default_rng(lo * 100 + hi * 10 + off + 2)
    for n in (0, 1, 2, 3, 9):
        for spare in (0, 3) if other else (0,):
            arrays = {"x": rng.normal(size=n)}
            if other:
                arrays["y"] = rng.normal(size=max(n - hi + off, 0) + spare)
            try:
                found, want, got = run_window(setup, head, body, result, arrays)
            except IndexError:
                assert not legal
                continue
            assert (found is not None) == legal
            if found:
                same(got, want)


def test_array_shorter_than_the_bounding_one_is_cut_to_the_loop():
    setup = "count = len(x)\ngaps = np.diff(x)\nout = [0]"
    body = "if gaps[index - 1] >= 0.1:\n    out.append(index)"
    for n in (0, 1, 2, 29):
        arrays = {"x": np.arange(n) % 3 + np.arange(n) / 100}
        found, want, got = run_window(
            setup, "for index in range(1, count):", body, "out", arrays
        )
        assert found.idiom == "SELECT"
        assert n < 2 or want[-1] == n - 1
        same(got, want)


@pytest.mark.parametrize("other", [False, True], ids=["bounding", "other"])
@pytest.mark.parametrize("off", [-1, 0, 1])
def test_enumerate_offset_read(other, off):
    name = "y" if other else "x"
    body = f"out.append(v * {name}[{shifted('i', off)}])"
    arrays = {"x": np.arange(1.0, 9.0), "y": np.arange(3.0, 15.0)}
    args = ("out = []", "for i, v in enumerate(x):", body, "out", arrays)
    if off == 0 or (other and off > 0):
        found, want, got = run_window(*args)
        assert found is not None
        same(got, want)
    elif off < 0:
        assert run_window(*args)[0] is None
    else:
        with pytest.raises(IndexError):
            run_window(*args)


@pytest.mark.parametrize(
    "head",
    [
        "for i in range(0, len(x), 2):",
        "for i in range(-1, len(x) - 1):",
        "for i, v in enumerate(x, 1):",
        "for i in range(len(x) - 1, 0, -1):",
    ],
)
def test_stepped_and_shifted_iteration_stays_quiet(head):
    arrays = {"x": np.arange(8.0)}
    found, _, _ = run_window(
        "out = []", head, "out.append(x[i - 1] * 2)", "out", arrays
    )
    assert found is None


@pytest.mark.parametrize(
    "body",
    ["x[i] = x[i - 1] * 2 + 1", "x[i] = x[i] + x[0]", "x[i] = x[i - 2] - x[i]"],
)
def test_store_read_back_by_a_later_iteration_stays_quiet(body):
    arrays = {"x": np.arange(1.0, 9.0)}
    found, _, _ = run_window("pass", "for i in range(2, len(x)):", body, "x", arrays)
    assert found is None


@pytest.mark.parametrize("body", ["x[i] = x[i + 1] - x[i]", "x[i] = x[i] * y[i - 1]"])
def test_store_reading_only_what_is_not_yet_stored(body):
    arrays = {"x": np.arange(1.0, 9.0), "y": np.arange(2.0, 12.0)}
    found, want, got = run_window(
        "pass", "for i in range(1, len(x) - 1):", body, "x", arrays
    )
    assert found is not None
    same(got, want)


@pytest.mark.parametrize("hi", [0, 1])
@pytest.mark.parametrize("lo", [1, 2])
def test_recurrence_stores_only_the_elements_the_loop_writes(hi, lo):
    stop = f"len(x) - {hi}" if hi else "len(x)"
    for n in (4, 9):
        arrays = {"x": np.arange(1.0, n + 1)}
        found, want, got = run_window(
            "out = np.full(len(x), 3.0)",
            f"for i in range({lo}, {stop}):",
            "out[i] = out[i - 1] + x[i]",
            "out",
            arrays,
        )
        assert (found.idiom, found.target) == ("SCAN", "cumsum")
        same(got, want)


@pytest.mark.parametrize("bound", ["m.shape[0]", "n"])
@pytest.mark.parametrize("off", [-2, -1, 0, 1])
@pytest.mark.parametrize("hi", [0, 1])
@pytest.mark.parametrize("lo", ["0", "1", "2", "a"])
def test_nest_offset_read(bound, off, hi, lo):
    stop = f"{bound} - {hi}" if hi else bound
    source = f"""
        def f(m: np.ndarray, n, a):
            out = np.full(m.shape, -1.0)
            for i in range({lo}, {stop}):
                for j in range(m.shape[1]):
                    out[i, j] = m[{shifted("i", off)}, j] * 2
            return out
        """
    found = scan(source)
    literal = int(lo) if lo.isdigit() else None
    legal = (off >= 0 if literal is None else literal + off >= 0) and (
        bound == "n" or off <= hi
    )
    assert bool(found) == legal
    if not legal:
        return
    ns = {}
    exec(HEAD + textwrap.dedent(source), ns)  # pylint: disable=exec-used
    for rows in (0, 1, 2, 3, 7):
        m = np.random.default_rng(rows).normal(size=(rows + 3, 4))
        n = rows if bound == "n" else None
        start = literal if literal is not None else 1
        want = ns["f"](m, n, start)
        scope = {"np": np, "m": m, "n": n, "a": start, "out": np.full(m.shape, -1.0)}
        exec(found[0].after.split("  #")[0], scope)  # pylint: disable=exec-used
        same(scope["out"], want)
