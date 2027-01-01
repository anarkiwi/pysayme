"""The tracer (`pysayme.trace`): repeats on identical bytes are found; what it cannot key, what it
should not count and what must not break the traced code are not."""

# One file for one module, so that its fixtures are shared.
# pylint: disable=too-many-lines

import abc
import collections
import dataclasses
import datetime
import functools
import importlib.abc
import importlib.machinery
import importlib.util
import json
import logging
import runpy
import os
import sys
import threading
import time
import types
import typing
import warnings
from pathlib import Path

import numpy as np
import pytest

from conftest import launch
from pysayme import Config
from pysayme import trace as tr

CHILD = Path(tr.__file__).resolve().parent / "_child"

pytest_plugins = ["pytester"]

SETTINGS = (
    "PURE",
    "PRIMITIVES",
    "FORWARDERS",
    "IGNORE",
    "OUTPUT",
    "CHILDREN",
    "NO_JIT",
    "BASE",
    "CHILD_OUTPUT",
)


@pytest.fixture(name="fresh", autouse=True)
def fixture_fresh(monkeypatch, tmp_path):
    """No settings in the environment, an empty working directory, and settings read afresh."""
    monkeypatch.chdir(tmp_path)
    for name in SETTINGS:
        monkeypatch.delenv(f"PYSAYME_TRACE_{name}", raising=False)
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)  # this run is not a worker
    tr.use("pyproject.toml")
    yield tmp_path
    tr.use("pyproject.toml")


def calls_of(trace):
    """The calls a trace holds, as the records the report reads."""
    return [one.__dict__ for one in trace.calls]


def duplicates_of(trace):
    """`{(op, calls)}` of the duplicates a trace holds."""
    return {(one["op"], one["calls"]) for one in tr.analyse(calls_of(trace))[0]}


@pytest.fixture(name="project")
def fixture_project(monkeypatch):
    """A module `proj` to put functions in; `named(...)` makes them `pure` settings."""
    module = types.ModuleType("proj")
    monkeypatch.setitem(sys.modules, "proj", module)

    def named(*names):
        monkeypatch.setenv(
            "PYSAYME_TRACE_PURE", ",".join(f"proj:{one}" for one in names)
        )
        tr.settings.cache_clear()
        return module

    module.named = named
    return module


def signal(seed=0, size=64):
    return np.random.default_rng(seed).standard_normal(size)


# -- what is a duplicate -------------------------------------------------------------------


def test_a_primitive_run_twice_on_the_same_bytes_is_a_duplicate():
    x = signal()
    with tr.Trace() as trace:
        for _ in range(2):
            np.convolve(x, x[:8])
    assert duplicates_of(trace) == {("numpy:convolve", 2)}


def test_retained_result_counts_backing_buffers_once_per_call(project, tmp_path):
    def windows(values):
        base = values.copy()
        return base[:2], {"other": [base[-2:], values.copy()]}

    project.named("windows").windows = windows
    with tr.Trace() as trace:
        for n in (2048, 1024):
            trace.scope = str(n)
            values = np.arange(n, dtype=np.float32)
            for tag in ("a", "b"):
                trace.tag = tag
                project.windows(values)
    path = str(tmp_path / "trace")
    trace.dump(path)
    calls = tr.read(path)
    assert [call["result_bytes"] for call in calls] == [16384, 16384, 8192, 8192]
    assert calls[0]["nbytes"] == 8192
    data = tr.analysis([path])
    for section in ("duplicates", "shared"):
        assert data[section][0]["result_bytes"] == 16384
    assert tr.report(path).count("largest result holds 16.0 KiB") == 2
    found, _ = tr.findings(calls, tests=True)
    assert "largest result holds 16.0 KiB" in next(iter(found.values()))


def test_retained_buffer_traversal_tolerates_cycles_and_memoryviews(project):
    def outputs(values):
        buf = bytearray(values.nbytes)
        views = [np.frombuffer(buf, dtype=np.uint8), memoryview(buf)[1:]]
        views.append(views)
        return views

    project.named("outputs").outputs = outputs
    with tr.Trace() as trace:
        project.outputs(np.arange(256, dtype=np.uint8))
    assert trace.calls[0].result_bytes == 256


def test_the_same_input_under_other_parameters_is_a_sibling_not_a_duplicate():
    x = signal(1)
    with tr.Trace() as trace:
        for n in (64, 128):
            np.fft.fft(x, n)
    duplicates, siblings = tr.analyse(calls_of(trace))
    assert not duplicates
    assert [one["count"] for one in siblings] == [2]


def test_constant_arrays_repeat_by_coincidence_and_are_left_out():
    zeros = np.zeros(64)
    with tr.Trace() as trace:
        for _ in range(3):
            np.convolve(zeros, zeros[:4])
    assert len(trace.calls) == 3
    assert not tr.analyse(calls_of(trace))[0]


def test_a_constant_array_is_found_by_blocks_and_a_late_difference_ends_it():
    flat = np.full(2 * tr.BLOCK + 5, 3.0)
    assert tr._constant(flat)  # pylint: disable=protected-access
    flat[-1] = 4.0
    assert not tr._constant(flat)  # pylint: disable=protected-access
    flat[-1], flat[0] = 3.0, np.nan
    assert not tr._constant(flat)  # pylint: disable=protected-access


def test_a_call_inside_a_traced_call_is_the_outer_calls_work():
    x = signal(2)
    with tr.Trace() as trace:
        np.convolve(np.fft.ifft(np.fft.fft(x)).real, x[:4])
    assert [one.op for one in trace.calls if "conv" in one.op] == ["numpy:convolve"]


def test_equivalent_spellings_of_a_call_are_one_op():
    x = signal(3, 8)
    with tr.Trace() as trace:
        np.fft.fft(x, 8)
        np.fft.fft(x, n=8)
        np.fft.fft(a=x, n=8)
    assert duplicates_of(trace) == {("numpy.fft:fft", 3)}


def test_an_out_buffer_is_where_the_result_goes_not_what_it_comes_from(project):
    def fill(values, out=None):
        out[:] = values
        return out

    project.fill = fill
    project.named("fill")
    x = signal(4, 8)
    with tr.Trace() as trace:
        project.fill(x, out=np.zeros(8))
        project.fill(x, out=np.ones(8))
    assert duplicates_of(trace) == {("proj:fill", 2)}


# -- what cannot be keyed -------------------------------------------------------------------


def test_arrays_inside_a_list_are_part_of_the_key(project):
    project.energy = lambda parts, scale: 0
    project.named("energy")
    x = signal(5)
    with tr.Trace() as trace:
        project.energy([x, x], 1.0)
        project.energy([x * 2, x * 3], 1.0)
    assert not duplicates_of(trace)
    with tr.Trace() as again:
        project.energy([x, x], 1.0)
        project.energy([x, x], 1.0)
    assert duplicates_of(again) == {("proj:energy", 2)}


def test_a_dict_and_a_dataclass_are_keyed_by_what_they_hold(project):
    @dataclasses.dataclass
    class Capture:
        """A capture: samples and the rate they were taken at."""

        samples: np.ndarray
        rate: float

    project.use = lambda held, options: 0
    project.named("use")
    x = signal(6)
    with tr.Trace() as trace:
        project.use(Capture(x, 1.0), {"a": x, "b": 2})
        project.use(Capture(x, 1.0), {"b": 2, "a": x})
        project.use(Capture(x, 1.0), {"a": x, "b": 2})
        project.use(Capture(x * 2, 1.0), {"a": x, "b": 2})
        project.use(Capture(x, 2.0), {"a": x, "b": 2})
    assert duplicates_of(trace) == {("proj:use", 2)}


def test_an_object_with_no_value_to_read_makes_the_call_unkeyable_not_a_duplicate(
    project,
):
    class Opaque:  # pylint: disable=too-few-public-methods
        """An object with no value to read."""

    project.take = lambda thing: 0
    project.named("take")
    with tr.Trace() as trace:
        project.take(Opaque())
        project.take(Opaque())
    assert [one.unkeyable for one in trace.calls] == [True, True]
    assert not duplicates_of(trace)


def test_an_object_array_is_unkeyable_and_the_call_is_not_broken(project):
    project.total = sum
    project.named("total")
    objects = np.array([1, 2, 3], dtype=object)
    with tr.Trace() as trace:
        assert project.total(objects) == 6
    assert [one.unkeyable for one in trace.calls] == [True]


def test_a_value_that_fails_to_key_never_breaks_the_traced_call(project, monkeypatch):
    project.twice = lambda value: 2 * value
    project.named("twice")

    def broken(*_):
        raise RuntimeError("a repr that raises")

    monkeypatch.setattr(tr, "_walk", broken)
    with tr.Trace() as trace:
        assert project.twice(21) == 42
    assert [one.unkeyable for one in trace.calls] == [True]


def test_a_failure_recording_a_call_is_counted_and_never_raised(project, monkeypatch):
    project.once = lambda value: value
    project.named("once")
    monkeypatch.setattr(tr, "Call", None)  # building the record fails
    with tr.Trace() as trace:
        assert project.once(7) == 7
    assert trace.errors == 1


def test_a_device_tensor_that_cannot_be_read_as_an_array_is_unkeyable(project):
    class Device:  # pylint: disable=too-few-public-methods
        """A device tensor: it cannot be copied to the host."""

        def __array__(self, *_, **__):
            raise RuntimeError("cuda tensor: copy to host first")

    project.run = lambda tensor: 0
    project.named("run")
    with tr.Trace() as trace:
        project.run(Device())
    assert [one.unkeyable for one in trace.calls] == [True]


def test_a_long_scalar_is_keyed_by_a_digest_and_a_function_by_name(project):
    project.read = lambda text, function: 0
    project.named("read")
    with tr.Trace() as trace:
        project.read("x" * 500, len)
        project.read("x" * 500, len)
        project.read("y" * 500, len)
    assert duplicates_of(trace) == {("proj:read", 2)}


def test_a_call_that_overwrites_its_input_is_keyed_by_what_it_was_given(project):
    def clobber(values):
        values[:] = 0
        values[0] = 1
        return values

    project.clobber = clobber
    project.named("clobber")
    with tr.Trace() as trace:
        project.clobber(np.arange(8.0))
        project.clobber(np.arange(8.0) * 7)
    assert not duplicates_of(trace)
    with tr.Trace() as again:
        project.clobber(np.arange(8.0))
        project.clobber(np.arange(8.0))
    assert duplicates_of(again) == {("proj:clobber", 2)}


def test_the_time_to_key_a_call_is_not_the_calls_time(project):
    project.work = lambda values: values
    project.named("work")
    big = np.arange(1 << 22, dtype=float)
    with tr.Trace() as trace:
        project.work(big)
    start = time.perf_counter()
    tr._digest(big)  # pylint: disable=protected-access
    assert trace.calls[0].seconds < time.perf_counter() - start


# -- the trace itself -----------------------------------------------------------------------


def test_threads_are_traced_independently():
    x = signal(7)

    def run():
        for _ in range(50):
            np.convolve(x, x[:4])

    with tr.Trace() as trace:
        workers = [threading.Thread(target=run) for _ in range(4)]
        for one in workers:
            one.start()
        for one in workers:
            one.join()
    assert sum(one.op == "numpy:convolve" for one in trace.calls) == 200


def test_a_name_held_under_another_name_is_traced(project):
    project.alias = np.convolve
    x = signal(8)
    with tr.Trace() as trace:
        project.alias(x, x[:4])
        project.alias(x, x[:4])
    assert duplicates_of(trace) == {("numpy:convolve", 2)}


def test_traces_nest_and_the_inner_exit_leaves_the_outer_recording():
    original = np.convolve
    x = signal(9)
    with tr.Trace() as outer:
        with tr.Trace() as inner:
            np.convolve(x, x[:4])
        np.convolve(x, x[:4])
        assert np.convolve is not original
    assert np.convolve is original
    assert [len(inner.calls), len(outer.calls)] == [1, 1]


def test_a_memoised_function_is_recorded_beneath_its_cache(project):
    @functools.lru_cache(maxsize=None)
    def taps(size):
        return np.hanning(size)

    project.taps = taps
    project.named("taps")
    with tr.Trace() as trace:
        project.taps(64)
        project.taps(64)  # a hit: no work
        assert project.taps.cache_info().hits == 1
        project.taps.cache_clear()
        project.taps(64)  # a miss that repeats work
    assert [one.op for one in trace.calls] == ["proj:taps", "proj:taps"]
    assert project.taps is taps  # put back


def test_a_name_that_does_not_resolve_is_reported(project):
    project.named("nowhere")
    with tr.Trace() as trace:
        assert trace.patch_all() == ["proj:nowhere"]
    assert not trace.calls


def test_a_primitive_that_is_not_installed_is_not_an_error(monkeypatch):
    monkeypatch.setattr(tr, "PRIMITIVES", ("no_such_library:fft", *tr.PRIMITIVES))
    with tr.Trace() as trace:
        assert trace.patch_all() == []


def test_more_primitives_come_from_the_settings(project, monkeypatch):
    project.heavy = lambda values: values
    monkeypatch.setenv("PYSAYME_TRACE_PRIMITIVES", "proj:heavy")
    tr.settings.cache_clear()
    with tr.Trace() as trace:
        project.heavy(signal(10))
        project.heavy(signal(10))
    assert duplicates_of(trace) == {("proj:heavy", 2)}


def test_every_name_is_unwrapped_when_the_last_trace_exits():
    original = np.fft.fft
    with tr.Trace():
        assert np.fft.fft is not original
    assert np.fft.fft is original


# -- numba ----------------------------------------------------------------------------------


@pytest.fixture(name="numba")
def fixture_numba(monkeypatch):
    """A stand-in `numba` module, so the patch is tested whether or not numba is installed,
    with `no_jit()` applied to it."""
    stand_in = types.SimpleNamespace(njit=None, jit=None)
    monkeypatch.setitem(sys.modules, "numba", stand_in)
    monkeypatch.delenv("NUMBA_DISABLE_JIT", raising=False)
    tr.no_jit()
    yield stand_in
    os.environ.pop("NUMBA_DISABLE_JIT", None)
    os.environ.pop("PYSAYME_TRACE_NO_JIT", None)


def test_no_jit_turns_numba_off_and_replaces_both_decorators(numba):
    assert os.environ["NUMBA_DISABLE_JIT"] == "1"
    assert numba.njit is numba.jit


def test_every_njit_spelling_becomes_a_recorded_plain_function(numba):
    @numba.njit
    def bare(values):
        return values + 1

    @numba.njit(cache=False, nogil=True)
    def keywords(values):
        return values * 2

    @numba.njit("f8[:](f8[:])")
    def signature(values):
        return values - 1

    values = np.arange(8.0)
    with tr.Trace() as trace:
        for kernel in (bare, keywords, signature):
            kernel(values)
            kernel(values)
    got = sorted((op.split(".")[-1], n) for op, n in duplicates_of(trace))
    assert got == [("bare", 2), ("keywords", 2), ("signature", 2)]
    assert bare(values).tolist() == (values + 1).tolist()


def test_kernels_of_one_name_in_two_modules_are_two_ops(numba):
    def make(module):
        def run(values):
            return values

        run.__module__ = module
        return numba.njit(run)

    first, second = make("pkg.a"), make("pkg.b")
    values = np.arange(4.0)
    with tr.Trace() as trace:
        first(values)
        second(values)
    assert not duplicates_of(trace)
    ops = sorted(one.op for one in trace.calls)
    assert len(ops) == 2 and len(set(ops)) == 2
    assert [op.startswith(f"numba:pkg.{m}.") for op, m in zip(ops, "ab")] == [
        True,
        True,
    ]


def test_a_kernel_outside_a_trace_just_runs(numba):
    @numba.njit(cache=False)
    def double(values):
        return values * 2

    assert double(np.ones(3)).tolist() == [2.0, 2.0, 2.0]


def test_a_numpy_call_inside_a_kernel_is_the_kernels_work(numba):
    @numba.njit(cache=False)
    def smooth(values):
        return np.convolve(values, values[:2])

    with tr.Trace() as trace:
        smooth(np.arange(16.0))
    assert [one.op.split(".")[-1] for one in trace.calls] == ["smooth"]


@pytest.mark.usefixtures("numba")
def test_a_kernel_compiled_before_no_jit_is_warned_of(monkeypatch):
    class Dispatcher:  # pylint: disable=too-few-public-methods
        """Stands in for numba's."""

    monkeypatch.setitem(
        sys.modules,
        "numba.core.dispatcher",
        types.SimpleNamespace(Dispatcher=Dispatcher),
    )
    holder = types.ModuleType("compiled_early")
    holder.kernel = Dispatcher()
    monkeypatch.setitem(sys.modules, "compiled_early", holder)
    monkeypatch.setenv("PYSAYME_TRACE_NO_JIT", "1")
    with pytest.warns(RuntimeWarning, match="compiled_early.kernel"):
        with tr.Trace():
            pass
    monkeypatch.delitem(sys.modules, "compiled_early")

    class Proxy:  # pylint: disable=too-few-public-methods
        """An object that warns when its class is read, as a deprecated alias does."""

        @property
        def __class__(self):
            warnings.warn("deprecated", FutureWarning)
            return Proxy

    aliased = types.ModuleType("aliased_early")
    aliased.old_name = Proxy()
    monkeypatch.setitem(sys.modules, "aliased_early", aliased)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with tr.Trace():
            pass


# -- settings -------------------------------------------------------------------------------


def test_settings_default_to_nothing_named(fresh):
    assert tr.settings() == {
        "pure": (),
        "primitives": (),
        "forwarders": (),
        "ignore": (),
        "output": str(fresh / ".pysayme" / "trace.jsonl"),
        "children": True,
        "memory": False,
        "base": str(fresh),
    }


def test_settings_come_from_pyproject_and_the_environment_overrides_them(
    fresh, monkeypatch
):
    (fresh / "sub").mkdir()
    (fresh / "sub" / "pyproject.toml").write_text(
        "[tool.pysayme]\n"
        "roots = ['.']\n"
        'trace-pure = ["pkg.mod:taps"]\n'
        'trace-primitives = ["pkg.mod:slow"]\n'
        'trace-forwarders = ["backend.py"]\n'
        'trace-output = "out/from-file.jsonl"\n'
        "trace-children = false\n",
        encoding="utf-8",
    )
    tr.use(fresh / "sub" / "pyproject.toml")
    assert tr.settings() == {
        "pure": ("pkg.mod:taps",),
        "primitives": ("pkg.mod:slow",),
        "forwarders": ("backend.py",),
        "ignore": (),
        "output": str(fresh / "sub" / "out" / "from-file.jsonl"),
        "children": False,
        "memory": False,
        "base": str(fresh / "sub"),
    }
    monkeypatch.setenv("PYSAYME_TRACE_PURE", "a:b,c:d")
    monkeypatch.setenv("PYSAYME_TRACE_OUTPUT", "from-env.jsonl")
    monkeypatch.setenv("PYSAYME_TRACE_CHILDREN", "1")
    tr.settings.cache_clear()
    got = tr.settings()
    assert got["pure"] == ("a:b", "c:d")
    assert got["output"] == str(fresh / "from-env.jsonl")
    assert got["children"] is True
    assert got["forwarders"] == ("backend.py",)


def test_a_child_takes_its_base_from_the_parent(fresh, monkeypatch):
    (fresh / "pyproject.toml").write_text(
        "[tool.pysayme]\ntrace-pure = ['x:y']\n", encoding="utf-8"
    )
    monkeypatch.setenv("PYSAYME_TRACE_CHILD_OUTPUT", str(fresh / "t.jsonl"))
    monkeypatch.setenv("PYSAYME_TRACE_BASE", "/the/parents/project")
    tr.settings.cache_clear()
    assert tr.settings()["base"] == "/the/parents/project"
    assert not tr.settings()["pure"]


def test_a_forwarder_is_skipped_when_a_call_site_is_named(fresh, monkeypatch):
    (fresh / "forward.py").write_text(
        "import numpy as np\n\ndef go(x):\n    return np.convolve(x, x[:2])\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(fresh))
    import forward  # pylint: disable=import-error,import-outside-toplevel

    x = signal(11)
    with tr.Trace() as plain:
        forward.go(x)
    monkeypatch.setenv("PYSAYME_TRACE_FORWARDERS", "forward.py")
    tr.settings.cache_clear()
    with tr.Trace() as skipped:
        forward.go(x)
    sys.modules.pop("forward", None)
    assert plain.calls[0].site.startswith("forward.py:")
    assert plain.calls[0].func == "forward.py:go"
    assert not skipped.calls[0].site.startswith("forward.py:")
    assert skipped.calls[0].func.endswith(
        ":test_a_forwarder_is_skipped_when_a_call_site_is_named"
    )


# -- the report -----------------------------------------------------------------------------


def rows(*calls):
    """Call records for `analyse`, each `(op, params, inputs, scope, tag, seconds)`."""
    return [
        {
            "op": op,
            "params": params,
            "inputs": inputs,
            "site": "same.py:1",
            "pid": 1,
            "seconds": seconds,
            "scope": scope,
            "nbytes": 8,
            "tag": tag,
            "unkeyable": False,
            "exact": True,
        }
        for op, params, inputs, scope, tag, seconds in calls
    ]


def written(path, calls):
    """`path`, a trace file holding `calls`."""
    path.write_text("".join(json.dumps(one) + "\n" for one in calls), encoding="utf-8")
    return path


def test_the_same_pattern_with_other_parameters_is_not_folded_together():
    calls = rows(
        *[("op", "n=8", ("a",), "t1", "", 0.1)] * 2,
        *[("op", "n=16", ("b",), "t2", "", 0.1)] * 2,
    )
    folded = tr.merge_scopes(tr.analyse(calls)[0])
    assert sorted(one["params"] for one in folded) == ["n=16", "n=8"]


def test_shared_work_is_folded_across_scopes_and_rendered(tmp_path):
    calls = rows(
        ("op", "", ("a",), "t1", "one", 0.1),
        ("op", "", ("a",), "t1", "two", 0.2),
        ("op", "", ("b",), "t2", "one", 0.1),
        ("op", "", ("b",), "t2", "two", 0.3),
        ("op", "n=8", ("c",), "t3", "", 0.1),
        ("op", "n=9", ("c",), "t3", "", 0.1),
    )
    path = written(tmp_path / "t.jsonl", calls)
    data = tr.analysis([str(path)])
    assert len(data["shared"]) == 1
    assert data["shared"][0]["tags"] == ["one", "two"]
    assert data["shared"][0]["scopes"] == ["t1", "t2"]
    assert len(data["siblings"]) == 1
    text = tr.report(str(path))
    assert "== shared" in text
    assert "by one, two" in text
    assert "== siblings" in text
    assert "2 variants" in text


def test_the_report_counts_what_it_could_not_key(tmp_path):
    calls = rows(("op", "", ("a",), "t", "", 0.1))
    calls[0]["unkeyable"] = True
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(calls[0]) + "\n", encoding="utf-8")
    assert tr.analysis([str(path)])["unkeyable"] == 1
    assert "1 unkeyable" in tr.report(str(path))


def test_a_report_reads_the_files_a_worker_or_child_wrote_beside_it(tmp_path):
    calls = rows(("op", "", ("a",), "t", "", 0.1))
    for name in ("t.jsonl", "t.jsonl.gw0", "t.jsonl.child-77"):
        (tmp_path / name).write_text(json.dumps(calls[0]) + "\n", encoding="utf-8")
    (tmp_path / "other.jsonl").write_text("not read", encoding="utf-8")
    assert tr.analysis([str(tmp_path / "t.jsonl")])["calls"] == 3
    assert tr.analysis([str(tmp_path / "t.jsonl.*")])["calls"] == 2
    with pytest.raises(FileNotFoundError):
        tr.read(str(tmp_path / "missing.jsonl"))


def test_the_command_line_prints_the_report_and_the_json(tmp_path, capsys):
    x = signal(12)
    with tr.Trace() as trace:
        for _ in range(2):
            np.convolve(x, x[:4])
    trace.dump(str(tmp_path / "t.jsonl"))
    assert tr.main(["report", str(tmp_path / "t.jsonl"), "--top", "3"]) == 0
    assert "numpy:convolve" in capsys.readouterr().out
    assert tr.main(["report", str(tmp_path / "t.jsonl"), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["duplicates"][0]["op"] == "numpy:convolve"
    assert data["duplicates"][0]["extra"] == 1


# -- the pytest plugin, in this process so it is measured -------------------------------------

TEST_FILE = """
import numpy as np
import pytest

X = np.random.default_rng(0).standard_normal(64)
np.convolve(X, X[:4])  # at import: collection's own scope


@pytest.fixture(scope="module")
def built():
    return np.fft.fft(X)  # work a module-scoped fixture does


def test_repeats(built):
    for _ in range(2):
        np.convolve(X, X[:8])
"""


def run_plugin(pytester, monkeypatch, worker=None, name="trace.jsonl"):
    """The plugin over `TEST_FILE` in this process: its trace file's path and the result."""
    out = pytester.path / name
    monkeypatch.setenv("PYSAYME_TRACE_OUTPUT", str(out))
    monkeypatch.setenv("PYSAYME_TRACE_CHILDREN", "0")
    if worker:
        monkeypatch.setenv("PYTEST_XDIST_WORKER", worker)
    tr.settings.cache_clear()
    pytester.makepyfile(test_work=TEST_FILE)
    done = pytester.runpytest_inprocess(
        "-p", "pysayme.trace", "-p", "no:cacheprovider", "--no-pysayme"
    )
    return out, done


def test_the_plugin_traces_a_run_by_test_collection_and_fixture(pytester, monkeypatch):
    out, done = run_plugin(pytester, monkeypatch)
    done.assert_outcomes(passed=1)
    calls = tr.read(str(out))
    scopes = {one["scope"] for one in calls}
    assert any(scope.startswith("collect:") for scope in scopes)
    assert "fixture:test_work.py::built" in scopes
    assert any(scope.endswith("::test_repeats") for scope in scopes)
    duplicates = tr.analyse(calls)[0]
    assert {(one["op"], one["calls"]) for one in duplicates} == {("numpy:convolve", 2)}
    assert duplicates[0]["scope"].endswith("::test_repeats")


def test_a_second_run_does_not_double_the_first(pytester, monkeypatch):
    out, _ = run_plugin(pytester, monkeypatch)
    first = len(tr.read(str(out)))
    run_plugin(pytester, monkeypatch)
    assert len(tr.read(str(out))) == first


def test_a_worker_writes_its_own_file_and_leaves_the_others(pytester, monkeypatch):
    out = pytester.path / "trace.jsonl"
    out.write_text("controller's, kept\n", encoding="utf-8")
    (pytester.path / "trace.jsonl.gw1").write_text(
        "another's, kept\n", encoding="utf-8"
    )
    run_plugin(pytester, monkeypatch, worker="gw0")
    assert out.read_text(encoding="utf-8") == "controller's, kept\n"
    assert (pytester.path / "trace.jsonl.gw1").read_text(
        encoding="utf-8"
    ) == "another's, kept\n"
    assert tr.read(str(out) + ".gw0")


def test_a_setting_that_names_nothing_stops_the_run_before_it_starts(
    pytester, monkeypatch
):
    monkeypatch.setenv("PYSAYME_TRACE_PURE", "nowhere:nothing")
    out, done = run_plugin(pytester, monkeypatch)
    assert done.ret == 4
    done.stdout.fnmatch_lines(["*nowhere:nothing*"])
    calls = tr.read(str(out)) if out.exists() else []
    assert not any(one["scope"].endswith("::test_repeats") for one in calls)


# -- spawned interpreters ---------------------------------------------------------------------


def test_a_child_interpreter_traces_itself_into_its_own_file(monkeypatch, tmp_path):
    out = tmp_path / "trace.jsonl"
    monkeypatch.setenv("PYSAYME_TRACE_CHILD_OUTPUT", str(out))
    monkeypatch.setenv("PYSAYME_TRACE_SCOPE", "the parent's test")
    monkeypatch.setenv("PYSAYME_TRACE_TAG", "a pass")
    hooks = []
    monkeypatch.setattr(
        tr.multiprocessing.util, "Finalize", lambda *a, **k: hooks.append(a)
    )
    monkeypatch.setattr(tr.atexit, "register", hooks.append)
    monkeypatch.setattr(tr.os, "register_at_fork", lambda **k: hooks.append(k))
    monkeypatch.setattr(tr, "FLUSH_S", float("inf"))  # only the count flushes here
    tr.start_child()
    trace = tr._STACK[-1]  # pylint: disable=protected-access
    try:
        x = signal(13)
        np.convolve(x, x[:4])
    finally:
        trace.__exit__()
    assert len(hooks) == 3  # the multiprocessing exit, atexit and the fork
    assert (trace.calls[0].scope, trace.calls[0].tag) == ("the parent's test", "a pass")
    assert trace.output == f"{out}.child-{os.getpid()}"


def test_a_trace_with_children_hands_the_environment_on_and_takes_it_back(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    with tr.Trace(output=str(tmp_path / "t.jsonl"), children=True) as trace:
        trace.scope, trace.tag = "a test", "a pass"
        assert os.environ["PYSAYME_TRACE_CHILD_OUTPUT"] == str(tmp_path / "t.jsonl")
        assert os.environ["PYSAYME_TRACE_SCOPE"] == "a test"
        assert os.environ["PYSAYME_TRACE_TAG"] == "a pass"
        assert os.environ["PYTHONPATH"] == f"{CHILD}{os.pathsep}/somewhere"
        assert os.environ["PYSAYME_TRACE_BASE"] == tr.settings()["base"]
    assert "PYSAYME_TRACE_CHILD_OUTPUT" not in os.environ
    assert os.environ["PYTHONPATH"] == "/somewhere"


def run_python(tmp_path, code, path, **more):
    """`code` in a fresh interpreter in `tmp_path` with `path` as its PYTHONPATH."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONPATH": path, **more}
    return launch(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
    )


WORKER = """
import numpy as np

def job(seed):
    x = np.random.default_rng(seed).standard_normal(64)
    for _ in range(2):
        np.convolve(x, x[:4])
    return seed
"""

POOL = """
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pysayme import trace as tr
import worker

if __name__ == '__main__':
    with tr.Trace(output='t.jsonl', children=True) as trace:
        trace.scope = 'the test'
        context = multiprocessing.get_context(START)
        with ProcessPoolExecutor(1, mp_context=context) as pool:
            print(list(pool.map(worker.job, [1])))
            trace.scope = 'another test'
            trace.tag = 'second'
            print(pool.submit(worker.job, 2).result())
"""


@pytest.mark.parametrize("start", ["spawn", "forkserver"])
def test_a_spawned_pool_worker_is_traced(tmp_path, start):
    """A ``forkserver``'s workers (3.14's default on Linux) fork from a traced
    interpreter: each writes what it traced, though it leaves through ``os._exit``."""
    (tmp_path / "worker.py").write_text(WORKER, encoding="utf-8")
    pool = POOL.replace("START", repr(start))
    done = run_python(tmp_path, pool, f"{CHILD}{os.pathsep}{tmp_path}")
    assert done.returncode == 0, done.stdout + done.stderr
    assert sorted(tmp_path.glob("t.jsonl.child-*"))
    data = tr.analysis([str(tmp_path / "t.jsonl")])
    assert data["processes"] >= 1
    assert {one["op"] for one in data["duplicates"]} == {"numpy:convolve"}
    assert all(
        one["scopes"] == ["another test", "the test"] for one in data["duplicates"]
    )
    assert all(one["tags"] == ["second"] for one in data["duplicates"])
    assert (
        sum(one["extra"] for one in data["duplicates"]) == 2
    )  # one repeat in each test


def test_a_sitecustomize_the_tool_shadows_still_runs_and_does_nothing_untraced(
    tmp_path,
):
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "sitecustomize.py").write_text(
        "import pathlib\npathlib.Path('other').write_text('ran')\n", encoding="utf-8"
    )
    done = run_python(tmp_path, "print('ok')", f"{CHILD}{os.pathsep}{other}")
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "other").read_text(encoding="utf-8") == "ran"
    assert not list(tmp_path.glob("*.jsonl*"))


# -- the second review ------------------------------------------------------------------------


def test_the_files_beside_a_trace_file_that_are_not_the_tools_survive(
    pytester, monkeypatch
):
    for name in ("trace.py", "trace.json", "trace.csv", "trace.gwx", "trace.child-x"):
        (pytester.path / name).write_text("not a trace\n", encoding="utf-8")
    (pytester.path / "trace.gw3").write_text("stale\n", encoding="utf-8")
    out, done = run_plugin(pytester, monkeypatch, name="trace")
    done.assert_outcomes(passed=1)
    for name in ("trace.py", "trace.json", "trace.csv", "trace.gwx", "trace.child-x"):
        assert (pytester.path / name).read_text(encoding="utf-8") == "not a trace\n"
    assert not (pytester.path / "trace.gw3").exists()  # the tool's own, cleared
    assert tr.read(str(out))  # and the report parses none of the others
    assert {one["scope"] for one in tr.read(str(out))}


def library(monkeypatch, tmp_path, name, body):
    """A module `name` that is importable and counts as a library, not project code."""
    (tmp_path / f"{name}.py").write_text(
        "import numpy as np\nnp.argsort(np.arange(5.0)[::-1].copy())\n"
        f"def fn(x):\n    return x\n{body}",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, name, raising=False)
    # pylint: disable-next=protected-access
    monkeypatch.setattr(tr, "_LIBRARY", (str(tmp_path), *tr._LIBRARY))


def test_a_primitive_is_wrapped_when_its_module_loads_and_the_import_is_not_a_call(
    monkeypatch, tmp_path
):
    library(monkeypatch, tmp_path, "lazy_prim", "")
    monkeypatch.setattr(tr, "PRIMITIVES", ("lazy_prim:fn", *tr.PRIMITIVES))
    with tr.Trace() as trace:
        assert "lazy_prim" not in sys.modules  # entering did not import it
        import lazy_prim  # pylint: disable=import-outside-toplevel,import-error

        assert not trace.calls  # its import-time numpy work is not recorded
        x = signal(1)
        lazy_prim.fn(x)
        lazy_prim.fn(x)
    assert duplicates_of(trace) == {("lazy_prim:fn", 2)}
    assert trace.depth() == 0
    assert not hasattr(lazy_prim.fn, "__pysayme_wrapped__")  # put back


def test_a_name_the_settings_give_is_wrapped_when_its_module_loads(
    monkeypatch, tmp_path
):
    library(monkeypatch, tmp_path, "lazy_pure", "")
    monkeypatch.setenv("PYSAYME_TRACE_PURE", "lazy_pure:fn")
    tr.settings.cache_clear()
    with tr.Trace() as trace:
        assert "lazy_pure" not in sys.modules
        import lazy_pure  # pylint: disable=import-outside-toplevel,import-error

        assert not trace.calls
        lazy_pure.fn(signal(1))
    assert [one.op for one in trace.calls] == ["lazy_pure:fn"]


def test_importing_what_the_settings_name_on_demand_is_not_a_call_either(
    monkeypatch, tmp_path
):
    library(monkeypatch, tmp_path, "eager_pure", "")
    monkeypatch.setenv("PYSAYME_TRACE_PURE", "eager_pure:fn")
    tr.settings.cache_clear()
    with tr.Trace() as trace:
        assert trace.patch_all() == []  # the plugin's post-collection pass
        assert "eager_pure" in sys.modules
        assert not trace.calls
        module = importlib.import_module("eager_pure")
        lock = threading.Lock()
        for _ in range(2):
            assert module.fn(lock) is lock
    assert [call.op for call in trace.calls] == ["eager_pure:fn"] * 2
    assert all(call.unkeyable for call in trace.calls)


def test_importing_project_code_is_work_and_is_recorded(monkeypatch, tmp_path):
    (tmp_path / "proj_import.py").write_text(
        "import numpy as np\nnp.argsort(np.arange(5.0)[::-1].copy())\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "proj_import", raising=False)
    with tr.Trace() as trace:
        import proj_import  # pylint: disable=import-outside-toplevel,import-error,unused-import
    assert [one.op for one in trace.calls] == ["numpy:argsort"]


def test_the_import_hook_is_removed_when_the_trace_ends():
    # pylint: disable=protected-access
    with tr.Trace():
        assert tr._HOOK in sys.meta_path
    assert tr._HOOK not in sys.meta_path


def test_pytest_is_not_imported_by_the_tool_itself(tmp_path):
    done = run_python(
        tmp_path,
        "import sys\nfrom pysayme import trace as tr\n"
        "with tr.Trace(): pass\nassert 'pytest' not in sys.modules\nprint('ok')",
        str(CHILD),
    )
    assert done.stdout.strip() == "ok", done.stderr


def test_a_child_with_a_foreign_pyproject_runs_quietly_on_the_parents_settings(
    tmp_path,
):
    other = tmp_path / "other"
    other.mkdir()
    (other / "pyproject.toml").write_text(
        "[tool.pysayme]\ntrace-pure = ['nowhere:thing']\n", encoding="utf-8"
    )
    done = run_python(
        other,
        "import numpy as np; x = np.arange(8.0); np.convolve(x, x); print('ok')",
        str(CHILD),
        PYSAYME_TRACE_CHILD_OUTPUT=str(tmp_path / "t.jsonl"),
        PYSAYME_TRACE_DEBUG="1",
    )
    assert (done.stdout.strip(), done.stderr) == ("ok", "")
    assert tr.read(str(tmp_path / "t.jsonl"))[0]["op"] == "numpy:convolve"


def test_a_child_that_cannot_trace_runs_untraced_and_quietly(tmp_path):
    (tmp_path / "numpy.py").write_text(
        "raise ImportError('no numpy')\n", encoding="utf-8"
    )
    env = {"PYSAYME_TRACE_CHILD_OUTPUT": str(tmp_path / "t.jsonl")}
    quiet = run_python(tmp_path, "print('ok')", f"{tmp_path}{os.pathsep}{CHILD}", **env)
    assert (quiet.returncode, quiet.stdout.strip(), quiet.stderr) == (0, "ok", "")
    loud = run_python(
        tmp_path,
        "print('ok')",
        f"{tmp_path}{os.pathsep}{CHILD}",
        PYSAYME_TRACE_DEBUG="1",
        **env,
    )
    assert loud.stdout.strip() == "ok"
    assert "not tracing this interpreter" in loud.stderr


def test_a_child_in_another_directory_writes_where_the_report_reads(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    other = tmp_path / "sub"
    other.mkdir()
    with tr.Trace(output="t.jsonl", children=True):
        done = launch(
            [
                sys.executable,
                "-c",
                "import numpy as np; x = np.arange(8.0); np.convolve(x, x)",
            ],
            cwd=other,
        )
    assert done.returncode == 0, done.stderr
    assert list(tmp_path.glob("t.jsonl.child-*"))
    assert not list(other.glob("*"))
    assert tr.read("t.jsonl")


def test_the_parents_settings_go_to_its_children_and_come_back(monkeypatch, tmp_path):
    monkeypatch.setenv("PYSAYME_TRACE_PURE", "a:b")
    monkeypatch.setenv("PYSAYME_TRACE_IGNORE", "verbose")
    tr.settings.cache_clear()
    with tr.Trace(output=str(tmp_path / "t.jsonl"), children=True):
        assert os.environ["PYSAYME_TRACE_PURE"] == "a:b"
        assert os.environ["PYSAYME_TRACE_IGNORE"] == "verbose"
        assert os.environ["PYSAYME_TRACE_FORWARDERS"] == ""
    assert os.environ["PYSAYME_TRACE_PURE"] == "a:b"  # the parent's own, as it was


def test_a_child_writes_as_it_goes_so_a_killed_worker_loses_little(
    tmp_path, monkeypatch
):
    out = tmp_path / "t.jsonl"
    x = signal(21)
    monkeypatch.setattr(tr, "FLUSH_S", float("inf"))  # the count flushes, then the time
    with tr.Trace(output=str(out), flush=3) as trace:
        np.convolve(x, x[:4])
        np.convolve(x, x[:5])
        assert not out.exists()
        np.convolve(x, x[:6])
        assert len(tr.read(str(out))) == 3 and not trace.calls
        monkeypatch.setattr(tr, "FLUSH_S", -1.0)  # the time is up: each call is written
        np.convolve(x, x[:7])
        assert len(tr.read(str(out))) == 4 and not trace.calls


def test_pysayme_itself_is_not_a_call_site():
    # pylint: disable=protected-access
    assert not tr.project_file(str(CHILD / "sitecustomize.py"))
    assert not tr.project_file(tr.__file__)
    assert tr.project_file(str(Path(__file__).resolve()))


def run_sitecustomize():
    """Run the child's ``sitecustomize.py`` in this process, as an interpreter's start
    does."""
    runpy.run_path(str(CHILD / "sitecustomize.py"))


def test_sitecustomize_starts_a_child_only_where_asked(monkeypatch):
    started = []
    monkeypatch.setattr(tr, "start_child", lambda: started.append(1))
    run_sitecustomize()
    assert not started
    monkeypatch.setenv("PYSAYME_TRACE_CHILD_OUTPUT", "t.jsonl")
    run_sitecustomize()
    assert started == [1]


def test_sitecustomize_keeps_quiet_about_a_fault_unless_debugging(monkeypatch, capsys):
    def broken():
        raise RuntimeError("nope")

    monkeypatch.setattr(tr, "start_child", broken)
    monkeypatch.setenv("PYSAYME_TRACE_CHILD_OUTPUT", "t.jsonl")
    run_sitecustomize()
    assert capsys.readouterr().err == ""
    monkeypatch.setenv("PYSAYME_TRACE_DEBUG", "1")
    run_sitecustomize()
    assert "nope" in capsys.readouterr().err


def test_sitecustomize_runs_the_one_it_shadows(monkeypatch, tmp_path):
    (tmp_path / "sitecustomize.py").write_text(
        "import builtins\nbuiltins.shadowed_ran = True\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delattr("builtins.shadowed_ran", raising=False)
    run_sitecustomize()
    assert getattr(__import__("builtins"), "shadowed_ran", False)
    monkeypatch.delattr("builtins.shadowed_ran")


# -- what is the same call -------------------------------------------------------------------


def test_closures_that_capture_different_values_are_different_calls(project):
    def apply(fn, values):
        return fn(values)

    def make(factor):
        return lambda v: v * factor

    project.apply = apply
    project.named("apply")
    x = signal(30)
    with tr.Trace() as trace:
        project.apply(make(2), x)
        project.apply(make(3), x)
        assert not duplicates_of(trace)
        project.apply(make(2), x)  # the same capture: the same work
    assert duplicates_of(trace) == {("proj:apply", 2)}


def test_lambdas_on_one_line_and_other_defaults_are_different_calls(project):
    def apply(fn, values):
        return fn(values)

    project.apply = apply
    project.named("apply")
    x = signal(31)

    def twice(v):
        return v * 2

    def thrice(v):
        return v * 3

    with tr.Trace() as trace:
        project.apply(twice, x)
        project.apply(thrice, x)
        project.apply(lambda v, k=2: v * k, x)
        project.apply(lambda v, k=3: v * k, x)
    assert not duplicates_of(trace)
    assert not any(one.unkeyable for one in trace.calls)


def test_a_closure_over_an_opaque_object_or_an_empty_cell_is_unkeyable(project):
    def apply(fn, values):
        return fn(values)

    project.apply = apply
    project.named("apply")
    handle = object()

    def holds():
        return handle

    def later():
        def inner():
            return missing  # pylint: disable=undefined-variable,used-before-assignment

        project.apply(lambda v: inner, 0)  # `missing` is bound below
        missing = 1
        return missing

    with tr.Trace() as trace:
        project.apply(lambda v: v, holds)
        project.apply(lambda v: v, holds)
        later()
    assert all(one.unkeyable for one in trace.calls[:2])


def test_arguments_that_change_how_not_what_do_not_split_identical_work():
    import scipy.fft as sfft  # pylint: disable=import-outside-toplevel

    x = signal(40)
    with tr.Trace() as trace:
        sfft.fft(x, overwrite_x=False)
        sfft.fft(x.copy(), overwrite_x=True)
        sfft.fft(x, workers=4)
    assert duplicates_of(trace) == {("scipy.fft:fft", 3)}


def test_more_ignored_arguments_come_from_the_settings(project, monkeypatch):
    project.render = lambda values, verbose=False: values
    monkeypatch.setenv("PYSAYME_TRACE_PRIMITIVES", "proj:render")
    tr.settings.cache_clear()
    x = signal(41)
    with tr.Trace() as trace:
        project.render(x, verbose=True)
        project.render(x, verbose=False)
        assert not duplicates_of(trace)
    monkeypatch.setenv("PYSAYME_TRACE_IGNORE", "verbose")
    tr.settings.cache_clear()
    with tr.Trace() as trace:
        project.render(x, verbose=True)
        project.render(x, verbose=False)
    assert duplicates_of(trace) == {("proj:render", 2)}


@dataclasses.dataclass
class Gain:
    """A method's `self` is keyed by what it holds."""

    factor: float

    def scale(self, values):
        return values * self.factor

    @staticmethod
    def square(values):
        return np.square(values)

    @classmethod
    def unit(cls, values):
        return cls(1.0).scale(values)


class Wide(Gain):
    """Inherits `scale` without defining it."""


def test_a_method_can_be_named_and_is_put_back(project):
    project.Gain, project.Wide = Gain, Wide
    project.named("Gain.scale", "Gain.square", "Gain.unit", "Wide.scale")
    scale, square, unit = (
        Gain.__dict__["scale"],
        Gain.__dict__["square"],
        Gain.__dict__["unit"],
    )
    x = signal(50)
    with tr.Trace() as trace:
        assert trace.patch_all() == []
        Gain(2.0).scale(x)
        Gain(2.0).scale(x)  # the same object by value: a repeat
        Gain(3.0).scale(x)  # another `self`: not
        Gain.square(x)
        Gain(1.0).square(x)  # through an instance: the same function
        Gain.unit(x)
        Wide(2.0).scale(x)  # inherited, wrapped on `Wide`
    assert duplicates_of(trace) >= {("proj:Gain.scale", 2), ("proj:Gain.square", 2)}
    assert "proj:Wide.scale" in {one.op for one in trace.calls}
    assert (Gain.__dict__["scale"], Gain.__dict__["square"], Gain.__dict__["unit"]) == (
        scale,
        square,
        unit,
    )
    assert "scale" not in vars(
        Wide
    )  # an inherited method is not left behind as an override


def test_a_method_that_does_not_exist_is_reported(project):
    project.Gain = Gain
    project.named("Gain.nowhere")
    with tr.Trace() as trace:
        assert trace.patch_all() == ["proj:Gain.nowhere"]


# -- the third review ------------------------------------------------------------------------

SCIPY_WORKER = """
import numpy as np
import scipy.fft as sfft
from scipy import signal

def job(seed):
    x = np.random.default_rng(seed).standard_normal(256)
    for _ in range(2):
        sfft.fft(x)
        signal.welch(x)
        np.convolve(x, x[:4])
    return seed
"""


def pool_script():
    """A parent that traces a spawn pool running `worker.job`, importing `worker` from a path
    only it knows (so a child can import it only through the spawn's own `sys.path`)."""
    return """
import multiprocessing, os, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.environ['WORKER_DIR'])
from pysayme import trace as tr
import worker

if __name__ == '__main__':
    with tr.Trace(output='t.jsonl', children=True) as trace:
        trace.scope = 'the test'
        context = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(1, mp_context=context) as pool:
            print(list(pool.map(worker.job, [1])))
"""


def test_a_spawned_child_traces_scipy_it_imports_after_it_starts(tmp_path):
    (tmp_path / "worker.py").write_text(SCIPY_WORKER, encoding="utf-8")
    done = run_python(tmp_path, pool_script(), str(CHILD), WORKER_DIR=str(tmp_path))
    assert done.returncode == 0, done.stdout + done.stderr
    ops = {
        (one["op"], one["calls"])
        for one in tr.analysis([str(tmp_path / "t.jsonl")])["duplicates"]
    }
    assert {
        ("scipy.fft:fft", 2),
        ("scipy.signal:welch", 2),
        ("numpy:convolve", 2),
    } <= ops


def test_a_pure_function_of_a_project_off_the_path_at_start_is_traced_in_a_child(
    tmp_path,
):
    (tmp_path / "worker.py").write_text(WORKER, encoding="utf-8")
    done = run_python(
        tmp_path,
        pool_script(),
        str(CHILD),
        WORKER_DIR=str(tmp_path),
        PYSAYME_TRACE_PURE="worker:job",
    )
    assert done.returncode == 0, done.stdout + done.stderr
    calls = tr.read(str(tmp_path / "t.jsonl"))
    assert "worker:job" in {one["op"] for one in calls}


def test_a_child_says_what_it_never_resolved_when_debugging(tmp_path):
    done = run_python(
        tmp_path,
        "print('ok')",
        str(CHILD),
        PYSAYME_TRACE_CHILD_OUTPUT=str(tmp_path / "t.jsonl"),
        PYSAYME_TRACE_PURE="nowhere:thing",
        PYSAYME_TRACE_DEBUG="1",
    )
    assert done.stdout.strip() == "ok"
    assert "never resolved in this child: nowhere:thing" in done.stderr


class Base:
    """Holds what a subclass inherits."""

    @staticmethod
    def stat(values):
        return values + 1

    @classmethod
    def klass(cls, values):
        return values + 2

    def plain(self, values):
        return values + 3

    @property
    def prop(self):
        return 5

    @functools.cached_property
    def cached(self):
        return 6


class Sub(Base):
    """Inherits all of it."""


def test_inherited_static_and_class_methods_still_work_when_named_on_a_subclass(
    project,
):
    project.Sub = Sub
    project.named("Sub.stat", "Sub.klass", "Sub.plain")
    x = signal(60)
    with tr.Trace() as trace:
        assert trace.patch_all() == []
        assert np.array_equal(Sub.stat(x), x + 1)
        assert np.array_equal(Sub().stat(x), x + 1)
        assert np.array_equal(Sub.klass(x), x + 2)
        assert np.array_equal(Sub().klass(x), x + 2)
        assert np.array_equal(Sub().plain(x), x + 3)
    assert {one.op for one in trace.calls} == {
        "proj:Sub.stat",
        "proj:Sub.klass",
        "proj:Sub.plain",
    }
    assert "stat" not in vars(Sub) and "klass" not in vars(Sub)  # nothing left behind
    assert isinstance(vars(Base)["stat"], staticmethod)


def test_a_property_cannot_be_named_and_the_program_is_left_alone(project):
    project.Base = Base
    project.named("Base.prop", "Base.cached", "Base.stat")
    with tr.Trace() as trace:
        assert trace.patch_all() == ["proj:Base.prop", "proj:Base.cached"]
        assert Base().prop == 5
        assert Base().cached == 6
        assert Base.stat(np.zeros(2)).tolist() == [1.0, 1.0]


# -- the fourth review -----------------------------------------------------------------------


def test_no_loader_is_changed_by_a_trace_whatever_loaded_through_it(
    monkeypatch, tmp_path
):
    # pylint: disable=protected-access
    (tmp_path / "loaded_in_trace.py").write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "loaded_in_trace", raising=False)
    shared = importlib.machinery.BuiltinImporter
    before = vars(shared).get("exec_module")
    with tr.Trace():
        import loaded_in_trace  # pylint: disable=import-outside-toplevel,import-error

        import _string  # pylint: disable=import-outside-toplevel,unused-import
    assert vars(shared).get("exec_module") is before
    assert not isinstance(loaded_in_trace.__spec__.loader, tr._Loader)
    assert not isinstance(loaded_in_trace.__loader__, tr._Loader)


def test_a_shared_loader_decides_library_or_project_for_each_module(
    monkeypatch, tmp_path
):
    # pylint: disable=protected-access,exec-used
    """One loader object loads a project module and then a library's: each is judged on
    its own, whichever came first."""
    (tmp_path / "first_project.py").write_text(
        "import numpy as np\nnp.argsort(np.arange(5.0)[::-1].copy())\n",
        encoding="utf-8",
    )
    lib = tmp_path / "libdir"
    lib.mkdir()
    (lib / "then_library.py").write_text(
        "import numpy as np\nnp.argsort(np.arange(5.0)[::-1].copy())\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.syspath_prepend(str(lib))
    for name in ("first_project", "then_library"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(
        tr, "_LIBRARY", (str(lib), *tr._LIBRARY)
    )  # pylint: disable=protected-access

    class Shared(importlib.abc.Loader):
        """One loader object for every module it is given, as pytest's rewriter is."""

        def exec_module(self, module):
            with open(module.__spec__.origin, encoding="utf-8") as source:
                exec(
                    compile(source.read(), module.__spec__.origin, "exec"), vars(module)
                )  # pylint: disable=exec-used

    loader = Shared()

    class Once(importlib.abc.MetaPathFinder):
        """Hands both modules the same loader instance."""

        def find_spec(
            self, fullname, path=None, target=None
        ):  # pylint: disable=unused-argument
            if fullname not in ("first_project", "then_library"):
                return None
            where = lib if fullname == "then_library" else tmp_path
            return importlib.util.spec_from_file_location(
                fullname, str(where / f"{fullname}.py"), loader=loader
            )

    finder = Once()
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    with tr.Trace() as trace:
        import first_project  # pylint: disable=import-outside-toplevel,import-error,unused-import
        import then_library  # pylint: disable=import-outside-toplevel,import-error,unused-import
    assert [one.op for one in trace.calls] == ["numpy:argsort"]  # the project's only


def test_a_module_that_refuses_attributes_still_loads_under_a_trace(
    monkeypatch, tmp_path
):
    """A module may swap in a class that takes only its own names, as torch's configs do."""
    # pylint: disable=protected-access
    (tmp_path / "refusing.py").write_text(
        "import sys, types\n"
        "class Config(types.ModuleType):\n"
        "    def __setattr__(self, name, value):\n"
        "        raise AttributeError(f'{name} does not exist')\n"
        "sys.modules[__name__].__class__ = Config\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "refusing", raising=False)
    with tr.Trace():
        import refusing  # pylint: disable=import-outside-toplevel,import-error
    assert not isinstance(refusing.__loader__, tr._Loader)


def test_a_stand_in_loader_with_no_inner_yet_does_not_recurse():
    # pylint: disable=protected-access
    import copy  # pylint: disable=import-outside-toplevel

    loader = tr._Loader(importlib.machinery.BuiltinImporter)
    assert copy.copy(loader).inner is importlib.machinery.BuiltinImporter
    with pytest.raises(AttributeError):
        getattr(tr._Loader.__new__(tr._Loader), "anything")


# -- the gate's findings ---------------------------------------------------------------------


def gate_rows(*calls):
    """Call records, each `(func, site, inputs, scope, nbytes, seconds)`, of one op."""
    return [
        {
            "op": "numpy:convolve",
            "params": "",
            "inputs": inputs,
            "site": site,
            "func": func,
            "pid": 1,
            "seconds": seconds,
            "scope": scope,
            "nbytes": nbytes,
            "tag": "",
            "unkeyable": False,
            "exact": True,
        }
        for func, site, inputs, scope, nbytes, seconds in calls
    ]


def test_a_finding_is_keyed_by_function_and_op_and_folded_across_tests():
    calls = gate_rows(
        ("t.py:helper", "t.py:3<t.py:9", ("a",), "t1", 8192, 0.02),
        ("t.py:helper", "t.py:3<t.py:10", ("a",), "t1", 8192, 0.02),
        ("t.py:helper", "t.py:3<t.py:20", ("b",), "t2", 8192, 0.01),
        ("t.py:helper", "t.py:3<t.py:21", ("b",), "t2", 8192, 0.01),
        ("t.py:other", "t.py:30", ("c",), "t3", 8192, 0.04),
    )
    found, occurred = tr.findings(calls, 4096)
    key = "repeat:t.py:helper -> numpy:convolve"
    assert set(found) == occurred == {key}
    assert found[key].startswith(
        "t.py:helper repeats numpy:convolve on identical input: 2 repeated calls in "
        "2 tests ("
    )
    assert "% of traced time; information only" in found[key]
    assert found[key].endswith(f"[{key}]")
    assert found[key].count("t.py:3<") == 3  # at most three call paths


def test_a_small_repeat_occurs_but_is_not_a_finding():
    calls = gate_rows(*[("t.py:f", "t.py:2", ("a",), "t1", 4095, 0.1)] * 2)
    found, occurred = tr.findings(calls, 4096)
    assert not found
    assert occurred == {"repeat:t.py:f -> numpy:convolve"}
    assert set(tr.findings(calls, 4095)[0]) == occurred


def test_the_original_call_is_chosen_by_function_whatever_the_order_read():
    calls = gate_rows(
        ("t.py:second", "t.py:9", ("a",), "t1", 8192, 0.1),
        ("t.py:first", "t.py:4", ("a",), "t1", 8192, 0.1),
    )
    want = {"repeat:t.py:second -> numpy:convolve"}
    assert set(tr.findings(calls)[0]) == want
    assert set(tr.findings(calls[::-1])[0]) == want


def test_timing_never_changes_the_findings():
    fast = gate_rows(*[("t.py:f", "t.py:2", ("a",), "t1", 8192, 0.0)] * 2)
    slow = gate_rows(*[("t.py:f", "t.py:2", ("a",), "t1", 8192, 9.0)] * 2)
    assert set(tr.findings(fast)[0]) == set(tr.findings(slow)[0])
    assert "0.0 ms, 0.0% of traced time" in next(iter(tr.findings(fast)[0].values()))


def test_a_call_with_no_project_frame_is_never_a_finding():
    calls = gate_rows(*[("?", "?", ("a",), "t1", 8192, 0.1)] * 2)
    assert tr.findings(calls) == ({}, set())


def test_the_innermost_project_function_is_recorded_by_qualified_name():
    tr.use(Path(__file__).resolve().parents[1] / "pyproject.toml")

    class Holder:  # pylint: disable=too-few-public-methods
        """Its method makes the call."""

        @staticmethod
        def run(values):
            return np.convolve(values, values[:4])

    with tr.Trace() as trace:
        Holder.run(signal(70))
    assert trace.calls[0].func == (
        "tests/test_trace.py:test_the_innermost_project_function_is_recorded_by_"
        "qualified_name.<locals>.Holder.run"
    )


def test_notices_list_shared_work_and_siblings():
    calls = rows(
        ("op", "", ("a",), "t1", "one", 0.1),
        ("op", "", ("a",), "t1", "two", 0.2),
        ("op", "n=8", ("c",), "t3", "", 0.1),
        ("op", "n=9", ("c",), "t3", "", 0.1),
    )
    text = tr.notices(calls)
    assert text.startswith("== shared")
    assert "by one, two" in text and "\n\n== siblings" in text
    assert tr.notices(rows(("op", "", ("a",), "t1", "", 0.1))) == ""


def test_the_report_shows_repeated_time_as_a_share_of_traced_time(tmp_path):
    calls = rows(("op", "", ("a",), "t", "", 0.1), ("op", "", ("a",), "t", "", 0.3))
    text = tr.report(str(written(tmp_path / "t.jsonl", calls)))
    assert "100.0 ms, 25.0% of traced time" in text


def test_paused_records_nothing_and_hands_children_nothing(pytester, monkeypatch):
    monkeypatch.setenv("PYSAYME_TRACE_CHILDREN", "1")
    tr.settings.cache_clear()
    config = pytester.parseconfig()
    trace = tr.start_run(config, str(pytester.path / "t.jsonl"))
    try:
        x = signal(71)
        with tr.paused():
            np.convolve(x, x[:4])
            assert "PYSAYME_TRACE_CHILD_OUTPUT" not in os.environ
        assert os.environ["PYSAYME_TRACE_CHILD_OUTPUT"]
        np.convolve(x, x[:4])
        assert [one.op for one in trace.calls] == ["numpy:convolve"]
        assert tr.current() is trace
    finally:
        tr.pytest_unconfigure(config)
    assert tr.current() is None
    with tr.paused():
        pass


def test_a_dump_makes_the_directory_it_writes_into(tmp_path):
    out = tmp_path / "deep" / "er" / "t.jsonl"
    x = signal(72)
    with tr.Trace(output=str(out)) as trace:
        np.convolve(x, x[:4])
    trace.dump()
    assert len(tr.read(str(out))) == 1


# -- attribution at the shared frame ----------------------------------------------------------

DSP = """
import numpy as np


def f(x):
    return np.convolve(x, x[:8])


def h(x):
    return np.fft.rfft(x)


def g_twice(x):
    first = h(x)
    return first, h(x)


def g_loop(x):
    return [h(x) for _ in range(2)]
"""

TESTS = """
import numpy as np

import attr_dsp

X = np.random.default_rng(0).standard_normal(1024)


def test_two_lines():
    attr_dsp.f(X)
    attr_dsp.f(X)


def test_one_line():
    for _ in range(2):
        attr_dsp.f(X)


def test_g_twice():
    attr_dsp.g_twice(X)


def test_g_loop():
    attr_dsp.g_loop(X)


def test_determinism():
    assert np.array_equal(attr_dsp.f(X), attr_dsp.f(X))
"""

TWO = "repeat:tests/test_attr.py:test_two_lines -> numpy:convolve"
ONE = "repeat:tests/test_attr.py:test_one_line -> numpy:convolve"
SAME = "repeat:tests/test_attr.py:test_determinism -> numpy:convolve"
G_TWICE = "repeat:attr_dsp.py:g_twice -> numpy.fft:rfft"
G_LOOP = "repeat:attr_dsp.py:g_loop -> numpy.fft:rfft"


def wide(path):
    return Config().wide(path)


@pytest.fixture(name="attributed")
def fixture_attributed(fresh, monkeypatch):
    """The calls of each test in `TESTS`, run under one trace, each test its own scope."""
    (fresh / "pyproject.toml").write_text("[tool.pysayme]\n", encoding="utf-8")
    (fresh / "attr_dsp.py").write_text(DSP, encoding="utf-8")
    (fresh / "tests").mkdir()
    (fresh / "tests" / "test_attr.py").write_text(TESTS, encoding="utf-8")
    for where in (fresh, fresh / "tests"):
        monkeypatch.syspath_prepend(str(where))
    for name in ("attr_dsp", "test_attr"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    importlib.invalidate_caches()
    tests = importlib.import_module("test_attr")
    tr.use(fresh / "pyproject.toml")
    with tr.Trace() as trace:
        for name in sorted(vars(tests)):
            if name.startswith("test_"):
                trace.scope = name
                getattr(tests, name)()
    assert all(one.exact for one in trace.calls)
    return calls_of(trace)


def test_repeats_are_keyed_at_the_shared_frame(attributed):
    found, occurred = tr.findings(attributed, wide=wide)
    assert set(found) == {G_TWICE, G_LOOP}
    assert occurred == {TWO, ONE, SAME, G_TWICE, G_LOOP}
    assert found[G_TWICE].startswith(
        "attr_dsp.py:g_twice repeats numpy.fft:rfft on identical input (made in "
        "attr_dsp.py:h): 1 repeated call in 1 test ("
    )


def test_test_driven_repeats_are_notices_unless_trace_tests(attributed):
    _, _, text = tr.judge(attributed, wide=wide)
    assert text.startswith(
        "3 test-driven repeats left out of the gate (the shared function is test "
        "code; trace-tests = true gates them), most first:\n"
    )
    for key in (TWO, ONE, SAME):
        assert f"       1  {key}" in text
    found = tr.findings(attributed, wide=wide, tests=True)[0]
    assert set(found) == {TWO, ONE, SAME, G_TWICE, G_LOOP}
    assert "(made in attr_dsp.py:f)" in found[ONE]
    assert "test-driven" not in tr.judge(attributed, wide=wide, tests=True)[2]


def test_without_test_paths_every_repeat_is_gated(attributed):
    assert len(tr.findings(attributed)[0]) == 5


def test_each_invocation_of_a_function_has_its_own_serial(fresh):
    """Calls of one function from one line, one after the other, are as many
    invocations, and a frame keeps its serial while it runs."""
    (fresh / "pyproject.toml").write_text("", encoding="utf-8")
    tr.use(fresh / "pyproject.toml")
    seen = []

    def inner():
        frame = sys._getframe()  # pylint: disable=protected-access
        seen.append(tr._serial(frame))  # pylint: disable=protected-access
        seen.append(tr._serial(frame))  # pylint: disable=protected-access

    with tr.Trace():
        for _ in range(4):
            inner()
    assert all(seen) and seen[::2] == seen[1::2] and len(set(seen)) == 4
    assert tr._serial(sys._getframe()) == 0  # pylint: disable=protected-access


POOL_JOBS = """
import numpy as np


def run(x):
    return np.convolve(x, x[:8])


def job(seed):
    x = np.random.default_rng(seed).standard_normal(1024)
    run(x)
    run(x)
    return seed


def job_once(seed):
    run(np.random.default_rng(seed).standard_normal(1024))
    return seed
"""

POOL_RUN = """
import multiprocessing, sys
from concurrent.futures import ProcessPoolExecutor
from pysayme import trace as tr
import pool_jobs

if __name__ == '__main__':
    with tr.Trace(output='t.jsonl', children=True) as trace:
        trace.scope = 'the test'
        context = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(2, mp_context=context) as pool:
            print(list(pool.map(getattr(pool_jobs, sys.argv[1]), map(int, sys.argv[2:]))))
"""


@pytest.mark.parametrize(
    "job, seeds, key",
    [
        ("job", ["1"], "repeat:pool_jobs.py:job -> numpy:convolve"),
        ("job_once", ["2", "2"], "repeat:pool_jobs.py:run -> numpy:convolve"),
    ],
)
def test_a_spawned_job_is_keyed_at_its_shared_frame(tmp_path, job, seeds, key):
    (tmp_path / "pool_jobs.py").write_text(POOL_JOBS, encoding="utf-8")
    (tmp_path / "run.py").write_text(POOL_RUN, encoding="utf-8")
    done = launch(
        [sys.executable, "run.py", job, *seeds],
        cwd=tmp_path,
        env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": f"{CHILD}{os.pathsep}{tmp_path}",
        },
    )
    assert done.returncode == 0, done.stdout + done.stderr
    calls = tr.read(str(tmp_path / "t.jsonl"))
    assert calls and all(one["exact"] for one in calls)
    assert set(tr.findings(calls)[0]) == {key}


def test_without_a_free_tool_id_repeats_keep_the_innermost_key(attributed, fresh):
    held = []
    for tool in range(6):
        try:
            sys.monitoring.use_tool_id(tool, "occupied")
        except ValueError:
            continue
        held.append(tool)
    tests = sys.modules["test_attr"]
    try:
        with tr.Trace() as trace:
            trace.scope = "test_g_loop"
            tests.test_g_loop()
    finally:
        for tool in held:
            sys.monitoring.free_tool_id(tool)
    calls = calls_of(trace)
    assert calls and not any(one["exact"] for one in calls)
    assert all(serial == 0 for one in calls for _, _, serial in one["stack"])
    found, _, text = tr.judge(calls)
    assert set(found) == {"repeat:attr_dsp.py:h -> numpy.fft:rfft"}
    assert text.count("sys.monitoring was not available") == 1
    assert attributed and fresh.exists()
    with tr.Trace():
        pass  # a free id again: monitoring resumes
    assert tr._MONITOR["tool"] is None  # pylint: disable=protected-access


def test_the_debugger_and_coverage_tool_ids_are_never_taken():
    # pylint: disable=protected-access
    before = {tool: sys.monitoring.get_tool(tool) for tool in (0, 1)}
    held = []
    for tool in range(2, 6):
        try:
            sys.monitoring.use_tool_id(tool, "occupied")
        except ValueError:
            continue
        held.append(tool)
    try:
        with tr.Trace():
            assert tr._MONITOR["tool"] is None
            assert {t: sys.monitoring.get_tool(t) for t in (0, 1)} == before
    finally:
        for tool in held:
            sys.monitoring.free_tool_id(tool)


def test_the_tool_id_is_held_only_while_a_trace_is_entered():
    # pylint: disable=protected-access
    with tr.Trace():
        tool = tr._MONITOR["tool"]
        assert sys.monitoring.get_tool(tool) == "pysayme.trace"
        with tr.Trace():
            assert tr._MONITOR["tool"] == tool
        assert tr._MONITOR["tool"] == tool
    assert tr._MONITOR["tool"] is None and sys.monitoring.get_tool(tool) is None


def test_many_small_repeats_are_a_notice(fresh):
    calls = gate_rows(*[("t.py:loop", "t.py:3", ("a",), "t1", 16, 0.001)] * 151)
    calls += gate_rows(*[("t.py:few", "t.py:9", ("b",), "t1", 16, 0.001)] * 50)
    found, occurred, text = tr.judge(calls)
    assert not found and len(occurred) == 2
    assert "== many repeats: at least 100 repeated calls on input under " in text
    assert "     150  repeat:t.py:loop -> numpy:convolve  (" in text
    assert "t.py:few" not in text
    assert fresh.exists()


@pytest.mark.parametrize("tests", [False, True])
def test_many_small_repeats_driven_by_tests_follow_trace_tests(tests):
    calls = gate_rows(
        *[("tests/test_t.py:helper", "tests/test_t.py:3", ("a",), "t1", 16, 0.1)] * 301
    )
    calls += gate_rows(
        *[("pkg/lib.py:loop", "pkg/lib.py:5", ("b",), "t1", 16, 0.1)] * 101
    )
    _, occurred, text = tr.judge(
        calls, wide=lambda path: path.startswith("tests/"), tests=tests
    )
    assert "repeat:tests/test_t.py:helper -> numpy:convolve" in occurred
    many = text.partition("== many repeats")[2]
    assert "     100  repeat:pkg/lib.py:loop -> numpy:convolve  (" in many
    assert ("tests/test_t.py:helper" in many) is tests


def test_the_start_callback_numbers_project_code_and_silences_libraries():
    # pylint: disable=protected-access
    tr._monitored_file.cache_clear()
    before = dict(tr._invocations())
    assert tr._started(json.dumps.__code__, 0) is sys.monitoring.DISABLE
    assert tr._started(signal.__code__, 0) is None
    assert tr._invocations() != before
    assert tr._started(None, 0) is None  # a fault is swallowed
    tr._monitored_file.cache_clear()


def test_two_watchers_get_distinct_tool_ids_and_release_frees_them():
    first = tr.claim_tool("pysayme.one")
    second = tr.claim_tool("pysayme.two")
    try:
        assert first is not None and second is not None and first != second
        assert {first, second} <= set(tr.TOOL_IDS) and not {0, 1} & {first, second}
        assert sys.monitoring.get_tool(first) == "pysayme.one"
        assert tr.TOOLS[second] == "pysayme.two"
        with tr.Trace():  # a third watcher in the same process
            tool = tr._MONITOR["tool"]  # pylint: disable=protected-access
            assert tool not in (first, second, None)
    finally:
        tr.release_tool(first)
        tr.release_tool(second)
    assert sys.monitoring.get_tool(first) is None and first not in tr.TOOLS
    assert sys.monitoring.get_tool(second) is None
    again = tr.claim_tool("pysayme.again")
    assert again == first  # the first in order is free again
    tr.release_tool(again)
    tr.release_tool(again)  # twice, or None, or an id pysayme does not hold: nothing
    tr.release_tool(None)


def test_no_tool_id_is_claimed_when_every_one_is_taken():
    held = [tr.claim_tool(f"pysayme.{n}") for n in range(len(tr.TOOL_IDS))]
    try:
        assert None not in held and tr.claim_tool("pysayme.more") is None
    finally:
        for tool in held:
            tr.release_tool(tool)
    assert not tr.TOOLS


def test_the_sole_counts_are_measured():
    # pylint: disable=protected-access,unused-variable
    def frame():
        own = np.ones(4)
        view = np.ones(8)[1:]
        counts = {}
        for name, one in list(sys._getframe().f_locals.items()):
            if name in ("own", "view"):
                counts[name] = sys.getrefcount(one)
            if name == "view":
                base = one.base
                counts["base"] = sys.getrefcount(base)
                del base
        return counts, own

    counts = frame()[0]
    assert counts == {"own": tr.SOLE, "view": tr.SOLE, "base": tr.SOLE_BASE}
    assert tr.sole_counts() == (tr.SOLE, tr.SOLE_BASE)


def test_holders_counts_the_references_that_hold_an_object():
    # Counted outside each assert: its rewriting holds what it evaluates.
    base = np.ones(100)
    views = [(base[1:], 0), (base[2:], 1)]
    got = tr.holders(views[0][0].base)
    assert got == 3  # two views and the name `base`
    del base
    got = tr.holders(views[0][0].base)
    assert got == 2
    box = [object()]
    got = tr.holders(box[0])
    assert got == 1


def test_swap_and_export_restore_what_they_found(monkeypatch):
    monkeypatch.setenv("PYSAYME_T_OLD", "old")
    monkeypatch.delenv("PYSAYME_T_NEW", raising=False)
    monkeypatch.setenv("PYTHONPATH", "elsewhere")
    saved = tr.swap({"PYSAYME_T_OLD": "1", "PYSAYME_T_NEW": "2"})
    assert (os.environ["PYSAYME_T_OLD"], os.environ["PYSAYME_T_NEW"]) == ("1", "2")
    assert os.environ["PYTHONPATH"] == "elsewhere"
    tr.restore(saved)
    assert os.environ["PYSAYME_T_OLD"] == "old" and "PYSAYME_T_NEW" not in os.environ
    saved = tr.export({"PYSAYME_T_NEW": "3"})
    child = os.environ["PYTHONPATH"].split(os.pathsep)
    assert child[1:] == ["elsewhere"] and child[0].endswith("_child")
    tr.restore(saved)
    assert os.environ["PYTHONPATH"] == "elsewhere" and "PYSAYME_T_NEW" not in os.environ


def test_cross_scope_report_keeps_the_differing_argument(tmp_path, capsys):
    x = signal()
    with tr.Trace() as trace:
        for scope, n in (("first", 64), ("second", 64), ("third", 128)):
            trace.scope = scope
            np.fft.fft(x, n)
    path = str(tmp_path / "calls")
    trace.dump(path)
    argv = ["report", path, "--cross-tests"]
    assert tr.main(argv + ["--json"]) == 0
    groups = json.loads(capsys.readouterr().out)["cross_tests"]
    exact, related = sorted(groups, key=lambda row: row["count"])
    assert exact["scopes"] == ["first", "second"]
    assert exact["argument"] is None
    assert related["variants"] == ["n=128", "n=64"]
    assert related["saving_s"] == 0
    assert tr.main(argv) == 0
    assert "vary n " in capsys.readouterr().out


def test_cross_scope_excludes_collection_and_distinguishes_two_changes():
    with tr.Trace() as trace:
        for scope, n, axis in (
            ("collect:mod", 64, 0),
            ("first", 64, 0),
            ("second", 128, -1),
        ):
            trace.scope = scope
            np.fft.fft(signal(), n, axis)
    assert not tr.cross_tests(calls_of(trace))


def test_ndimage_filters_trace_only_the_outer_operation():
    from scipy import ndimage  # pylint: disable=import-outside-toplevel

    x = signal()
    with tr.Trace() as trace:
        for _ in range(2):
            ndimage.gaussian_filter1d(x, 1)
            ndimage.gaussian_filter(x, 1)
            ndimage.sobel(x)
    assert len(trace.calls) == 6
    assert duplicates_of(trace) == {
        ("scipy.ndimage:gaussian_filter1d", 2),
        ("scipy.ndimage:gaussian_filter", 2),
        ("scipy.ndimage:sobel", 2),
    }


def test_matching_ffts_share_a_repeat_across_libraries():
    from scipy import fft  # pylint: disable=import-outside-toplevel

    x = signal()
    with tr.Trace() as trace:
        np.fft.fft(a=x)
        fft.fft(x.copy(), workers=1, norm="backward")
        fft.fft(x, norm="ortho")
        np.fft.rfft(x)
        fft.fft(x, n=128)
    op = "numpy.fft:fft / scipy.fft:fft"
    assert duplicates_of(trace) == {(op, 2)}
    calls = calls_of(trace)
    assert any(key.endswith(op) for key in tr.findings(calls, min_bytes=0)[0])
    calls[1]["scope"] = "second"
    assert [row["op"] for row in tr.cross_tests(calls) if not row["argument"]] == [op]
    calls[1]["scope"] = calls[0]["scope"]
    calls[1]["fft_dtype"] = "<c8"
    assert not tr.analyse(calls)[0]


def test_untraced_library_time_is_separate_from_repeats(tmp_path):
    from scipy import ndimage  # pylint: disable=import-outside-toplevel

    x = signal()
    path = str(tmp_path / "tr.jsonl")
    for _ in range(2):
        with tr.Trace() as trace:
            np.sum(x)
            ndimage.zoom(x, 2, order=1)
            np.fft.fft(x)
        trace.dump(path)
    assert [row["op"] for row in tr.read(path)] == ["numpy.fft:fft"] * 2
    data = tr.analysis([path])
    assert data["calls"] == 2
    timings = data["untraced"]
    assert {row["op"]: row["calls"] for row in timings} == {
        "numpy:sum": 2,
        "scipy.ndimage:zoom": 2,
    }
    assert timings[0]["seconds"] >= timings[1]["seconds"] > 0
    assert tr.analysis([path], top=1)["untraced"] == timings[:1]
    assert "library calls seen but not traced" in tr.report(path)


def test_unkeyable_method_names_argument_in_gate_and_report(project, tmp_path):
    tr.use(Path(__file__).resolve().parents[1] / "pyproject.toml")

    class Processor:  # pylint: disable=too-few-public-methods
        """A receiver with an opaque attribute."""

        def __init__(self):
            self.lock = threading.Lock()

        def run(self, value):
            return value

    project.Processor = Processor
    project.named("Processor.run")
    with tr.Trace() as trace:
        receiver = Processor()
        for _ in range(2):
            assert receiver.run(1) == 1
    found, occurred, notice = tr.judge(calls_of(trace))
    assert not found and not occurred
    kind = type(receiver.lock)
    detail = f"self.lock ({kind.__module__}.{kind.__name__})"
    assert f"2 calls  proj:Processor.run  argument {detail}" in notice
    path = str(tmp_path / "trace.jsonl")
    trace.dump(path)
    assert notice in tr.report(path)
    assert tr.analysis([path])["unkeyable_calls"][0]["argument"] == detail


def test_project_method_keys_include_slots_and_instance_arrays(project):
    tr.use(Path(__file__).resolve().parents[1] / "pyproject.toml")

    class ArrayProcessor:  # pylint: disable=too-few-public-methods
        """A stateful receiver with both kinds of storage."""

        __slots__ = ("gain", "values", "__dict__")

        def __init__(self, gain):
            self.gain = gain
            self.values = np.arange(8, dtype=np.int32)

        def run(self):
            return self.values * self.gain

    project.ArrayProcessor = ArrayProcessor
    project.named("ArrayProcessor.run")
    with tr.Trace() as trace:
        receiver = ArrayProcessor(2)
        receiver.run()
        ArrayProcessor(2).run()
        receiver.gain = 3
        receiver.run()
        receiver.values[0] = 5
        receiver.run()
        vars(receiver)["loop"] = receiver
        receiver.run()
        del vars(receiver)["loop"]
        vars(receiver)[1] = "bad"
        receiver.run()
    assert duplicates_of(trace) == {("proj:ArrayProcessor.run", 2)}
    assert [call.nbytes for call in trace.calls[:4]] == [receiver.values.nbytes] * 4
    cycle, invalid = trace.calls[4:]
    assert cycle.unkeyable_argument.startswith("self.loop.")
    assert invalid.unkeyable_argument == f"self ({__name__}.ArrayProcessor)"


def test_unkeyable_outer_keeps_nested_repeats(project, tmp_path):
    class Plain:  # pylint: disable=too-few-public-methods
        """An opaque receiver."""

        def outer(self, values):
            return project.inner(values)

    project.Plain = Plain
    project.inner = lambda values: np.sort(values, axis=0)
    project.named("Plain.outer", "inner")
    with tr.Trace() as trace:
        for _ in range(2):
            Plain().outer(np.arange(10, dtype=np.int32))
    assert duplicates_of(trace) == {("proj:inner", 2)}
    assert [call.op for call in trace.calls] == ["proj:inner", "proj:Plain.outer"] * 2
    inner_time = sum(call.seconds for call in trace.calls[::2])
    path = str(tmp_path / "trace.jsonl")
    trace.dump(path)
    assert tr.analysis([path])["traced_s"] == inner_time

    tr.use(Path(__file__).resolve().parents[1] / "pyproject.toml")
    with tr.Trace() as trace:
        for _ in range(2):
            Plain().outer(np.arange(10, dtype=np.int32))
    assert duplicates_of(trace) == {("proj:Plain.outer", 2)}
    assert len(trace.calls) == 2


@pytest.mark.parametrize(
    "make",
    [
        lambda n: logging.Logger(str(n)),
        lambda n: {n, "x"},
        lambda n: frozenset((n, "x")),
        lambda n: datetime.datetime(2026, 1, 1, fold=n),
        lambda n: functools.partial(pow, 2, exp=n),
        lambda n: [n].count,
        lambda n: collections.UserDict(a=n),
        lambda n: collections.UserDict({n: np.arange(3, dtype=np.int32)}),
    ],
)
def test_trace_common_values(project, make):
    project.named("use").use = lambda value: 0
    with tr.Trace() as trace:
        project.use(make(0))
        project.use(make(1))
        project.use(make(0))
    assert not any(call.unkeyable for call in trace.calls)
    assert duplicates_of(trace) == {("proj:use", 2)}


def test_bound_methods_with_standard_bases(project):
    tr.use(Path(__file__).resolve().parents[1] / "pyproject.toml")
    item = typing.TypeVar("item")

    class Interface(typing.Protocol):  # pylint: disable=too-few-public-methods
        """Project protocol for processors."""

        def run(self): ...

    class Processor(
        abc.ABC, Interface, typing.Generic[item]
    ):  # pylint: disable=too-few-public-methods
        """Generic implementation carrying instance state."""

        def __init__(self, value):
            self.value = value

        def run(self):
            return self.value

    project.named("use").use = lambda method: 0
    with tr.Trace() as trace:
        for n in (1, 2, 1):
            project.use(Processor[int](n).run)
    assert duplicates_of(trace) == {("proj:use", 2)}


@pytest.mark.parametrize("base", [dict, list, set, tuple, frozenset])
def test_container_state_is_part_of_the_call(project, base):
    class Tagged(base):  # pylint: disable=too-few-public-methods
        """Container carrying metadata."""

    project.named("use").use = lambda value: value.tag
    with tr.Trace() as trace:
        item = Tagged()
        for tag in ("a", "b", "a"):
            item.tag = tag
            assert project.use(item) == tag
    assert duplicates_of(trace) == {("proj:use", 2)}
    assert trace.calls[0].params != trace.calls[1].params


@pytest.mark.parametrize(
    "left, right",
    [
        (collections.defaultdict(int), collections.defaultdict(list)),
        (collections.ChainMap({"x": 1}, {"x": 2}), collections.ChainMap({"x": 1})),
        ({"x": 1, "y": 2}, {"y": 2, "x": 1}),
        (collections.OrderedDict(x=1, y=2), collections.OrderedDict(y=2, x=1)),
    ],
)
def test_mapping_semantics_survive_trace(project, left, right):
    project.named("use").use = lambda value: (len(value),)
    with tr.Trace() as trace:
        for value in (left, right, left):
            project.use(value)
    assert duplicates_of(trace) == {("proj:use", 2)}
    assert trace.calls[0].params != trace.calls[1].params


def test_lazy_mappings_are_never_read(project):
    reads = []

    class Lazy(collections.abc.Mapping):
        """Mapping whose contents must stay untouched."""

        def __getitem__(self, key):
            reads.append(key)
            raise KeyError(key)

        def __len__(self):
            reads.append("length")
            return 1

        def __iter__(self):
            reads.append("iterate")
            return iter(["secret"])

    project.named("use").use = lambda obj: obj[0]
    with tr.Trace() as trace:
        project.use([Lazy()])
        project.use([os.environ])
    assert not reads
    assert trace.calls[0].unkeyable_argument == f"obj[0] ({__name__}.Lazy)"
    assert trace.calls[1].unkeyable_argument.startswith("obj[0] (os._Environ)")


def test_private_state_and_sibling_projection(project, tmp_path):
    @dataclasses.dataclass
    class Options:
        """Stored input with extra state beyond the declared fields."""

        size: int

    project.named("use").use = lambda x, options, mode: mode
    x = np.arange(10, dtype=np.int32)
    opts = Options(3)
    vars(opts)["metadata"] = {"private-key": b"private-bytes"}
    with tr.Trace() as trace:
        for token in ("private-token", "another-token"):
            vars(opts)["token"] = token
            project.use(x, opts, "fixed-mode")
    path = tmp_path / "trace.jsonl"
    trace.dump(str(path))
    report = tr.report(str(path))
    for secret in (
        "private-key",
        "private-bytes",
        "private-token",
        "another-token",
        "fixed-mode",
    ):
        assert secret not in path.read_text() and secret not in report
    assert "options.token=" in report and "mode=" not in report
    assert "options.size" not in report and "metadata" not in report
    assert not tr.analysis([str(path)])["duplicates"]
