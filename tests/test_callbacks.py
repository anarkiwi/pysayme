"""The watches' ``sys.monitoring`` callbacks, called as the interpreter calls them: from
the frame of the project function the event is about. A coverage tracer sees nothing run
inside a callback the interpreter makes, so each is driven here by project code that
reports its own events."""

# pylint: disable=protected-access
import dis
import json
import sys
import threading
import tracemalloc
import types

import numpy as np
import pytest

from pysayme import arrays, copies, peak, probes, trace

PROJECT = """
import sys

import numpy as np


def lean(x):
    return float(x.sum())


def padded(watch, x):
    code = sys._getframe().f_code
    watch.started(code, 0)
    wide = np.pad(x, 1 << 18)
    out = float(wide.sum())
    del wide
    watch.returned(code, 0, out)
    return out


def outer(watch, x):
    code = sys._getframe().f_code
    watch.started(code, 0)
    out = padded(watch, x)
    watch.returned(code, 0, out)
    return out


def keeps(watch, x):
    code = sys._getframe().f_code
    watch.started(code, 0)
    out = np.pad(x, 1 << 18)
    watch.returned(code, 0, out)
    return out


def unwinds(watch, x):
    code = sys._getframe().f_code
    watch.started(code, 0)
    wide = np.pad(x, 1 << 18)
    watch.unwound(code, 0, ValueError("no"))
    return wide.size


def enters(watch):
    watch.started(sys._getframe().f_code, 0)


def leaves(watch):
    return watch.returned(sys._getframe().f_code, 0, None)


def left_open(watch):
    enters(watch)
    return leaves(watch)


def focused(watch, x):
    code = sys._getframe().f_code
    watch.started(code, 0)
    watch.called(code, 0, np.zeros, None)  # the call
    held = np.zeros(x.size * 16)  # the block
    watch.c_returned(code, 0, np.zeros, None)
    watch.called(code, 0, lean, x)
    watch.any_returned(code, 0, None)
    watch.returned(code, 0, None)
    return held


def wrapped(watch, x):
    code = sys._getframe().f_code
    watch.started(code, 0)
    watch.called(code, 0, np.asarray, None)  # the wrapper
    watch.called(code, 0, np.zeros, None)  # the wrapped
    held = np.zeros(x.size * 16)
    watch.c_returned(code, 0, np.zeros, None)
    watch.c_returned(code, 0, np.asarray, None)
    watch.unwound(code, 0, None)
    return held


def dropped(watch, x):
    code = sys._getframe().f_code
    watch.started(code, 0)
    held = np.zeros(x.size * 16)
    watch.lost()
    watch.returned(code, 0, None)
    return held


def counted(watch, given):
    out = np.zeros(given.size, dtype=np.int64)
    watch.returned(sys._getframe().f_code, 0, out)
    return out


def kernelled(watch, kernel, n):
    code = sys._getframe().f_code
    watch.called(code, 0, kernel, n)  # the kernel
    out = np.zeros(n)
    watch.returned(code, 0, out)
    return out


def spectrum(watch, x):
    out = np.abs(np.fft.rfft(x))
    watch.returned(sys._getframe().f_code, 0, out)
    return out


def loudest(watch, x):
    return int(np.argmax(spectrum(watch, x)))


def passed_on(watch, x):
    watch.returned(sys._getframe().f_code, 0, x)
    return x


def hands(watch, x):
    return passed_on(watch, x).size


def widened(watch, method, tensor, kind, at):
    code = sys._getframe().f_code
    watch.called(code, at, method, tensor)
    out = tensor.to(kind)
    watch.returned(code, at, method, tensor)
    return out


def converts(watch, x, how):
    code = sys._getframe().f_code
    watch.called(code, how, np.ndarray.astype, x)
    out = x.astype(np.float32)
    watch.returned(code, how, np.ndarray.astype, x)
    return out
"""

PAD = 8 * ((1 << 16) + 2 * (1 << 18))


def line(marker):
    """``proj.py:N`` of the line of `PROJECT` that ends with the comment `marker`."""
    (at,) = [n for n, text in enumerate(PROJECT.splitlines(), 1) if marker in text]
    return f"proj.py:{at}"


@pytest.fixture(name="project")
def fixture_project(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.pysayme]\n")
    (tmp_path / "proj.py").write_text(PROJECT)
    return tmp_path


@pytest.fixture(name="x")
def fixture_x():
    return np.ones(1 << 16)


def calls(survey):
    return [r for r in survey.records() if r["kind"] == "call"]


def test_the_survey_records_what_a_call_held_and_the_callee_it_peaked_in(here, x):
    survey = peak.Survey(1 << 20)
    survey.scope = "t::outer"
    tracemalloc.start(1)
    assert here.outer(survey, x) == x.size
    inner, outer = calls(survey)
    assert (inner["func"], outer["func"]) == ("proj.py:padded", "proj.py:outer")
    assert inner["test"] == "t::outer" and inner["given"] == x.nbytes
    assert inner["excess"] >= PAD and inner["made"] == 0
    assert inner["over"] == inner["excess"] - x.nbytes
    assert inner["within"] is None and outer["within"] == "proj.py:padded"
    assert outer["excess"] >= inner["excess"]
    assert abs(inner["kept"]) < 1 << 19 and not inner["imported"]
    assert not survey.stack


def test_the_survey_counts_a_returned_array_as_made_not_kept(here, x):
    survey = peak.Survey(1 << 20)
    tracemalloc.start(1)
    out = here.keeps(survey, x)
    (call,) = calls(survey)
    assert call["made"] == out.nbytes == PAD
    assert call["excess"] >= PAD and call["over"] < 1 << 19
    assert abs(call["kept"]) < 1 << 19


def test_the_survey_records_a_call_that_raised_and_none_under_the_floor(here, x):
    survey = peak.Survey(1 << 20)
    tracemalloc.start(1)
    assert here.unwinds(survey, x) > x.size
    (call,) = calls(survey)
    assert call["func"] == "proj.py:unwinds" and call["excess"] >= PAD
    quiet = peak.Survey(1 << 30)
    here.padded(quiet, x)
    assert not calls(quiet)
    totals = [r for r in quiet.records() if r["kind"] == "totals"]
    assert [(r["func"], r["calls"], r["input"]) for r in totals] == [
        ("proj.py:padded", 1, x.nbytes)
    ]


def test_the_survey_leaves_alone_other_code_other_threads_and_lost_frames(here, x):
    survey = peak.Survey(1 << 20)
    tracemalloc.start(1)
    code = json.dumps.__code__
    assert survey.started(code, 0) is sys.monitoring.DISABLE
    assert survey.returned(code, 0, None) is sys.monitoring.DISABLE
    other = threading.Thread(target=here.outer, args=(survey, x))
    other.start()
    other.join()
    assert not calls(survey) and not survey.stack
    assert here.leaves(survey) is None  # no call open
    assert here.left_open(survey) is None  # the open call is another frame's
    assert not survey.stack and not calls(survey)


def test_the_survey_measures_no_call_open_while_tracing_was_stopped(here, x):
    survey = peak.Survey(1 << 20)
    survey.scope = "t::stops"
    tracemalloc.stop()
    here.padded(survey, x)
    assert not calls(survey)
    assert survey.guard.lines() == [
        {"kind": "tracemalloc", "test": "t::stops", "did": ["stopped"]}
    ]
    tracemalloc.start(1)
    here.padded(survey, x)
    assert [c["func"] for c in calls(survey)] == ["proj.py:padded"]


@pytest.fixture(name="focus")
def fixture_focus(here):
    """What makes a `peak.Focus` of a function of `here`: its inner tool id claimed, so
    the events `started` turns on reach no callback, and tracing as a focus starts it.
    """
    made = []

    def make(name, **kw):
        focus = peak.Focus(f"proj.py:{name}", **kw)
        focus.inner = trace.claim_tool("pysayme.peak-focus")
        assert focus.inner is not None
        made.append(focus)
        return focus, getattr(here, name)

    tracemalloc.start(peak.FRAMES)
    yield make
    for focus in made:
        trace.release_tool(focus.inner)


def test_a_focus_names_the_line_that_held_the_block_and_the_c_call_that_made_it(
    focus, x
):
    watch, focused = focus("focused")
    watch.scope = "t::focused"
    held = focused(watch, x)
    best = watch.best
    assert best["func"] == "proj.py:focused" and not best["repeat"]
    assert best["excess"] >= held.nbytes and best["high"] >= held.nbytes
    place, within, size = best["live"][0]
    assert (place, within) == (line("# the block"), "") and size >= held.nbytes
    assert best["keys"][place].startswith(place + "#")
    (peaked,) = best["c_peaks"]
    assert peaked[:2] == [line("# the call"), "zeros"] and peaked[2] >= held.nbytes
    assert sys.monitoring.get_events(watch.inner) == 0  # off again at the return
    del held
    focused(watch, x)
    assert watch.best["repeat"] and len(watch.pools) == 2


def test_a_focus_prefers_a_call_of_the_size_the_survey_ranked(focus, x):
    watch, focused = focus("focused", given=x.nbytes)
    focused(watch, x[:1024])
    small = watch.best
    focused(watch, x)
    assert watch.best is not small and watch.best["excess"] > small["excess"]
    focused(watch, x[:1024])
    focused(watch, x[:1024])
    assert watch.best["excess"] >= 16 * x.nbytes  # still the call the survey ranked


def test_a_focus_charges_a_c_call_s_peak_to_the_call_inside_it(focus, x):
    watch, wrapped = focus("wrapped")
    wrapped(watch, x)
    assert [p[:2] for p in watch.best["c_peaks"]] == [[line("# the wrapped"), "zeros"]]


def test_a_focus_watches_its_function_alone_on_the_main_thread(focus, x):
    watch, focused = focus("focused")
    code = json.dumps.__code__
    assert watch.started(code, 0) is sys.monitoring.DISABLE
    assert watch.returned(code, 0, None) is sys.monitoring.DISABLE
    other = threading.Thread(target=focused, args=(watch, x))
    other.start()
    other.join()
    assert watch.best is None and not watch.depth
    lost, dropped = focus("dropped")
    dropped(lost, x)
    assert lost.best is None  # the test cleared the traces under the call


def test_the_arrays_watch_measures_what_a_project_function_returned(here, x):
    watch = arrays.Watch(floor=64)
    watch.facts.scope = "t::counted"
    here.counted(watch, x.astype(np.float32))
    (row,) = [r for r in watch.records() if r["kind"] == "array"]
    assert (row["func"], row["index"], row["dtype"]) == ("proj.py:counted", -1, "<i8")
    assert row["calls"] == 1 and row["tests"] == {"t::counted": x.size * 8}
    other = threading.Thread(target=here.counted, args=(watch, x))
    other.start()
    other.join()
    (combined,) = [r for r in watch.records() if r["kind"] == "array"]
    assert combined["calls"] == 2
    assert combined["tests"] == {"t::counted": 2 * x.size * 8}


def test_the_arrays_watch_notes_a_numba_kernel_at_the_line_that_called_it(
    here, monkeypatch
):
    class Dispatcher:  # pylint: disable=too-few-public-methods
        """What ``@njit`` makes, as the watch reads it."""

        def __init__(self, py_func):
            self.py_func = py_func

    stand_in = types.ModuleType("numba.core.dispatcher")
    stand_in.Dispatcher = Dispatcher
    watch = arrays.Watch(floor=64)
    code = here.kernelled.__code__
    assert watch.called(code, 0, here.lean, 0) is sys.monitoring.DISABLE  # no numba
    monkeypatch.setitem(sys.modules, "numba.core.dispatcher", stand_in)
    assert watch.called(code, 0, here.lean, 0) is sys.monitoring.DISABLE
    kernel = Dispatcher(here.lean)
    assert watch.called(json.dumps.__code__, 0, kernel, 0) is sys.monitoring.DISABLE
    assert watch.kernel(Dispatcher(None)) == "Dispatcher"
    here.kernelled(watch, kernel, 1 << 10)
    rows = watch.records()
    (noted,) = [r for r in rows if r["kind"] == "kernel"]
    assert (noted["func"], noted["kernel"]) == ("proj.py:kernelled", "proj.py:lean")
    assert noted["calls"] == 1 and noted["line"].startswith(line("# the kernel") + "#")
    (row,) = [r for r in rows if r["kind"] == "array"]
    assert row["kernel"] == ["proj.py:lean"] and not watch.calling


def test_the_probes_watch_notes_own_arrays_returned_to_project_callers(here):
    x = np.sin(np.arange(4096) * 2 * np.pi * 40 / 4096)
    watch = probes.Watch(min_bytes=4096)
    assert here.loudest(watch, x) == 40
    assert watch.candidates == {
        ("proj.py:spectrum", -1): {
            "bytes": 2049 * 8, "dtype": "<f8", "ndim": 1, "shape": (2049,), "first": 0
        }
    }  # fmt: skip
    assert [p[0] for p in watch.prints] == ["proj.py:spectrum"]
    here.spectrum(watch, x)  # returned to this test, no project caller
    assert here.hands(watch, x) == x.size  # the caller's own array, passed on
    assert len(watch.prints) == 3 and len(watch.candidates) == 1
    small = probes.Watch(min_bytes=1 << 20)
    here.loudest(small, x)
    assert not small.candidates


def test_the_probes_watch_changes_its_target_s_return(here):
    x = np.sin(np.arange(4096) * 2 * np.pi * 40 / 4096)
    target = probes.Watch(("proj.py:spectrum", -1, "void@zero"))
    assert here.loudest(target, x) == 0  # the spectrum zeroed as it returned
    assert target.applied == 1 and not target.candidates
    elsewhere = probes.Watch(("proj.py:spectrum", 0, "void@zero"))
    assert here.loudest(elsewhere, x) == 40
    assert elsewhere.applied == 0


def test_the_copies_watch_reads_no_dtype_it_cannot_and_measures_only_while_tracing(
    here, x
):
    watch = copies.Watch()
    tracemalloc.start(1)
    here.converts(watch, x, 10**6)  # no source at the offset: the dtype is unread
    other = threading.Thread(target=here.converts, args=(watch, x, 10**6))
    other.start()
    other.join()
    assert len(watch.facts.lines) == 1
    key, got = next(iter(watch.facts.lines.items()))
    assert key[1:] == ("proj.py:converts", "ndarray.astype", "<f8", "?", "same")
    assert got["calls"] == 1 and got["copied"] >= x.nbytes // 2
    tracemalloc.stop()
    here.converts(watch, x, 10**6)
    assert got["calls"] == 1 and not watch.open
    assert watch.returned(here.converts.__code__, 0, None, None) is None


def test_the_copies_watch_works_out_a_torch_copy_from_the_call_s_arguments(here):
    torch = pytest.importorskip("torch")
    watch = copies.Watch()
    watch.resume()
    tensor = torch.ones(1 << 10, dtype=torch.float32)
    method = type(tensor).to
    loads = [i for i in dis.get_instructions(here.widened) if i.argval == "to"]
    at = next(
        i.offset
        for i in dis.get_instructions(here.widened)
        if i.offset > loads[0].offset and i.opname.startswith("CALL")
    )
    assert here.widened(watch, method, tensor, torch.float64, at).dtype == torch.float64
    here.widened(watch, method, tensor, torch.float32, at)
    rows = [r for r in watch.records() if r["kind"] == "copy"]
    assert [(r["callable"], r["from"], r["to"], r["copied"]) for r in rows] == [
        ("Tensor.to", "<f4", "<f4", 0),
        ("Tensor.to", "<f4", "<f8", 8 << 10),
    ]
    assert all(r["func"] == "proj.py:widened" and r["calls"] == 1 for r in rows)
    assert {r["bytes_from"] for r in rows} == {"shape"}


def test_a_test_that_traces_under_a_watch_sees_its_own_numbers(here, x):
    survey = peak.Survey(1 << 20)
    survey.scope = "t::own"
    guard, own = survey.guard, tracemalloc.start
    tracemalloc.start(1)
    guard.install()
    try:
        before = np.ones(1 << 18)
        assert tracemalloc.get_traced_memory()[0] >= before.nbytes
        tracemalloc.start()
        block = np.ones(1 << 17)
        current, high = tracemalloc.get_traced_memory()
        assert block.nbytes <= current < before.nbytes and high >= current
        here.padded(survey, x)  # the survey resets the peak on its way
        del block
        current, high = tracemalloc.get_traced_memory()
        assert current < 1 << 19 and high >= PAD
        tracemalloc.clear_traces()
        assert max(tracemalloc.get_traced_memory()) < 1 << 19
        tracemalloc.stop()
        assert tracemalloc.is_tracing()  # the watch goes on
        tracemalloc.stop()
        assert not tracemalloc.is_tracing()
        tracemalloc.start(3)
        assert tracemalloc.get_traceback_limit() == 3
    finally:
        guard.uninstall()
    assert tracemalloc.start is own
    assert guard.lines() == [
        {
            "kind": "tracemalloc",
            "test": "t::own",
            "did": [
                "clear_traces",
                "start (already tracing)",
                "stop",
                "stop (kept tracing)",
            ],
        }
    ]


@pytest.mark.parametrize(
    "make, frames",
    [
        (lambda: peak.Survey(1 << 20), 1),
        (lambda: peak.Focus("proj.py:padded"), peak.FRAMES),
        (copies.Watch, 1),
    ],
    ids=["survey", "focus", "copies"],
)
def test_a_watch_gives_back_the_tracing_it_took(make, frames):
    assert not tracemalloc.is_tracing()
    watch = make()
    assert watch.start()
    try:
        assert tracemalloc.get_traceback_limit() == frames
        tracemalloc.stop()  # a test's own stop, behind the guard: the watch goes on
        watch.resume()
        assert tracemalloc.get_traceback_limit() == frames
    finally:
        watch.stop()
    assert not tracemalloc.is_tracing()  # it started the tracing: it stops it
    tracemalloc.start(2)
    try:
        watch = make()
        assert watch.start()
        watch.stop()
        assert tracemalloc.is_tracing()  # tracing that ran before it is left running
    finally:
        tracemalloc.stop()
