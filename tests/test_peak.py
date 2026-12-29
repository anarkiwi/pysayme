"""Per-invocation peak memory, and the lines (in dependencies too) that held it."""

# pylint: disable=protected-access
import functools
import os
import sys

import pytest

import numpy as np

from conftest import launch
from pysayme import churn, peak, policy, trace
from pysayme.policy import Policy
from pysayme import cli
from pysayme.cli import _flags

PROJECT = """
import numpy as np

def padded(x):
    wide = np.pad(x, 1 << 18)
    return float(wide.sum())

def convolved(x):
    return float(np.convolve(x, x[:8]).max())

def lean(x):
    return float(x.sum())

def outer(x):
    return padded(x) + lean(x)
"""

TESTS = """
import numpy as np
from proj import outer, convolved

def test_outer():
    assert outer(np.ones(1 << 16)) > 0

def test_convolved():
    assert convolved(np.ones(1 << 18)) == 8.0
"""


def _run(tmp_path, out, focus=None, test="tests"):
    env = {
        **os.environ,
        peak.ENV: str(out),
        peak.ENV + "_MIN_BYTES": str(1 << 20),
        "PYTHONPATH": str(tmp_path),
    }
    env.pop(peak.FOCUS, None)
    if focus:
        env[peak.FOCUS] = focus
    done = launch(
        [sys.executable, "-m", "pytest", "-p", "pysayme.peak", "-p", "no:pysayme",
         "-p", "no:cacheprovider", "-q", "-o", "addopts=", test],
        cwd=tmp_path, env=env,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    return peak.read(out) if focus else churn.load(out)


def ranked(facts, top=0, **rules):
    return policy.ranked(facts, Policy(top=top, **rules))


@pytest.fixture(name="project")
def fixture_project(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.pysayme]\n")
    (tmp_path / "proj.py").write_text(PROJECT)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_proj.py").write_text(TESTS)
    return tmp_path


def test_the_survey_ranks_calls_by_what_they_hold_beyond_inputs_and_result(project):
    rows = ranked(_run(project, project / "s.jsonl"))
    by = {r["func"]: r for r in rows}
    assert "proj.py:lean" not in by
    padded = by["proj.py:padded"]
    assert padded["over"] > 4e6 and padded["given"] == 1 << 19 and padded["made"] == 0
    assert padded["test"] == "tests/test_proj.py::test_outer"
    assert "proj.py:outer" not in by  # its peak is padded's
    assert padded["callers"] == ["proj.py:outer"]
    assert rows[0]["func"] == "proj.py:padded"


def test_a_focus_names_the_dependency_line_that_held_the_peak(project):
    got = _run(
        project, project / "f.jsonl", "proj.py:padded", "tests/test_proj.py::test_outer"
    )
    [focus] = got
    places = [(p, d) for p, d, _ in focus["live"]]
    assert any(p == "proj.py:5" and "numpy" in d for p, d in places), places
    lines = peak.report(ranked(_run(project, project / "s.jsonl"), 1)[0], focus)
    assert any("live at the peak: proj.py:5 -> numpy" in line for line in lines)


def test_a_focus_charges_a_peak_inside_a_c_call_to_the_line_that_made_it(project):
    got = _run(
        project,
        project / "c.jsonl",
        "proj.py:convolved",
        "tests/test_proj.py::test_convolved",
    )
    [focus] = got
    assert focus["c_peaks"], focus
    line, _name, size = focus["c_peaks"][0]
    assert "numpy" in line and size >= 1 << 16


def test_flags_keep_options_and_drop_paths_and_spreading():
    args = ["-q", "-n", "4", "-m", "not slow", "-p", "no:x", "--no-pysayme", "tests"]
    assert _flags(args) == ["-q", "-p", "no:x", "--no-pysayme"]


def test_focus_timeout_is_bounded_and_shows_progress(capsys):
    done, timed_out = cli._focus(
        [sys.executable, "-c", "import time; time.sleep(2)"],
        os.environ,
        0.1,
        "focus fixture",
    )
    assert timed_out
    assert done.returncode != 0
    assert "focus fixture" in capsys.readouterr().err


def test_focus_returns_successful_child_output():
    done, timed_out = cli._focus(
        [sys.executable, "-c", "print('complete')"], os.environ, 2, "focus fixture"
    )
    assert not timed_out
    assert done.returncode == 0
    assert done.stdout.strip() == "complete"


def test_focus_snapshot_checkpoints_grow_geometrically(monkeypatch):
    focus = peak.Focus("proj.py:focused")
    focus.entry = 0
    focus.next = peak.BLOCK
    current = peak.BLOCK
    snapshots = []
    monkeypatch.setattr(peak, "_traced", lambda: (current, current))
    monkeypatch.setattr(
        peak.tracemalloc, "take_snapshot", lambda: snapshots.append(None)
    )
    focus._watch()
    assert focus.next == 2 * peak.BLOCK
    current = 2 * peak.BLOCK - 1
    focus._watch()
    assert len(snapshots) == 1
    current = 2 * peak.BLOCK
    focus._watch()
    assert focus.next == 4 * peak.BLOCK
    assert len(snapshots) == 2


def test_an_exception_through_library_code_leaves_the_survey_running(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.pysayme]\n")
    (tmp_path / "proj.py").write_text(
        "import json\nimport numpy as np\n\n"
        "def parse(text):\n"
        "    try:\n        return json.loads(text)\n    except ValueError:\n"
        "        return None\n\n"
        "def big(n):\n    parse('{')\n    return float(np.ones(n).sum())\n"
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_proj.py").write_text(
        "from proj import big\n\ndef test_big():\n    assert big(1 << 20) == 1 << 20\n"
    )
    rows = ranked(_run(tmp_path, tmp_path / "s.jsonl"))
    assert [r["func"] for r in rows] == ["proj.py:big"]


def test_a_call_that_caught_a_project_function_s_exception_is_measured(here):
    def failing(x):
        raise ValueError(x.size)

    def caught(x):
        try:
            failing(x)
        except ValueError:
            pass
        return here.padded(x)

    here.failing, here.caught = failing, caught
    for one in (failing, caught):
        one.__code__ = one.__code__.replace(co_filename=here.__file__)
    survey = peak.Survey(1 << 20)
    assert survey.start()
    try:
        survey.resume()
        assert here.caught(np.ones(1 << 16)) > 0
    finally:
        survey.stop()
    calls = {r["func"]: r for r in survey.records() if r["kind"] == "call"}
    assert set(calls) == {
        "proj.py:padded",
        "proj.py:test_a_call_that_caught_a_project_function_s_exception_is_measured"
        ".<locals>.caught",
    }
    assert all(r["excess"] >= 1 << 22 for r in calls.values())


def test_a_cached_python_function_is_no_c_call():
    @functools.lru_cache
    def cached(n):
        return n

    assert peak._python(cached)
    assert not peak._python(len)


RANKING = """
import numpy as np

_PLANS = {}

def steep(x):
    wide = np.zeros(x.size * 64)
    return float(wide.sum() + x.sum())

def heavy(x):
    wide = x * 2.0
    wider = wide * 3.0
    return float(wider.sum())

def varied(x, k):
    wide = np.zeros(x.size * k)
    return float(wide.sum())

def imports(x):
    import importlib, sys
    sys.modules.pop("proj_heavy_module", None)
    importlib.import_module("proj_heavy_module")
    return float(x.sum())

def planned(x):
    if x.size not in _PLANS:
        _PLANS[x.size] = np.ones(1 << 20)  # 8 MB, once a size
        scratch = np.ones(1 << 19)  # 4 MB: kept is clearly over half of what is dropped
        del scratch
    return float(x.sum())
"""

RANKING_TESTS = """
import numpy as np
from proj import heavy, imports, planned, steep, varied

def test_steep():
    assert steep(np.ones(1 << 13)) == 1 << 13

def test_heavy():
    assert heavy(np.ones(1 << 21)) > 0

def test_planned():
    for _ in range(3):
        assert planned(np.ones(1 << 10)) == 1 << 10

def test_imports():
    assert imports(np.ones(1 << 10)) == 1 << 10

def test_varied():
    assert varied(np.ones(1 << 10), 1 << 11) == 0
    assert varied(np.ones(1 << 10), 1) == 0
"""


def _project(tmp_path, source, tests):
    (tmp_path / "pyproject.toml").write_text("[tool.pysayme]\n")
    (tmp_path / "proj_heavy_module.py").write_text(
        "import numpy as np\nTABLE = np.ones(1 << 20)\n"
    )
    (tmp_path / "proj.py").write_text(source)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_proj.py").write_text(tests)
    return tmp_path


def test_calls_rank_by_what_they_held_for_their_size_or_in_bytes(tmp_path):
    project = _project(tmp_path, RANKING, RANKING_TESTS)
    records = _run(project, project / "s.jsonl")
    by_ratio = [r["func"] for r in ranked(records)]
    by_bytes = [r["func"] for r in ranked(records, by="bytes")]
    pair = ("proj.py:steep", "proj.py:heavy")
    assert [f for f in by_ratio if f in pair] == list(pair), by_ratio
    assert [f for f in by_bytes if f in pair] == list(pair[::-1]), by_bytes
    steep = policy.fold(records)["proj.py:steep"]
    assert steep["ratio"] > 30
    assert any("x the larger" in line for line in peak.report(steep, None))


def test_a_cost_only_the_first_call_at_a_size_pays_is_left_out(tmp_path):
    project = _project(tmp_path, RANKING, RANKING_TESTS)
    records = _run(project, project / "s.jsonl")
    for by in policy.RANKS:
        assert "proj.py:planned" not in {r["func"] for r in ranked(records, by=by)}
    # varied left nothing behind: its data, not a cost once
    rows = {r["func"]: r for r in policy.once(records)}
    assert set(rows) == {"proj.py:planned", "proj.py:imports"}
    row = rows["proj.py:planned"]
    assert row["once_bytes"] >= 8 << 20
    assert "proj.py:varied" in {r["func"] for r in ranked(records)}
    assert row["once_test"].endswith("test_planned")


def test_a_focus_reports_a_repeat_at_the_size_over_the_first_call(tmp_path):
    project = _project(tmp_path, RANKING, RANKING_TESTS)
    got = _run(
        project,
        project / "f.jsonl",
        "proj.py:planned",
        "tests/test_proj.py::test_planned",
    )
    [focus] = got
    assert focus["repeat"] and focus["excess"] < 1 << 20, focus


NATIVE = """
import ctypes

libc = ctypes.CDLL(None)
libc.malloc.argtypes = [ctypes.c_size_t]
libc.malloc.restype = ctypes.c_void_p
held = None

def native(n):
    global held
    held = libc.malloc(n)
    ctypes.memset(held, 1, n)
    return n

def python(n):
    global held
    held = bytearray(n)
    return n
"""

NATIVE_TESTS = """
from proj import native, python

def test_native():
    assert native(32 << 20) == 32 << 20

def test_python():
    assert python(32 << 20) == 32 << 20
"""


def test_a_focus_reports_rss_beyond_tracemalloc_for_native_allocations(tmp_path):
    project = _project(tmp_path, NATIVE, NATIVE_TESTS)
    [focus] = _run(
        project,
        project / "native.jsonl",
        "proj.py:native",
        "tests/test_proj.py::test_native",
    )
    assert focus["untracked"] > 24 << 20, focus
    assert focus["untracked_at"].startswith("proj.py:"), focus
    assert any(
        "PySayMe and runtime overhead" in line for line in peak._focus_lines(focus)
    )


def test_a_focus_does_not_report_traced_python_allocation_as_native(tmp_path):
    project = _project(tmp_path, NATIVE, NATIVE_TESTS)
    [focus] = _run(
        project,
        project / "python.jsonl",
        "proj.py:python",
        "tests/test_proj.py::test_python",
    )
    row = {
        "func": focus["func"],
        "excess": focus["excess"],
        "over": 0,
        "given": 0,
        "made": 0,
        "ratio": 0,
        "calls": 1,
        "test": "test",
    }
    lines = peak.report(row, focus)
    assert any("peak resident memory" in line for line in lines)
    assert not any("native" in line for line in lines)


def test_a_focus_marks_unavailable_rss_as_absent(monkeypatch):
    focus = peak.Focus("proj.py:native")
    focus.valid = True
    focus.key = (False, False)
    focus.entry = 0
    focus.next = peak.BLOCK
    focus.peak = 1 << 20
    focus.rss_enabled = False
    monkeypatch.setattr(peak, "_is_tracing", lambda: True)
    focus._close()
    best = focus.best
    assert best is not None
    assert best["untracked"] == peak.RSS_ABSENT


def test_focus_skips_lower_priority_sizes_and_tracks_the_next_repeat(here, monkeypatch):
    x = np.ones(128)
    focus = peak.Focus("proj.py:padded", given=x.nbytes)
    snapshots = []
    monkeypatch.setattr(
        peak.tracemalloc, "take_snapshot", lambda: snapshots.append(None)
    )
    assert focus.start()
    try:
        here.padded(x)
        first = len(snapshots)
        initial = focus.best or {}
        assert first and not initial["repeat"]
        here.padded(x[:32])
        here.padded(x[:32])
        assert len(snapshots) == first
        here.padded(x)
        repeat = focus.best or {}
        assert len(snapshots) > first and repeat["repeat"]
    finally:
        focus.stop()


def test_focus_only_analyzes_improving_peaks(monkeypatch):
    focus = peak.Focus("proj.py:focused")
    focus.key = (True, True)
    focus.next = peak.BLOCK
    inspected = []
    monkeypatch.setattr(peak, "_is_tracing", lambda: True)
    monkeypatch.setattr(peak, "_traced", lambda: (0, focus.peak))
    monkeypatch.setattr(
        focus, "_inspect_arrays", lambda: inspected.append(focus.peak) or []
    )
    for size in (100, 50, 100, 150):
        focus.peak = size
        focus._close()
    assert inspected == [100, 150]
    best = focus.best or {}
    assert best["excess"] == 150


GUARDED = """
import tracemalloc
import numpy as np

def resets(n):
    a = np.ones(n)
    del a
    tracemalloc.reset_peak()
    return 0

def stops(n):
    a = np.ones(n)
    tracemalloc.stop()
    return float(a.sum())

def held(n):
    a = np.ones(n)
    return float(a.sum())
"""

GUARDED_TESTS = """
import tracemalloc
from proj import held, resets, stops

def test_resets():
    assert resets(1 << 20) == 0

def test_measures():
    tracemalloc.start()
    assert held(1 << 20) > 0
    tracemalloc.stop()
    assert tracemalloc.is_tracing()

def test_stops():
    assert stops(1 << 20) > 0
    assert not tracemalloc.is_tracing()

def test_after():
    assert held(1 << 21) > 0
"""


def test_tests_that_drive_tracemalloc_are_survived_and_named(tmp_path):
    project = _project(tmp_path, GUARDED, GUARDED_TESTS)
    records = _run(project, project / "s.jsonl")
    folded = policy.fold(records, Policy(by="bytes"))
    assert folded["proj.py:resets"]["excess"] >= 8 << 20  # the peak was folded first
    assert folded["proj.py:held"]["given"] == 0
    assert folded["proj.py:held"]["excess"] >= 16 << 20  # after the stop, traced again
    assert "over" not in folded.get("proj.py:stops", {})  # open at the stop: dropped
    did = {r["test"].rpartition("::")[2]: r["did"] for r in policy.touched(records)}
    assert did == {
        "test_resets": ["reset_peak (folded)"],
        "test_measures": ["start (already tracing)", "stop (kept tracing)"],
        "test_stops": ["stop"],
    }


def test_inputs_count_array_api_arrays_and_fields_each_once():
    class Held:  # pylint: disable=too-few-public-methods
        """An object whose fields hold one array twice."""

        def __init__(self, a):
            self.a, self.b, self.n = a, a, 3

    a = np.ones(100)
    assert peak._arrays(Held(a)) == 800  # one array, held twice
    assert peak._arrays([a, {"k": a}]) == 800
    strict = pytest.importorskip("array_api_strict")
    assert peak._arrays(strict.ones(10)) == 80


def test_a_standard_library_file_is_named_from_the_library_on():
    import ast as module  # pylint: disable=import-outside-toplevel

    assert peak._site(module.__file__) == "ast.py"
    assert peak._site("numpy/x.py") == "numpy/x.py"


def test_a_survey_in_process_ranks_the_call_that_held_most(here, tmp_path):
    survey = peak.Survey(1 << 20)
    assert survey.start()
    try:
        survey.resume()
        survey.scope = "t::outer"
        assert here.outer(np.ones(1 << 16)) > 0
        survey.resume()
        survey.scope = "t::convolved"
        assert here.convolved(np.ones(1 << 18)) == 8.0
    finally:
        survey.stop()
    path = tmp_path / "s.jsonl"
    churn.append(path, survey.records())
    rows = ranked(churn.load(path))
    assert rows[0]["func"] == "proj.py:padded" and rows[0]["test"] == "t::outer"
    assert rows[0]["callers"] == ["proj.py:outer"]


def test_a_focus_in_process_names_the_line_and_the_c_call(here):
    focus = peak.Focus("proj.py:padded")
    assert focus.start()
    try:
        focus.resume()
        focus.scope = "t::outer"
        assert here.outer(np.ones(1 << 16)) > 0
    finally:
        focus.stop()
    best = focus.best or {}
    places = [(p, d) for p, d, _ in best["live"]]
    assert any(p == "proj.py:5" and "numpy" in d for p, d in places), places
    convolved = peak.Focus("proj.py:convolved")
    assert convolved.start()
    try:
        convolved.resume()
        assert here.convolved(np.ones(1 << 18)) == 8.0
    finally:
        convolved.stop()
    assert (convolved.best or {}).get("c_peaks")


ARRAYS = """
import numpy as np

def narrow():
    unsigned = np.arange(1 << 16, dtype=np.int64)
    signed = np.arange(-(1 << 15), 1 << 15, dtype=np.int64)
    wide = np.arange(1 << 16, dtype=np.int64) + (1 << 40)
    empty = np.array([], dtype=np.int64)
    unsupported = np.linspace(0, 1, 1 << 16)
    return 0

def packed():
    pc = np.arange(1 << 16, dtype=np.uint16)
    store = (np.arange(1 << 16) & 1).astype(np.uint8)
    addr = np.arange(1 << 16, dtype=np.uint16)
    key = pc.astype(np.uint64) | (store.astype(np.uint64) << 16) | (addr.astype(np.uint64) << 32)
    return 0

def unrelated():
    first = np.arange(1 << 16, dtype=np.int64)
    second = np.arange(1 << 16, dtype=np.int64) * 3 + 7
    third = np.arange(1 << 16, dtype=np.int64) * 5 + 13
    return 0

def owner():
    counts = np.full(1 << 16, 2, dtype=np.int64)
    starts = np.cumsum(counts) - counts
    owners = np.repeat(np.arange(counts.size), counts)
    return 0
"""

ARRAY_TESTS = """
from proj import narrow, packed, unrelated, owner

def test_narrow():
    assert narrow() == 0

def test_packed():
    assert packed() == 0

def test_unrelated():
    assert unrelated() == 0

def test_owner():
    assert owner() == 0
"""


def _array_focus(tmp_path, name):
    project = tmp_path / name
    project.mkdir()
    project = _project(project, ARRAYS, ARRAY_TESTS)
    [focus] = _run(
        project,
        project / f"{name}.jsonl",
        f"proj.py:{name}",
        f"tests/test_proj.py::test_{name}",
    )
    return focus


def test_a_focus_reports_smaller_fitting_integer_dtypes(tmp_path):
    focus = _array_focus(tmp_path, "narrow")
    fits = {
        (fact["dtype"], fact["fits"], tuple(fact["range"])) for fact in focus["narrow"]
    }
    assert ("int64", "uint16", (0, (1 << 16) - 1)) in fits
    assert ("int64", "int16", (-(1 << 15), (1 << 15) - 1)) in fits
    missing = {fact["why"] for fact in focus["array_unavailable"]}
    assert "empty array" in missing and "unsupported dtype" in missing
    row = {
        "func": focus["func"],
        "excess": focus["excess"],
        "over": 0,
        "given": 0,
        "made": 0,
        "ratio": 0,
        "calls": 1,
        "test": "test",
    }
    report = peak.report(row, focus)
    assert any("narrowable live array" in line for line in report)
    assert not any("range unavailable" in line for line in report)


def test_focus_ignores_prior_process_peaks_and_unlocated_pairs(monkeypatch):
    focus = peak.Focus("proj.py:native")
    focus.rss_enabled = focus.rss_sampled = True
    focus.rss_high = 100
    focus.rss_baseline = 500
    status = {"VmHWM": 500, "VmRSS": 200}
    monkeypatch.setattr(peak.runtime, "status", lambda: status)
    focus._sample_rss()
    assert focus.rss_high == 200 and focus.rss_sampled
    status["VmHWM"] = 600
    focus._sample_rss()
    assert focus.rss_high == 600 and not focus.rss_sampled
    lines = peak._focus_lines(
        {
            "rss_peak": 200,
            "rss_sampled": True,
            "live": [],
            "c_peaks": [],
            "narrow": [
                {
                    "site": None,
                    "range": [0, 2],
                    "bytes": 64,
                    "dtype": "int64",
                    "fits": "uint8",
                }
            ],
            "packed_candidates": [{"packed": None, "field": None, "bytes": 64}],
        }
    )
    assert len(lines) == 2
    assert "sampled peak resident memory" in lines[0]
    assert "narrowable live array: int64 -> uint8" in lines[1]


def test_a_focus_flags_packed_fields_and_repeat_owner_sites(tmp_path):
    packed = _array_focus(tmp_path, "packed")
    assert len(packed["packed_candidates"]) >= 2, packed
    assert all(
        "proj.py:" in line
        for candidate in packed["packed_candidates"]
        for line in (candidate["packed"], candidate["field"])
    )
    owner = _array_focus(tmp_path, "owner")
    assert owner["repeat_candidates"], owner
    report = peak.report(
        {
            "func": owner["func"],
            "excess": owner["excess"],
            "over": 0,
            "given": 0,
            "made": 0,
            "ratio": 0,
            "calls": 1,
            "test": "test",
        },
        owner,
    )
    assert any("candidate" in line and "searchsorted" in line for line in report)


def test_a_focus_ignores_unrelated_equal_length_integer_arrays(tmp_path):
    focus = _array_focus(tmp_path, "unrelated")
    assert not focus["packed_candidates"], focus


def test_a_focus_excludes_arrays_allocated_before_the_call(tmp_path):
    source = """
import numpy as np

held = np.ones(1 << 16)

def uses_existing():
    return float(held.sum())
"""
    tests = """
from proj import uses_existing

def test_uses_existing():
    assert uses_existing() > 0
"""
    project = _project(tmp_path, source, tests)
    [focus] = _run(
        project,
        project / "existing.jsonl",
        "proj.py:uses_existing",
        "tests/test_proj.py::test_uses_existing",
    )
    assert not focus["live"], focus
    assert not focus["narrow"], focus


def test_a_frame_s_own_arrays_and_a_view_s_buffer_are_counted_as_dying():
    def frame():
        own = np.ones(1000)
        view = np.ones(2000)[1:]
        shared = np.ones(500)
        also = shared
        got = peak._dying(sys._getframe(), None)
        return got, own, view, also

    got = frame()[0]
    assert got == 8000 + 16000  # not `shared`: two locals hold it

    def handed(given):
        mine = np.ones(100)
        return peak._dying(sys._getframe(), None), mine, given.size

    assert handed(np.ones(4000))[0] == 800  # a temporary handed in is no part of it


def test_the_survey_and_a_trace_run_together_on_their_own_tool_ids(here):
    survey = peak.Survey(min_bytes=1)
    assert survey.start()
    try:
        # What a trace holds while entered, without patching every module under tracing.
        assert trace._monitor()
        held = trace._MONITOR["tool"]
        assert held is not None and held != survey.tool
        assert trace.TOOLS[survey.tool] == "pysayme.peak"
        survey.resume()
        here.lean(np.ones(4))
    finally:
        trace._unmonitor()
        survey.stop()
    assert survey.tool is None and not trace.TOOLS


def test_floor_says_which_ranked_functions_would_lower_through_xla(project):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [
        str(project), os.environ.get("PYTHONPATH")]))}  # fmt: skip
    done = launch(
        [sys.executable, "-m", "pysayme.cli", "peak", "--floor", "--no-focus",
         "--min-bytes", str(1 << 20), "--", "-q", "-p", "no:pysayme",
         "-p", "no:cacheprovider", "-o", "addopts=", "tests"],
        cwd=project, env=env,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    assert "XLA floor: lowers" in done.stdout, done.stdout
    assert "ranked functions would lower through XLA" in done.stdout


def test_startup_peaks_do_not_displace_work_at_the_same_size(tmp_path):
    project = _project(
        tmp_path,
        """
import types
import numpy as np

def load_table():
    return float(np.ones(1 << 20).sum())

TABLE = load_table()

def compile(n):
    return float(np.ones(n).sum())

jit = types.FunctionType(compile.__code__, {"__name__": "numba.core.dispatcher", "np": np})

def work(cold):
    if cold:
        return jit(1 << 20)
    return float(np.ones(1 << 18).sum())

def larger():
    jit(1 << 18)
    return float(np.ones(1 << 20).sum())
""",
        """
from proj import work, compile, larger

def test_run():
    work(True)
    work(False)
    compile(1 << 18)
    larger()
""",
    )
    facts = _run(project, project / "s.jsonl")
    rows = {row["func"]: row for row in ranked(facts)}
    assert set(rows) == {"proj.py:compile", "proj.py:work", "proj.py:larger"}
    assert rows["proj.py:work"]["excess"] < 4 << 20
    included = {row["func"]: row for row in ranked(facts, include_imports=True)}
    assert included["proj.py:work"]["excess"] >= 8 << 20
    assert "proj.py:load_table" in included
    assert {call.get("startup") for call in facts.calls} >= {"import", "jit"}


def test_focus_checkpoints_in_flight_then_keeps_completed_call(
    here, tmp_path, monkeypatch
):
    path = str(tmp_path / "focus.partial")
    focus = peak.Focus("proj.py:padded", checkpoint=path)
    original = peak.tracemalloc.take_snapshot
    observed = []

    def snapshot():
        observed.extend(peak.read(path))
        return original()

    monkeypatch.setattr(peak.tracemalloc, "take_snapshot", snapshot)
    assert focus.start()
    try:
        focus.begin("t::outer")
        assert focus.deferred
        here.padded(np.ones(128))
    finally:
        focus.stop()
    assert observed and observed[0]["sample"].startswith("proj.py:")
    assert observed[0]["excess"] >= peak.BLOCK
    [best] = peak.read(path)
    assert best["live"] and "sample" not in best
    assert not (tmp_path / "focus.partial.tmp").exists()


@pytest.mark.parametrize("found", [True, False])
def test_timeout_uses_only_an_atomic_checkpoint(project, monkeypatch, capsys, found):
    monkeypatch.chdir(project)

    def timed_out(_command, env, _timeout, _desc):
        with open(env[peak.ENV], "w", encoding="utf-8") as out:
            out.write('{"func":')
        if found:
            focus = peak.Focus(env[peak.FOCUS], checkpoint=env[peak.CHECKPOINT])
            focus._save(
                {"sample": "proj.py:5", "excess": 1 << 20, "live": [], "c_peaks": []}
            )
        return None, True

    monkeypatch.setattr(cli, "_focus", timed_out)
    assert (
        cli.main(
            ["peak", "--top", "1", "--", "-p", "no:pysayme", "-o", "addopts=", "tests"]
        )
        == 0
    )
    out, err = capsys.readouterr()
    assert "focus timed out" in err and "proj.py:padded" in out
    assert ("partial focus (sampled near proj.py:5)" in out) == found
    assert ("without focus details" in err) != found


@pytest.mark.parametrize(
    "low,high,expected",
    [(0, 255, "uint8"), (-128, 127, "int8"), (-1, 128, "int16"), (0, 65536, None)],
)
def test_narrow_integer_range(low, high, expected):
    assert peak._smallest_dtype(low, high, np.dtype("int32")) == expected


def test_packed_fields_require_two_matching_samples():
    def sample(site, values):
        return {
            "site": site,
            "dtype": "uint8",
            "shape": (4,),
            "bytes": 4,
            "range": (min(values), max(values)),
            "sample": values,
        }

    packed = sample("packed", [0, 1, 4, 5])
    first = sample("first", [0, 1, 0, 1])
    second = sample("second", [0, 0, 1, 1])
    unrelated = sample("other", [1, 0, 1, 0])
    assert not peak._packed_fields([packed, first, unrelated])
    assert set(peak._packed_fields([packed, first, second, unrelated])) == {
        ("packed", "first", 4),
        ("packed", "second", 4),
    }


def test_focus_preloads_before_tracing(project, monkeypatch, capsys):
    monkeypatch.chdir(project)
    (project / "lazy_plot.py").write_text(
        "import tracemalloc\nfrom pathlib import Path\n"
        "Path('preloaded').write_text(str(tracemalloc.is_tracing()))\n"
    )
    args = [
        "peak",
        "--top",
        "1",
        "--preload",
        "lazy_plot",
        "--",
        "-p",
        "no:pysayme",
        "-o",
        "addopts=",
        "tests",
    ]
    assert cli.main(args) == 0
    assert (project / "preloaded").read_text() == "False"
    assert "live at the peak" in capsys.readouterr().out
    args[4] = "pysayme_nonexistent_preload"
    assert cli.main(args) == 2
    assert "pysayme_nonexistent_preload" in capsys.readouterr().err


def test_partial_checkpoint_skips_import_frames(here, tmp_path, monkeypatch):
    path = str(tmp_path / "partial")
    focus = peak.Focus("proj.py:padded", checkpoint=path)
    observed = []
    monkeypatch.setattr(focus, "_save", observed.append)

    def loader(_x, _width):
        return np.frombuffer(bytearray(1 << 20), dtype=np.uint8)

    loader.__code__ = loader.__code__.replace(
        co_filename="<frozen importlib._bootstrap>"
    )
    monkeypatch.setattr(here.np, "pad", loader)
    assert focus.start()
    try:
        assert here.padded(np.ones(128)) == 0
    finally:
        focus.stop()
    samples = [row for row in observed if "sample" in row]
    assert samples and all(row["sample"] == "proj.py:5" for row in samples)
    assert not any("importlib" in str(row["c_peaks"]) for row in samples)


def test_completed_partial_focus_omits_import_locations():
    bootstrap = "<frozen importlib._bootstrap>:123"
    lines = peak._focus_lines(
        {
            "partial": True,
            "excess": 1024,
            "live": [("proj.py:4", bootstrap, 1024)],
            "c_peaks": [],
            "untracked": 2048,
            "untracked_at": bootstrap,
        }
    )
    assert "proj.py:4" in lines[1]
    assert "PySayMe" in lines[2]
    assert "importlib" not in "".join(lines)
