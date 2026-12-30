"""The copies backend of the memory facts: copies and dtype conversions, by line."""

# pylint: disable=protected-access
import dis
import json
import sys
import tracemalloc

import numpy as np
import pytest

from conftest import collect, write_tree
from pysayme import churn, copies, policy, trace
from pysayme.cli import main

PROJECT = """
import numpy as np

F32 = np.float32


def pick():
    return np.float16


def convert(x):
    narrow = x.astype(np.float32)
    small = x.astype(dtype="i2")
    every = np.ascontiguousarray(x[::2])
    same = np.asarray(x)
    listed = np.array([1, 2, 3], np.uint8)
    named = x.astype(F32)
    unread = x.astype(pick())
    return narrow, small, every, same, listed, named, unread
"""

TESTS = """
import numpy as np
from proj import convert

def test_convert():
    assert len(convert(np.arange(1 << 16, dtype=np.float64))) == 7
"""


@pytest.fixture(name="project")
def fixture_project(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.pysayme]\n")
    (tmp_path / "proj.py").write_text(PROJECT)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_proj.py").write_text(TESTS)
    return tmp_path


def _by_line(facts):
    return {c["line"].split("#")[0]: c for c in facts.copies.values()}


def test_copies_and_conversions_are_facts_by_line(project):
    facts = collect(project, project / "f.jsonl", "--backend", "copies")
    assert facts.backends() == {"copies"}
    assert facts.headers[0]["exactness"]["copies"] == "exact"
    by = _by_line(facts)
    narrow = by["proj.py:12"]
    assert (narrow["callable"], narrow["from"], narrow["to"]) == (
        "ndarray.astype", "<f8", "<f4"
    )  # fmt: skip
    assert narrow["func"] == "proj.py:convert" and narrow["calls"] == 1
    assert 1 << 18 <= narrow["copied"] < (1 << 18) + copies.NONE
    assert narrow["tests"] == {"tests/test_proj.py::test_convert": narrow["copied"]}
    assert by["proj.py:13"]["to"] == "<i2"
    assert (by["proj.py:14"]["from"], by["proj.py:14"]["to"]) == ("<f8", "<f8")
    assert by["proj.py:15"]["none"] == 1  # an array as it is: nothing copied
    assert (by["proj.py:16"]["from"], by["proj.py:16"]["to"]) == ("list", "|u1")
    assert by["proj.py:17"]["to"] == "<f4"
    assert by["proj.py:18"]["to"] == "?"  # a call: not evaluated again
    rows = policy.copy_lines(facts, policy.Policy(copies_min_bytes=1 << 17))
    shown = {r["line"].split("#")[0] for r in rows}
    assert {"proj.py:12", "proj.py:14", "proj.py:17"} <= shown
    assert "proj.py:15" not in shown and all(r["volume"] is None for r in rows)


def test_the_report_joins_memray_s_volume_at_the_same_line(project, capsys):
    pytest.importorskip("memray")
    out = project / "f.jsonl"
    collect(project, out, "--backend", "copies")
    collect(project, out, "--backend", "memray", "--append")
    rules = project / "p.toml"
    rules.write_text("copies-min-bytes = 131072\n")
    assert main(["churn", "report", "--policy", str(rules), str(out)]) == 0
    text = capsys.readouterr().out
    assert "project lines whose copies and dtype conversions" in text
    line = next(one for one in text.splitlines() if one.startswith("  proj.py:12#"))
    assert "(proj.py:convert): 0.3 MB in 1 call; memray: 0.3 MB allocated" in line
    assert "    ndarray.astype <f8 -> <f4: 0.3 MB in 1 call" in text


@pytest.mark.parametrize(
    "text, at, found",
    [
        ("x.astype(np.float32)", 0, "np.float32"),
        ("x.astype(dtype='i2')", 0, "'i2'"),
        ("np.asarray(x, np.uint8)", 1, "np.uint8"),
        ("np.asarray(x)", 1, copies.ABSENT),
        ("np.asarray(x, **kw)", 1, copies.UNREAD),
        ("x.astype(pick())", 0, copies.UNREAD),
        ("x.astype(", 0, copies.UNREAD),
        ("x", 0, copies.UNREAD),
        (None, 0, copies.UNREAD),
        ("copy()", None, copies.ABSENT),
    ],
)
def test_the_dtype_argument_is_read_from_the_call_s_source(text, at, found):
    got = copies.dtype_argument(text, at)
    if found in (copies.ABSENT, copies.UNREAD):
        assert got is found
    else:
        names = {"np": np}
        assert eval(got, names) == eval(found, names)  # pylint: disable=eval-used


def _call_at(function, name):
    """The offset of the first call in `function` whose callable is loaded as `name`."""
    seen = False
    for one in dis.get_instructions(function):
        seen = seen or one.argval == name
        if seen and one.opname.startswith("CALL"):
            return one.offset
    raise AssertionError(name)


def test_the_watch_records_a_call_between_its_events(here):
    watch = copies.Watch()
    code = here.convert.__code__
    offset = _call_at(here.convert, "astype")
    tracing = tracemalloc.is_tracing()
    tracemalloc.start(1)
    try:
        x = np.ones(1 << 12)
        # The dtype argument is evaluated in this frame, where `np` names numpy too.
        assert watch.called(code, offset, np.ndarray.astype, x) is None
        held = x.astype(np.float32)
        watch.returned(code, offset + 2, np.ndarray.astype, x)  # another call: no match
        watch.returned(code, offset, np.ndarray.astype, x)
        assert watch.called(code, offset, len, x) is None  # not watched
        watch.called(code, offset, np.ndarray.astype, x)
        watch.raised(code, offset, np.ndarray.astype, x)
        assert not watch.open
    finally:
        if not tracing:
            tracemalloc.stop()
    assert len(watch.facts.lines) == 1
    key, got = next(iter(watch.facts.lines.items()))
    assert key[2:] == ("ndarray.astype", "<f8", "<f4", "same") and got["calls"] == 1
    assert got["copied"] >= held.nbytes
    assert watch.called(json.dumps.__code__, 0, len, None) is sys.monitoring.DISABLE
    assert copies._span(code, 10**6) is None


def test_the_watch_holds_its_own_tool_id(here):
    watch = copies.Watch()
    assert watch.start()
    try:
        assert trace.TOOLS[watch.tool] == "pysayme.copies"
        got = here.convert(np.arange(64.0))
    finally:
        watch.stop()
    assert len(got) == 7 and watch.tool is None


def test_two_processes_merge(tmp_path):
    out = tmp_path / "f.jsonl"
    for _ in range(2):
        watch = copies.Watch()
        assert watch.start()
        watch.begin("t::x")
        watch.facts.add(("p.py:3#ab", "p.py:f", "numpy.copy", "<f8", "<f8"), 4096)
        watch.facts.add(("p.py:3#ab", "p.py:f", "numpy.copy", "<f8", "<f8"), 10)
        watch.stop()
        churn.append(out, watch.records())
    assert not tracemalloc.is_tracing()  # the watch stopped what it started
    facts = churn.load(out)
    assert len(facts.copies) == 1
    got = next(iter(facts.copies.values()))
    assert (got["calls"], got["copied"], got["none"]) == (4, 8212, 2)
    assert got["tests"] == {"t::x": 8212} and got["bytes"].count == 4
    line = facts.copy_lines()[0]
    assert line["copied"] == 8212 and line["volume"] is None


MEASURED = {
    "proj.py": """
        import numpy as np

        KEPT = []


        def keep():
            KEPT.append(np.ones(4 << 20))  # 32 MB traced before the test measures


        def work():
            return float(np.ones(1 << 17).astype(np.float32).sum())  # 1 MB, 0.5 MB
    """,
    "tests/test_proj.py": """
        import tracemalloc

        from proj import keep, work


        def test_a_keep():
            keep()


        def test_b_measures_its_own_memory():
            tracemalloc.start()
            try:
                assert work() > 0
                current, peak = tracemalloc.get_traced_memory()
                tracemalloc.reset_peak()
                again = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            assert tracemalloc.is_tracing()  # the watch's tracing goes on
            assert 1 << 20 <= peak < 4 << 20, peak
            assert current < 1 << 20 and again < 1 << 20, (current, again)
    """,
}


@pytest.mark.parametrize("backend", ["copies", "tracemalloc"])
def test_a_test_that_measures_its_own_memory_sees_its_own_numbers(tmp_path, backend):
    write_tree(tmp_path, MEASURED)
    facts = collect(tmp_path, tmp_path / "f.jsonl", "--backend", backend, passed=True)
    did = {t["test"].rpartition("::")[2]: t["did"] for t in facts.touched}
    assert did["test_b_measures_its_own_memory"] == [
        "reset_peak (folded)", "start (already tracing)", "stop (kept tracing)"
    ]  # fmt: skip
    if backend == "copies":
        assert {c["func"] for c in facts.copies.values()} == {"proj.py:work"}


def test_same_dtype_copy_has_its_own_verdict(project, capsys):
    with (project / "proj.py").open("a") as handle:
        handle.write(
            "\ndef duplicate(x):\n"
            "    held = x.astype(x.dtype)\n"
            "    shared = x.astype(x.dtype, copy=False)\n"
            "    return held, shared\n"
        )
    with (project / "tests/test_proj.py").open("a") as handle:
        handle.write(
            "\ndef test_duplicate():\n"
            "    from proj import duplicate\n"
            "    duplicate(np.arange(8192, dtype=np.float64))\n"
        )
    out = project / "copies.jsonl"
    facts = collect(project, out, "--backend", "copies", passed=True)
    found, occurred, _ = policy.verdict(facts)
    (key,) = found
    assert key.startswith("astype:proj.py:") and key.endswith(" -> <f8")
    assert occurred == {key} and "copy=False" in found[key]
    assert main(["churn", "verdicts", str(out)]) == 1
    assert "same-dtype astype" in capsys.readouterr().out


def test_array_copy_verdict_excludes_conversions_and_sharing(project):
    with (project / "proj.py").open("a") as handle:
        handle.write(
            "\ndef array_copy(x):\n"
            "    held = np.array(x, dtype=x.dtype)\n"
            "    converted = np.array(x, dtype=np.float32)\n"
            "    shared = np.array(x, copy=False)\n"
            "    return held, converted, shared\n"
        )
    with (project / "tests/test_proj.py").open("a") as handle:
        handle.write(
            "\ndef test_array_copy():\n"
            "    from proj import array_copy\n"
            "    array_copy(np.arange(8192, dtype=np.float64))\n"
        )
    facts = collect(
        project, project / "copies.jsonl", "--backend", "copies", passed=True
    )
    found, occurred, _ = policy.verdict(facts)
    (key,) = found
    assert key.startswith("array:proj.py:") and occurred == {key}
    assert "numpy.asarray" in found[key] and "same-dtype numpy.array" in found[key]
