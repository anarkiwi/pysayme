"""The process backend of the memory facts: each test's faults, resident mark and arena."""

import pytest

from conftest import collect
from pysayme import churn, policy, process
from pysayme.cli import main

PROJECT = """
import numpy as np

def big(n):
    return float(np.ones(n).sum())
"""

TESTS = """
from proj import big

def test_big():
    assert big(4 << 20) == 4 << 20

def test_small():
    assert big(16) == 16
"""


@pytest.fixture(name="project")
def fixture_project(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.pysayme]\n")
    (tmp_path / "proj.py").write_text(PROJECT)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_proj.py").write_text(TESTS)
    return tmp_path


BIG, SMALL = "tests/test_proj.py::test_big", "tests/test_proj.py::test_small"


def test_each_test_has_its_counters(project):
    facts = collect(project, project / "f.jsonl", "--backend", "process")
    assert facts.backends() == {"process"}
    head = facts.headers[0]
    assert head["exactness"]["faults"] == "exact"
    assert head["exactness"]["arena"] in ("exact", "absent")
    assert set(facts.processes) == {BIG, SMALL}
    big, small = facts.processes[BIG], facts.processes[SMALL]
    assert big["minor_faults"] > small["minor_faults"]
    if head["exactness"]["rss_peak"] == "exact":
        assert big["rss_peak"] - big["rss_start"] >= 16 << 20
    else:
        assert big["rss_peak"] == "absent"
    rows = policy.process_tests(facts, policy.Policy(process_by="minor_faults"))
    assert rows[0]["test"] == BIG and rows[0]["memray"] is None


def test_the_report_joins_memray_s_view_of_the_same_tests(project, capsys):
    pytest.importorskip("memray")
    out = project / "f.jsonl"
    collect(project, out, "--backend", "process")
    collect(project, out, "--backend", "memray", "--append")
    assert main(["churn", "report", "--process-by", "minor_faults", str(out)]) == 0
    text = capsys.readouterr().out
    assert "the 2 tests with the most minor_faults" in text
    line = next(one for one in text.splitlines() if one.startswith(f"  {BIG}:"))
    assert "minor and" in line and "; memray: " in line and " allocated, peak " in line


def test_counters_degrade_to_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(process, "_CLEAR", str(tmp_path))  # a directory: cannot write
    monkeypatch.setattr(process, "_STATUS", str(tmp_path / "none"))
    monkeypatch.setattr(process, "_mallinfo2", lambda: None)
    counters = process.Counters()
    counters.before()
    record = counters.after("t")
    assert record["rss_peak"] == record["rss_start"] == record["rss_end"] == "absent"
    assert record["malloc"] == "absent" and record["minor_faults"] >= 0
    exact = counters.lines("test")[0]["exactness"]
    assert (exact["rss_peak"], exact["arena"], exact["faults"]) == (
        "absent",
        "absent",
        "exact",
    )
    assert not process.reset_peak() and not process.status()


def test_the_arena_and_the_mark_are_read_where_they_can_be():
    counters = process.Counters()
    counters.before()
    held = bytearray(1 << 16)
    record = counters.after("t")
    del held
    if counters.mallinfo is not None:  # glibc
        assert set(record["malloc"]) == {
            "arena", "in_use", "free", "mapped", "releasable", "arena_grown"
        }  # fmt: skip
    if process.reset_peak():
        assert record["rss_peak"] >= record["rss_end"] > 0


def test_a_test_run_twice_keeps_the_larger_counts_and_policy_orders(tmp_path):
    out = tmp_path / "f.jsonl"
    rows = [
        {"kind": "process", "test": "a", "minor_faults": 5, "major_faults": 0,
         "rss_start": 100, "rss_end": 120, "rss_peak": "absent", "malloc": "absent"},
        {"kind": "process", "test": "a", "minor_faults": 9, "major_faults": 1,
         "rss_start": 90, "rss_end": 110, "rss_peak": 400, "malloc": "absent"},
        {"kind": "process", "test": "b", "minor_faults": 1, "major_faults": 0,
         "rss_start": 10, "rss_end": 10, "rss_peak": 20,
         "malloc": {"arena": 100, "in_use": 60, "free": 40, "mapped": 0,
                    "releasable": 4, "arena_grown": 50}},
    ]  # fmt: skip
    counters = process.Counters()
    churn.append(out, counters.lines("test") + rows)
    facts = churn.load(out)
    got = facts.processes["a"]
    assert (got["minor_faults"], got["rss_start"], got["rss_peak"]) == (9, 100, 400)
    by_rss = policy.process_tests(facts)
    assert [r["test"] for r in by_rss] == ["a", "b"] and by_rss[0]["rss_growth"] == 300
    by_arena = policy.process_tests(facts, policy.Policy(process_by="arena_grown"))
    assert [r["test"] for r in by_arena] == ["b"]


def test_the_report_names_arena_and_absent_counters(tmp_path, capsys):
    out = tmp_path / "f.jsonl"
    rows = [
        {"kind": "process", "test": "b", "minor_faults": 1, "major_faults": 0,
         "rss_start": 10, "rss_end": 10, "rss_peak": "absent",
         "malloc": {"arena": 100, "in_use": 60, "free": 40, "mapped": 0,
                    "releasable": 4, "arena_grown": "absent"}},
    ]  # fmt: skip
    churn.append(out, process.Counters().lines("test") + rows)
    assert main(["churn", "report", "--process-by", "minor_faults", str(out)]) == 0
    text = capsys.readouterr().out
    assert "  b: resident 0 kB -> 0 kB, high-water absent; 1 minor and 0 major" in text
    assert "malloc arena 0 kB (40.0% free), grown absent" in text


def test_the_plugin_writes_once_per_worker(tmp_path):
    out = tmp_path / "f.jsonl"
    plugin = process.Plugin(str(out))
    plugin.pytest_sessionfinish(None)  # an xdist controller ran no test
    assert not out.exists()

    class Item:  # pylint: disable=too-few-public-methods
        """A test, as the plugin's hooks see it."""

        nodeid = "t::x"

    hook = plugin.pytest_runtest_protocol(Item(), None)
    next(hook)
    with pytest.raises(StopIteration):
        next(hook)
    plugin.pytest_sessionfinish(None)
    assert set(churn.load(out).processes) == {"t::x"}


def test_a_policy_file_names_the_process_settings(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text('process-by = "major_faults"\nprocess-top = 3\n')
    rules = policy.read_policy(path)
    assert (rules.process_by, rules.process_top) == ("major_faults", 3)
    path.write_text('process-by = "nonsense"\n')
    with pytest.raises(ValueError, match="process-by"):
        policy.read_policy(path)
