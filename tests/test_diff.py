"""Comparing two runs' memory facts, measure by measure, against run-to-run noise."""

import json

import numpy as np
import pytest

from conftest import collect
from pysayme import arrays, churn, copies, process
from pysayme.cli import main

PROJECT = """
import numpy as np

def labels(n):
    return np.arange(n, dtype=np.int64) % 7
"""

TESTS = """
from proj import labels

def test_labels():
    for _ in range({calls}):
        assert labels(1 << 12).max() == 6
"""


def _project(where, calls):
    (where / "pyproject.toml").write_text("[tool.pysayme]\n")
    (where / "proj.py").write_text(PROJECT)
    (where / "tests").mkdir(exist_ok=True)
    (where / "tests" / "test_proj.py").write_text(TESTS.format(calls=calls))
    return where


def test_a_repeated_collect_keeps_one_run_and_the_spread(tmp_path, capsys):
    where = _project(tmp_path, 3)
    before = tmp_path / "a.jsonl"
    facts = collect(where, before, "--backend", "arrays", "--repeat", "2")
    assert len(facts.headers) == 1 and facts.noise_runs == 2
    assert not facts.noise  # the same arrays, every run
    rows = facts.returned()
    assert len(rows) == 1 and rows[0]["calls"] == 3  # one run's, not both runs' summed
    _project(tmp_path, 5)
    after = tmp_path / "b.jsonl"
    collect(where, after, "--backend", "arrays")
    capsys.readouterr()
    assert main(["churn", "diff", str(before), str(after)]) == 0
    out, err = capsys.readouterr()
    rows = [json.loads(line) for line in out.splitlines()]
    calls = next(r for r in rows if r["metric"] == "calls")
    assert calls["key"] == "array proj.py:labels[-1] <i8"
    assert (calls["a"], calls["b"], calls["delta"]) == (3, 5, 2)
    assert calls["noise"] == 0 and calls["within_noise"] is False
    assert "1 measures changed, 0 of them within run-to-run noise" in err


def _facts(tmp_path, name, scale=1, noise=()):
    """A facts file with one record of each kind `churn.measures` reads."""
    survey = churn.Recorder(1)
    call = {
        "func": "p.py:f", "test": "t", "excess": 100 * scale, "over": 50 * scale,
        "given": 10, "made": 10, "kept": 0, "within": None, "imported": False,
    }  # fmt: skip
    survey.later("p.py:f", 10, 100 * scale)
    survey.add(call)
    held = arrays.Recorder(floor=8)
    held.add("p.py:g", np.arange(4 * scale, dtype=np.float64))
    seen = copies.Recorder()
    seen.add(("p.py:3#ab", "p.py:f", "numpy.copy", "<f8", "<f8"), 64 * scale)
    lines = survey.lines("t") + held.lines("t")[1:] + seen.records("t")[1:]
    lines += [
        {"kind": "site", "line": "p.py:3#ab", "within": "numpy/x.py:1", "func": "p.py:f",
         **dict.fromkeys(churn.SITE_SUMS, 8 * scale),
         "size": churn.Histogram().to_json(), "lifetime": churn.Histogram().to_json(),
         "tests": {}},
        {"kind": "volume", "func": "p.py:f", "self": scale, "self_allocations": 1,
         "inclusive": scale, "inclusive_allocations": 1},
        {"kind": "test", "test": "t", "tracked": True,
         **dict.fromkeys(churn.TEST_COUNTS, scale)},
        {"kind": "replica", "func": "p.py:g", "index": -1, "held": "p.py:h",
         "count": scale, "bytes": 8},
        {"kind": "retain", "func": "p.py:g", "where": "", "calls": 1, "held": 1,
         "drag": 10 * scale, "view": 8, "root": 80, "ratio": 10.0, "test": "t"},
        {"kind": "process", "test": "t", "minor_faults": 7 * scale, "major_faults": 0,
         "rss_start": 100, "rss_end": 100, "rss_peak": 100 + scale,
         "malloc": "absent"},
        *noise,
    ]  # fmt: skip
    path = tmp_path / name
    churn.append(path, lines)
    return path


def test_every_kind_of_fact_is_a_measure(tmp_path):
    got = churn.measures(churn.load(_facts(tmp_path, "a.jsonl")))
    keys = {key.split(" ")[0] for key, _ in got}
    assert keys == {
        "function", "site", "test", "array", "replica", "retain", "process", "copy"
    }  # fmt: skip
    assert got[("function p.py:f", "excess_max")] == 100
    assert got[("site p.py:3#ab -> numpy/x.py:1", "volume")] == 8
    assert got[("process t", "rss_growth")] == 1
    assert got[("copy p.py:3#ab numpy.copy <f8-><f8", "copied")] == 64
    assert got[("array p.py:g[-1] <f8", "bytes_max")] == 32


def test_the_diff_marks_deltas_within_noise(tmp_path):
    noisy = [
        {"kind": "noise_run", "runs": 3, "measures": 30},
        {"kind": "noise", "key": "process t", "metric": "minor_faults", "runs": 3,
         "min": 7, "max": 20, "spread": 13},
        {"kind": "noise", "key": "process t", "metric": "minor_faults", "runs": 3,
         "min": 7, "max": 9, "spread": 2},
    ]  # fmt: skip
    before = churn.load(_facts(tmp_path, "a.jsonl", noise=noisy))
    after = churn.load(_facts(tmp_path, "b.jsonl", scale=2))
    rows = {(r["key"], r["metric"]): r for r in churn.diff(before, after)}
    faults = rows[("process t", "minor_faults")]
    assert (faults["delta"], faults["noise"], faults["within_noise"]) == (7, 13, True)
    assert faults["ratio"] == 2
    excess = rows[("function p.py:f", "excess_max")]
    assert excess["noise"] == 0 and excess["within_noise"] is False
    assert ("function p.py:f", "calls") not in rows  # unchanged
    every = churn.diff(before, after, everything=True)
    assert len(every) > len(rows)
    plain = churn.diff(after, after, everything=True)
    assert all(r["noise"] is None and r["within_noise"] is None for r in plain)
    gone = churn.diff(before, churn.Facts())
    assert all(r["b"] is None and r["ratio"] is None for r in gone)


def test_the_command_writes_deltas_to_a_file_or_refuses_without_facts(tmp_path, capsys):
    before = _facts(tmp_path, "a.jsonl")
    after = _facts(tmp_path, "b.jsonl", scale=3)
    out = tmp_path / "d.jsonl"
    assert main(["churn", "diff", str(before), str(after), "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows and all(r["kind"] == "delta" for r in rows)
    assert "no noise estimate: churn collect --repeat 2" in capsys.readouterr().err
    assert main(["churn", "diff", str(before), str(tmp_path / "none.jsonl")]) == 2
    assert "no facts in" in capsys.readouterr().err


def test_noise_counts_a_measure_missing_from_a_run_as_zero(tmp_path):
    one = churn.load(_facts(tmp_path, "a.jsonl"))
    two = churn.load(_facts(tmp_path, "b.jsonl", scale=2))
    lines = churn.noise([one, two, churn.Facts()])
    assert (lines[0]["kind"], lines[0]["runs"]) == ("noise_run", 3)
    faults = next(r for r in lines[1:] if r["key"] == "process t"
                  and r["metric"] == "minor_faults")  # fmt: skip
    assert (faults["min"], faults["max"], faults["spread"]) == (0, 14, 14)
    assert churn.noise([]) == [{"kind": "noise_run", "runs": 0, "measures": 0}]


def test_process_counters_are_absent_not_zero(tmp_path):
    path = tmp_path / "p.jsonl"
    churn.append(
        path,
        process.Counters().lines("t")
        + [{"kind": "process", "test": "t", "minor_faults": 1, "major_faults": 0,
            "rss_start": "absent", "rss_end": "absent", "rss_peak": "absent",
            "malloc": "absent"}],
    )  # fmt: skip
    got = churn.measures(churn.load(path))
    assert ("process t", "rss_growth") not in got
    assert got[("process t", "minor_faults")] == 1


@pytest.mark.parametrize(
    "value, number", [(1, 1), (1.5, 1.5), (True, None), ("x", None)]
)
def test_only_numbers_are_measures(value, number):
    assert churn._number(value) == number  # pylint: disable=protected-access
