"""Comparing two runs' memory facts, measure by measure, against run-to-run noise."""

import json

import numpy as np
import pytest

from conftest import collect
from pysayme import arrays, churn, copies, policy, process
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
    lines = survey.records() + held.records()[1:] + seen.records()[1:]
    lines += [
        {"kind": "site", "line": "p.py:3#ab", "within": "numpy/x.py:1", "func": "p.py:f",
         **dict.fromkeys(churn.SITE_SUMS, 8 * scale),
         "size": churn.Histogram().to_json(), "lifetime": churn.Histogram().to_json(),
         "tests": {}},
        {"kind": "volume", "func": "p.py:f", "self": 8 * scale, "self_allocations": 1,
         "inclusive": 8 * scale, "inclusive_allocations": 1},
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
    none = tmp_path / "none.jsonl"
    assert main(["churn", "diff", str(before), str(none)]) == 2
    assert capsys.readouterr().err == f"pysayme: no facts in {none}\n"
    assert main(["churn", "diff", str(none), str(tmp_path / "gone.jsonl")]) == 2
    assert capsys.readouterr().err == f"pysayme: no facts in {none}\n"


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
        process.Counters().records()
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
    assert churn.number(value) == number


def _delta(metric, a, b, noise=None, key="test t"):
    return churn.delta_row(key, metric, a, b, noise)


def test_regressions_grew_past_both_limits_outside_noise():
    big = 4 << 20
    rows = [
        _delta("volume", big, 2 * big),  # a regression
        _delta("volume", big, 2 * big, noise=big, key="noisy"),  # within its noise
        _delta("volume", big, 2 * big, noise=1, key="measured"),  # outside it
        _delta("volume", 100 * big, 101 * big, key="relative"),  # under the ratio
        _delta("volume", 1, 1 << 19, key="absolute"),  # under the floor
        _delta("volume", None, big, key="new"),
        _delta("volume", 0, big, key="zero"),
        _delta("volume", big, 3 * big, key="site p.py:3#ab"),
        _delta("volume", 2 * big, big, key="shrunk"),
        _delta("minor_faults", 100, 5000, key="faults"),  # counts: their own floor
        _delta("minor_faults", 100, 500, key="few"),
        _delta("calls", 1, 10**6, key="asked"),  # ignored: what the tests asked
        {"kind": "other"},
    ]
    found = policy.regressions(rows)
    assert [(r["key"], r["metric"]) for r in found] == [
        ("faults", "minor_faults"), ("measured", "volume"), ("test t", "volume"),
        ("zero", "volume"),
    ]  # fmt: skip
    assert found[1]["limit_ratio"] == 1.1 and found[1]["limit_floor"] == 1 << 20
    rules = policy.Policy(
        gate_metrics={"volume": {"ratio": 1.005}, "minor_faults": {"floor": 10**4}},
        gate_ignore=(),
    )
    keys = {r["key"] for r in policy.regressions(rows, rules)}
    assert keys == {"zero", "measured", "test t", "relative", "asked"}
    assert policy.gate_limits("minor_faults", rules) == (1.1, 10**4)


def test_the_gate_command_fails_on_a_regression_and_diff_does_not(tmp_path, capsys):
    before = _facts(tmp_path, "a.jsonl")
    after = _facts(tmp_path, "b.jsonl", scale=1 << 20)
    assert main(["churn", "diff", str(before), str(after)]) == 0
    capsys.readouterr()
    assert main(["churn", "gate", str(before), str(after)]) == 1
    out, err = capsys.readouterr()
    assert "  copy p.py:3#ab numpy.copy <f8-><f8 copied: 0 kB -> 67.1 MB" in out
    assert "  process t minor_faults: 7 -> 7340032 (+7340025, 1048576.00x;" in out
    assert "    related site p.py:3#ab -> numpy/x.py:1 volume" in out
    assert "regressions among" in err and "no noise estimate" in err
    assert main(["churn", "gate", str(before), str(before)]) == 0
    assert main(["churn", "gate", "--ratio", "1e9", str(before), str(after)]) == 0
    capsys.readouterr()
    assert main(["churn", "gate", "--min-bytes", "1", "--min-count", "1",
                 str(before), str(_facts(tmp_path, "c.jsonl", scale=2))]) == 1  # fmt: skip
    deltas = tmp_path / "d.jsonl"
    main(["churn", "diff", str(before), str(after), "--out", str(deltas)])
    capsys.readouterr()
    assert main(["churn", "gate", "--deltas", str(deltas)]) == 1
    assert out == capsys.readouterr().out
    assert main(["churn", "gate", str(before)]) == 2
    assert "two facts files or --deltas" in capsys.readouterr().err
    none = tmp_path / "none.jsonl"
    assert main(["churn", "gate", str(none), str(before)]) == 2
    assert capsys.readouterr().err == f"pysayme: no facts in {none}\n"


def test_a_noise_estimate_quiets_the_gate(tmp_path, capsys):
    noisy = [{"kind": "noise_run", "runs": 2, "measures": 1}] + [
        {"kind": "noise", "key": key, "metric": metric, "runs": 2, "min": 0,
         "max": 1 << 40, "spread": 1 << 40}
        for key, metric in churn.measures(churn.load(_facts(tmp_path, "m.jsonl")))
    ]  # fmt: skip
    before = _facts(tmp_path, "a.jsonl", noise=noisy)
    after = _facts(tmp_path, "b.jsonl", scale=1 << 20)
    assert main(["churn", "gate", str(before), str(after)]) == 0
    assert "no noise estimate" not in capsys.readouterr().err


def test_a_policy_file_sets_limits_per_metric(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text(
        "gate-ratio = 1.5\ngate-ignore = []\n[gate-metrics]\nvolume = {floor = 0}\n"
    )
    rules = policy.read_policy(path)
    assert policy.gate_limits("volume", rules) == (1.5, 0)
    assert policy.gate_limits("drag", rules) == (1.5, 1 << 20)
    assert not rules.gate_ignore
    path.write_text("[gate-metrics]\nvolume = {limit = 2}\n")
    with pytest.raises(ValueError, match="gate-metrics.volume: a table of ratio"):
        policy.read_policy(path)


def test_gate_explains_shared_growth_but_accepts_new_helpers_and_arena_moves(
    tmp_path, capsys
):
    mib = 1 << 20
    rows = [
        _delta("self_volume", None, 8 * mib, key="function p.py:helper"),
        _delta("peak", 8 * mib, 2 * mib),
        _delta("mapped", 0, mib, key="site p.py:2#ab"),
        _delta("outlived", 0, mib, key="site p.py:2#ab"),
        dict(_delta("volume", None, 8 * mib, key="site p.py:4#cd"), tests=["t"]),
        dict(_delta("volume", None, 20 * mib, key="site p.py:8#ef"), tests=["other"]),
    ]
    path = tmp_path / "delta.jsonl"
    args = ["churn", "gate", "--deltas", str(path)]
    churn.append(path, rows)
    assert main(args) == 0
    out, err = capsys.readouterr()
    assert not out and "3 new measures" in err
    churn.append(path, [_delta("volume", mib, 9 * mib)])
    assert main(args) == 1
    out, err = capsys.readouterr()
    assert "related site p.py:4#cd volume (new, " in out
    assert "p.py:8" not in out and "1 regressions among" in err
