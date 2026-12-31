"""Regression thresholds against a repeated baseline's observed maximum."""

import json

import pytest

from pysayme import churn, policy
from pysayme.cli import main


def _peak(size):
    return {
        **dict.fromkeys(churn.TEST_COUNTS, 0),
        "kind": "test",
        "test": "test_work",
        "tracked": True,
        "peak": size,
    }


@pytest.mark.parametrize("high_first", [False, True])
def test_raw_diff_and_saved_gate_agree_across_baseline_order(tmp_path, high_first):
    low, high = 16_019_523, 24_037_379
    initial = high if high_first else low
    header = churn.run_header("memray", 0, {}, {}, ["peak"])
    runs = []
    for size in (initial, low, high):
        facts = churn.Facts()
        facts.add(_peak(size), 0)
        runs.append(facts)
    baseline = str(tmp_path / "baseline.jsonl")
    churn.append(baseline, [header, _peak(initial), *churn.noise(runs)])
    for extra, status in ((5, 0), (1 << 20, 0), (3 << 20, 1)):
        after = str(tmp_path / f"after-{extra}.jsonl")
        saved = str(tmp_path / f"delta-{extra}.jsonl")
        churn.append(after, [header, _peak(high + extra)])
        assert main(["churn", "diff", baseline, after, "--out", saved]) == 0
        with open(saved, encoding="utf-8") as stream:
            row = json.load(stream)
        assert row["a"] == initial and row["baseline_max"] == high
        assert row["delta"] == high + extra - initial
        assert row["ratio"] == (high + extra) / initial
        assert main(["churn", "gate", baseline, after]) == status
        assert main(["churn", "gate", "--deltas", saved]) == status


def test_gate_uses_both_limits_and_ranks_growth_above_the_maximum():
    def measured(key, maximum, after):
        return dict(
            churn.delta_row(key, "peak", 100, after, maximum - 100),
            baseline_max=maximum,
        )

    rows = [
        measured("test under_floor", 100, 125),
        measured("test under_ratio", 400, 499),
        measured("test boundary", 200, 250),
        measured("test larger", 100, 175),
    ]
    rules = policy.Policy(gate_min_bytes=50, gate_ratio=1.25)
    found = policy.regressions(rows, rules)
    assert [(r["key"], r["gate_delta"], r["gate_ratio"]) for r in found] == [
        ("test larger", 75, 1.75),
        ("test boundary", 50, 1.25),
    ]


def test_module_initialization_is_diagnostic_only():
    def run(size):
        facts = churn.Facts()
        for func in ("pkg.py:<module>", "pkg.py:compute"):
            facts.add(
                {
                    "kind": "totals",
                    "func": func,
                    "calls": 1,
                    "input": 0,
                    "excess": size,
                },
                0,
            )
        return facts

    changes = churn.diff(run(33 << 20), run(40 << 20))
    assert len(changes) == 2
    assert [r["key"] for r in policy.regressions(changes)] == [
        "function pkg.py:compute"
    ]


def test_noise_ranges_merge_and_candidate_spread_remains_separate():
    def measured(value, *ranges):
        facts = churn.Facts()
        facts.add(_peak(value), 0)
        for low, high in ranges:
            facts.add(
                {
                    "kind": "noise",
                    "key": "test test_work",
                    "metric": "peak",
                    "runs": 3,
                    "min": low,
                    "max": high,
                    "spread": high - low,
                },
                0,
            )
        return facts

    baseline = measured(100, (100, 150), (190, 200))
    rules = policy.Policy(gate_min_bytes=1)
    for spread, fails in ((40, False), (39, True)):
        after = measured(240, (240 - spread, 240))
        rows = churn.diff(baseline, after)
        assert rows[0]["baseline_max"] == 200
        assert rows[0]["noise"] == 100
        assert rows[0]["after_noise"] == spread
        assert bool(policy.regressions(rows, rules)) == fails


def test_peak_failure_warns_about_unobserved_thread_overlap(tmp_path, capsys):
    saved = tmp_path / "delta"
    row = churn.delta_row("test test_work", "peak", 16 << 20, 24 << 20, 0)
    saved.write_text(json.dumps(row) + "\n")
    assert main(["churn", "gate", "--deltas", str(saved)]) == 1
    err = capsys.readouterr().err
    assert "threaded tests" in err and "churn collect --repeat" in err
