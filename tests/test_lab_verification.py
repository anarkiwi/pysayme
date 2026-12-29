"""Prediction verification checks source identity and individual projections."""

import pytest

from tools.lab import discovery, verification

pytest.importorskip("duckdb")


def _holdout(accepted):
    cases, rejected = {}, []
    for op in range(3):
        for task in ("index", "scalar"):
            row = {
                "task": task,
                "op": op,
                "program": "hash",
                "location": f"p/a.py:{op+1}",
            }
            if (op, task) in accepted:
                cases[f"{op}_{task}"] = row
            else:
                rejected.append(
                    {
                        **row,
                        "reason": "unsupported",
                        "needs": ["integer remainder"],
                        "barriers": [],
                    }
                )
    return {"cases": cases, "rejected": rejected}


def test_equal_totals_hide_mismatches_and_regressions():
    before = discovery.diagnose(_holdout({(0, "index"), (0, "scalar")}), [])
    after = _holdout({(0, "scalar"), (2, "index")})
    enabled = {"integer remainder"}
    plan = {"frontier": [{"capabilities": list(enabled), "loops": ["hash:1"]}]}
    result = verification.compare(before, plan, after, enabled)
    assert result["false_positives"] == ["hash:1"]
    assert result["false_negatives"] == ["hash:2"]
    assert result["regressions"] == {"hash:0": ["index"]}
    assert result["precision"] == result["recall"] == 0
    assert len(list(verification.failures(result))) == 3
    assert "p/a.py:3" in "\n".join(verification.lines(result))
    plan["frontier"][0]["loops"] = ["other:1"]
    with pytest.raises(ValueError, match="outside baseline"):
        verification.compare(before, plan, after, enabled)


def test_missing_or_changed_inventory():
    raw = _holdout(set())
    before = discovery.diagnose(raw, [])
    plan = {"frontier": []}
    result = verification.compare(before, plan, raw, {"enumerate induction"})
    assert result["precision"] is None and result["recall"] is None
    assert "undefined" in "\n".join(verification.lines(result))
    raw["rejected"].pop()
    with pytest.raises(ValueError, match="projection inventory"):
        verification.compare(before, plan, raw, set())
    raw["rejected"].pop()
    with pytest.raises(ValueError, match="loop inventory"):
        verification.compare(before, plan, raw, set())
