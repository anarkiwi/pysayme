"""Coverage of alternative and complementary whole-loop models."""

import json

import pytest

from tools.lab import design_report


def _row(*bundles, project="x", current=False, blockers=()):
    return {
        "project": project,
        "accepted": ["scalar", "index"] if current else [],
        "bundles": bundles,
        "blockers": blockers,
        "iteration": "direct",
    }


def test_options_and_overlaps():
    loops = {
        "p:1": _row([], current=True),
        "p:2": _row(["iteration"], ["calls"], ["calls", "iteration"]),
        "p:3": _row(["iteration", "collections"]),
        "q:1": _row(["calls", "branches"], project="y|z"),
        "r:1": _row(["nesting"], current=True),
        "s:1": _row(current=True, blockers=["return", "return", "yield"]),
        "s:2": _row(blockers=["yield"]),
    }
    summary = json.loads(json.dumps(design_report.summarize(loops)))
    assert summary["totals"] == {
        "inventory": 7,
        "baseline": 3,
        "modeled": 5,
        "programs": 3,
        "additional": 3,
        "union": 6,
        "residual": 2,
    }
    assert summary["projects"]["x"]["programs"] == 2
    assert summary["projects"]["y|z"]["union"] == 1
    assert summary["residual_by_iteration"] == {"direct": 2}
    assert summary["blockers"] == {"return": 1, "yield": 2}
    rows = {tuple(r["capabilities"]): r for r in summary["scenarios"]}
    assert len(rows) == 32
    assert rows[()]["modeled"] == 1
    assert rows["iteration", "calls"]["programs"] == 1
    assert rows["iteration", "calls"]["additional"] == 1
    assert rows["iteration", "collections"]["modeled"] == 3
    assert rows["calls", "branches"]["programs"] == 2
    assert summary["best_by_size"][2] == {
        "size": 2,
        "additional": 2,
        "choices": [["iteration", "collections"], ["calls", "branches"]],
    }
    text = design_report.markdown(summary)
    assert "y&#124;z" in text and "yield (2), return (1)" in text
    assert "| calls + branches | 3 | 2 | 2 | 5 | yes |" in text


def test_empty_inventory():
    summary = design_report.summarize({})
    assert summary["best_by_size"][0]["choices"] == [[]]
    assert summary["totals"]["modeled"] == 0
    assert "### Unmodeled" not in design_report.markdown(summary)


def test_invalid_capability():
    with pytest.raises(ValueError, match="unknown design capability xyz"):
        design_report.summarize({"p:1": _row(["xyz"])})
