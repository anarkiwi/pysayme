"""Counterfactual coverage with competing and complementary assumptions."""

import json

import pytest

from tools.lab import ceiling_report


def _row(*bundles, accepted=(), project="example", iteration="range", shape=True):
    return {
        "project": project,
        "iteration": iteration,
        "accepted": list(accepted),
        "bundles": list(bundles),
        "shape": ["index", "scalar"] if shape else [],
        "residual": {"affine": "non-affine", "scalar": "unsupported expression"},
    }


def test_union_and_residuals():
    loops = {
        "a": _row(accepted=("scalar", "index")),
        "b": _row(["types"], ["flow", "alias"]),
        "c": _row(["flow", "alias"], ["types"]),
        "d": _row(["calls", "types"], ["flow", "alias", "calls"]),
        "e": _row(iteration="while", shape=False),
        "f": _row(project="other|project"),
    }
    summary = json.loads(json.dumps(ceiling_report.summarize(loops)))
    assert summary["totals"] == {
        "inventory": 6,
        "baseline": 1,
        "projected": 4,
        "additional": 3,
        "residual": 2,
        "shape": 5,
    }
    assert summary["projects"]["example"]["projected"] == 4
    assert summary["residual_by_iteration"] == {"range": 1, "while": 1}
    assert summary["residual_by_task"] == {
        "affine": {"non-affine": 2},
        "scalar": {"unsupported expression": 2},
    }
    gains = {
        tuple(row["capabilities"]): row["additional"] for row in summary["scenarios"]
    }
    assert len(gains) == 16
    assert gains[()] == gains["alias",] == 0
    assert gains["types",] == gains["alias", "flow"] == 2
    assert gains[ceiling_report.CAPABILITIES] == 3
    assert summary["minimal_maximizers"] == [
        ["types", "calls"],
        ["calls", "alias", "flow"],
    ]
    assert summary["best_by_size"][2]["choices"] == [["types", "calls"]]
    assert len(summary["best_by_size"][3]["choices"]) == 3
    report = ceiling_report.markdown(summary)
    assert "other&#124;project" in report and "while (1)" in report
    assert "| types + calls | 4 | 3 | yes |" in report


def test_no_possible_gain():
    summary = ceiling_report.summarize({})
    assert summary["minimal_maximizers"] == [[]]
    assert len(summary["best_by_size"][2]["choices"]) == 6
    assert "Remaining loops with all assumptions" not in ceiling_report.markdown(
        summary
    )


@pytest.mark.parametrize("bundle", [[], ["unknown"]])
def test_malformed_bundle(bundle):
    with pytest.raises(ValueError, match="bundle"):
        ceiling_report.summarize({"a": _row(bundle)})
