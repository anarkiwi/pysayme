"""Per-case evidence for the chosen pipeline against its empty baseline."""

import json

import pytest

from tools.lab import paired

pytest.importorskip("stoneburner_mlir")


def _graph():
    return {
        "root": "base",
        "expected": {"a": True, "b": True, "c": False},
        "states": {
            "base": {
                "observed": {"a": False, "b": True, "c": False},
                "edges": {"x": {"to": "one"}},
            },
            "one": {
                "observed": {"a": True, "b": False, "c": False},
                "edges": {"y": {"to": "two"}},
            },
            "two": {"observed": {"a": True, "b": True, "c": False}},
        },
    }


def test_paired_match_changes(tmp_path):
    context = {"graph": "first"}
    view = paired.compare(tmp_path, "affine", _graph(), ["x"], context)
    assert view == {"improved": ["a"], "regressed": ["b"], "recommended": False}
    assert paired.compare(tmp_path, "affine", _graph(), ["x"], context) == view
    with pytest.raises(ValueError, match="different study"):
        paired.compare(tmp_path, "affine", _graph(), ["x"], {"graph": "second"})


def test_paired_improvement(tmp_path):
    view = paired.compare(tmp_path, "affine", _graph(), ["x", "y"], {"graph": "full"})
    assert view == {"improved": ["a"], "regressed": [], "recommended": True}
    rows = json.loads((tmp_path / "result.json").read_text())["measurements"]
    assert rows["builtin.module(func.func(x,y))"]["affine"]["a"]["matched"] == 1


def test_paired_empty_selection(tmp_path):
    view = paired.compare(tmp_path, "affine", _graph(), [], {"graph": "baseline"})
    assert view == {"improved": [], "regressed": [], "recommended": False}


def test_paired_rejects_unsafe_challenger(tmp_path):
    graph = _graph()
    graph["states"]["one"]["observed"]["c"] = True
    with pytest.raises(ValueError, match="affine/c: Rejected: forbidden"):
        paired.compare(tmp_path, "affine", graph, ["x"], {"graph": "unsafe"})
