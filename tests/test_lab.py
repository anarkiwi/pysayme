"""Lab corpus lifecycle and replay across projection choices."""

import ast
from functools import partial
import json
import os
from pathlib import Path
import sys

import pytest

from tools.lab import corpus, experiment, pipeline, projections, store
from tools.lab.__main__ import main

pytest.importorskip("duckdb")
MANIFEST = Path(corpus.__file__).with_name("corpus.toml")


def _command(monkeypatch, work, *args):
    monkeypatch.setattr(sys, "argv", ["lab", "--work", str(work), *map(str, args)])
    main()


def test_replay_and_lower(tmp_path, monkeypatch, capsys):
    _command(monkeypatch, tmp_path, "extract", MANIFEST)
    counts = json.loads(capsys.readouterr().out)
    assert counts["operations"] > counts["bindings"] > counts["loops"]
    directory = tmp_path / "facts"
    with pytest.raises(FileExistsError):
        store.extract(MANIFEST, directory)
    for key, program, tree in store.replay(directory, "holdout"):
        assert key == program.key
        assert ast.dump(tree) == ast.dump(ast.parse(program.source)), program.path
    _command(monkeypatch, tmp_path, "lower")
    data = json.loads((tmp_path / "holdout.json").read_text())
    assert data["checks"] and all(data["checks"].values())
    assert {row["task"] for row in data["cases"].values()} == {
        "scalar",
        "affine",
        "index",
        "fold",
    }
    assert all(row["reason"] for row in data["rejected"])
    _command(monkeypatch, tmp_path, "diagnose", "--project", "parity")
    diagnosis = experiment.read(tmp_path, "diagnosis")
    (key,) = diagnosis["fold_review"]["accepted"]
    assert diagnosis["loops"][key]["location"] == "parity/selected-bits:3"
    _command(monkeypatch, tmp_path, "diagnose", "--project", "staged")
    _command(monkeypatch, tmp_path, "recommend")
    _command(monkeypatch, tmp_path, "report")
    diagnosis = experiment.read(tmp_path, "diagnosis")
    (accepted,) = diagnosis["fold_review"]["accepted"]
    (evidence,) = diagnosis["loops"][accepted]["slices"]
    assert len(evidence["statements"]) == 3
    report = (tmp_path / "report.md").read_text()
    assert "Accepted 1/2 loops across 2 candidate updates" in report
    assert "call outside slice (1)" in report
    monkeypatch.setattr(store, "VERSION", {"schema": -1})
    with pytest.raises(ValueError, match="schema"):
        list(store.replay(directory, "holdout"))


@pytest.mark.parametrize(
    "change,reason",
    [
        ('split="holdout"', "leakage"),
        ('split="train"', "duplicate"),
        ('split="other"', "invalid"),
    ],
)
def test_reject_bad_manifest(tmp_path, change, reason):
    case = '[[case]]\nfamily="x"\nname="f"\nsource="pass"\nexpected={}\n'
    path = tmp_path / "bad.toml"
    other = case.replace('name="f"', 'name="g"') if reason == "leakage" else case
    path.write_text(case + 'split="train"\n' + other + change)
    with pytest.raises(ValueError, match=reason):
        store.extract(path, tmp_path / "facts")
    assert not (tmp_path / "facts").exists()


def test_invalid_objectives(monkeypatch):
    for expected in ({"foo": True}, {"scalar": {}}):
        program = corpus.Program("a", "rev", "x", "train", "pass", expected)

        def examples(*_, item=program):
            yield item.key, item, ast.parse(item.source)

        monkeypatch.setattr(store, "replay", examples)
        with pytest.raises(ValueError):
            projections.project(None, "train")


def test_pipeline_contract():
    with pytest.raises(ValueError, match="illegal"):
        pipeline.run("affine", {}, ["cse"], "missing")
    assert pipeline.run("scalar", {}, [], "missing") == ({}, 0)


def test_mlir_trial(tmp_path, monkeypatch, capsys):
    opt = os.getenv("LAB_OPT")
    if not opt:
        pytest.skip("MLIR lab integration")
    _command(monkeypatch, tmp_path, "extract", MANIFEST)
    _command(monkeypatch, tmp_path, "lower")
    data = json.loads((tmp_path / "train.json").read_text())
    capsys.readouterr()
    for task, passes in pipeline.PASSES.items():
        _command(monkeypatch, tmp_path, "--opt", opt, "trial", task, *passes)
        result = json.loads(capsys.readouterr().out)
        assert result["elapsed_ns"] > 0
        assert result["observed"]
        for name, outcome in result["observed"].items():
            expected = data["cases"][name]["expected"]
            if expected is not None:
                assert outcome == expected


def test_zero_budget_reports_unsatisfied_objectives(tmp_path, monkeypatch):
    opt = os.getenv("LAB_OPT")
    if not opt:
        pytest.skip("MLIR lab integration")
    _command(monkeypatch, tmp_path, "extract", MANIFEST)
    _command(monkeypatch, tmp_path, "lower")
    _command(monkeypatch, tmp_path, "--opt", opt, "explore", "--depth", 0)
    _command(monkeypatch, tmp_path, "minimize")
    with pytest.raises(SystemExit, match="1"):
        _command(monkeypatch, tmp_path, "--opt", opt, "validate")
    with pytest.raises(SystemExit, match="1"):
        _command(monkeypatch, tmp_path, "report")
    text = (tmp_path / "report.md").read_text()
    assert "empty pipeline" in text and "pointwise/inplace" in text
    assert "extract.py:176" in text and "shingle window" in text


def test_frozen_replay(tmp_path, monkeypatch):
    run = partial(_command, monkeypatch)
    manifest = tmp_path / "cursor.toml"
    spec = """[[case]]
family="sample"
name="window"
split="holdout"
expected={}
source='''
def f(xs, values):
    for pos, entry in enumerate(xs):
        use(values[pos % 5], entry)
    for value in [1,2,3]:
        consume(value)
'''
"""
    manifest.write_text(spec)
    baseline = tmp_path / "before"
    run(tmp_path, "extract", manifest)
    run(
        tmp_path,
        "lower",
        "--output",
        baseline,
        "--disable",
        "enumerate induction",
        "--disable",
        "integer remainder",
    )
    run(baseline, "diagnose")
    run(baseline, "recommend")
    with pytest.raises(ValueError, match="additional capabilities"):
        run(baseline, "verify", "--baseline", baseline)
    run(tmp_path, "lower")
    run(tmp_path, "verify", "--baseline", baseline)
    report = experiment.read(tmp_path, "verification")
    assert report["source"] == "frontier"
    assert len(report["gained"]) == 1
    assert report["precision"] == report["recall"] == 1
    run(tmp_path, "diagnose")
    run(tmp_path, "recommend")
    run(tmp_path, "report")
    text = (tmp_path / "report.md").read_text()
    assert "Observed gains — 1" in text and "sequence (1)" in text
    run(tmp_path, "lower", "--disable", "enumerate induction")
    run(tmp_path, "diagnose")
    run(tmp_path, "recommend")
    with pytest.raises(ValueError, match="stale verification"):
        run(tmp_path, "report")
    (baseline / "recommendations.json").write_text(json.dumps({"input": "changed"}))
    with pytest.raises(ValueError, match="stale baseline"):
        run(tmp_path, "verify", "--baseline", baseline)
