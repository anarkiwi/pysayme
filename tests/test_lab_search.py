"""Capability costs, harmful passes, state merging and independent replay."""

import json

import pytest

from tools.lab import experiment, pipeline, search

pytest.importorskip("stoneburner_mlir")


def _graph():
    def state(a, b, safe=True, **edges):
        return {
            "observed": {"first": a, "second": b, "forbidden": not safe},
            "edges": {k: {"to": v} for k, v in edges.items()},
        }

    return {
        "depth": 2,
        "root": "base",
        "expected": {"first": True, "second": True, "forbidden": False},
        "states": {
            "base": state(False, False, x="one", y="two", z="both", bad="unsafe"),
            "one": state(True, False, x="one", y="both", z="both", bad="unsafe"),
            "two": state(False, True, x="two", y="two", z="both", bad="unsafe"),
            "both": state(True, True, x="both", y="both", z="both", bad="unsafe"),
            "unsafe": state(
                True, True, False, x="unsafe", y="unsafe", z="unsafe", bad="unsafe"
            ),
        },
    }


def test_minimum_depends_on_cost_and_order():
    graph = _graph()
    unit = search.minimize(graph, {})
    assert unit["selected"]["passes"] == ["z"]
    weighted = search.minimize(graph, {"z": 3, "bad": 0.1})
    assert weighted["selected"]["passes"] == ["x", "y"]
    assert weighted["ablations"]["y"]["lost"] == ["second"]
    assert weighted["order_witnesses"] == [
        {"passes": ["y", "x"], "matched": ["forbidden", "second"], "unsafe": []}
    ]
    assert weighted["ordering"] == {"count": 1, "before": [("x", "y")]}
    evidence = weighted["corpus"]
    assert evidence["candidate"] == ("x", "y")
    assert "second" in evidence["witnesses"]
    assert {p["operation"] for p in evidence["probes"]} == {"remove", "swap"}
    assert weighted["cover"]["cost"] == 2
    assert all("bad" not in row["passes"] for row in weighted["frontier"])


def test_cover_is_an_upper_bound_on_one_pipeline():
    graph = _graph()
    graph["depth"] = 1
    del graph["states"]["base"]["edges"]["z"]
    plan = search.minimize(graph, {})
    assert len(plan["selected"]["matched"]) == 2
    assert plan["cover"]["passes"] == ["x", "y"]
    assert len(plan["cover"]["matched"]) == 3
    graph["root"] = "unsafe"
    with pytest.raises(ValueError, match="safe"):
        search.minimize(graph, {})


def test_repetition_and_cycle():
    graph = _graph()
    graph["states"]["base"]["edges"] = {"x": {"to": "one"}}
    graph["states"]["one"]["edges"] = {"x": {"to": "both"}}
    result = search.minimize(graph, {})
    assert result["selected"]["passes"] == ["x", "x"]
    assert result["selected"]["cost"] == 1


@pytest.mark.parametrize("weights", [{"bogus": 1}, {"cse": 0}, {"cse": float("nan")}])
def test_invalid_costs(weights):
    with pytest.raises(ValueError, match="costs"):
        search.costs(weights)


def test_experiment_invariants():
    holdout = {"split": "holdout", "cases": {}}
    train = {"split": "train", "cases": {}}
    with pytest.raises(ValueError, match="training"):
        search.explore("scalar", holdout, 0, None)
    with pytest.raises(ValueError, match="labeled"):
        search.explore("scalar", train, 0, None)
    with pytest.raises(ValueError, match="split"):
        search.validate("scalar", {}, train, train, None)
    plan = {"selected": {"matched": ["missing"], "passes": []}}
    with pytest.raises(ValueError, match="reproduce"):
        search.validate("scalar", plan, train, holdout, None)


def test_failed_holdout_does_not_select_passes(tmp_path, monkeypatch):
    def transform(_, functions, passes, executable):
        assert executable == "test"
        return {
            k: ("affine.parallel " if "affine-parallelize" in passes else "affine.for ")
            + k
            for k in functions
        }, 1

    monkeypatch.setattr(pipeline, "run", transform)
    monkeypatch.setattr(pipeline, "version", lambda _: "mock")
    monkeypatch.setattr(experiment.projections, "KINDS", ("affine",))
    for split in ("train", "holdout"):
        case = {
            "task": "affine",
            "ir": "input",
            "location": split,
            "expected": split == "train",
            "requires": [],
        }
        data = {"split": split, "cases": {split: case}, "rejected": [], "checks": {}}
        (tmp_path / f"{split}.json").write_text(json.dumps(data))
    assert experiment.explore(tmp_path, 2, "test") == {"affine": 2}
    assert experiment.minimize(tmp_path, {}) == {"affine": ["affine-parallelize"]}
    plans = experiment.read(tmp_path, "plans")
    assert plans["plans"]["affine"]["paired"]["improved"] == ["train"]
    assert not plans["plans"]["affine"]["corpus"]["holdout"]
    with monkeypatch.context() as frozen:
        frozen.setattr(
            pipeline, "run", lambda *_: pytest.fail("offline replay ran MLIR")
        )
        experiment.minimize(tmp_path, {"affine-parallelize": 3})
        replay = experiment.read(tmp_path, "plans")["plans"]["affine"]
        assert replay["selected"]["cost"] == 3
        assert replay["study"] == plans["plans"]["affine"]["study"]
        frozen.setattr(experiment, "version", lambda _: "changed")
        with pytest.raises(ValueError, match="Stoneburner changed"):
            experiment.minimize(tmp_path, {})
    assert experiment.validate(tmp_path, "test") == {"failures": ["holdout"]}
    experiment.report(tmp_path)
    assert "Failed expectations" in (tmp_path / "report.md").read_text()
    (tmp_path / "train.json").write_text("{}")
    with pytest.raises(ValueError, match="stale"):
        experiment.report(tmp_path)
    with pytest.raises(ValueError, match="changed"):
        experiment.validate(tmp_path, "test")
    monkeypatch.setattr(pipeline, "PASSES", {})
    with pytest.raises(ValueError, match="registry"):
        experiment.minimize(tmp_path, {})


def test_function_pipeline(monkeypatch):
    calls = []
    functions = {"probe": "func.func @probe() { return }"}

    def split(argv, modules):
        calls.append(argv)
        return list(modules), 7

    monkeypatch.setattr(pipeline, "split_input", split)
    steps = ["cse", "canonicalize", "cse"]
    assert pipeline.run("scalar", functions, steps, "opt") == (functions, 7)
    assert pipeline.verify(functions, "opt") == (functions, 7)
    assert calls == [
        ["opt", "--pass-pipeline=builtin.module(func.func(cse,canonicalize,cse))"],
        ["opt"],
    ]
