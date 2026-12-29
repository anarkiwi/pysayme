"""Eligibility interventions on replayed programs and their baseline decisions."""

import os
import sys

import pytest

from tools.lab import ceiling, corpus, experiment, store
from tools.lab.__main__ import main

_SOURCE = """
def f(xs, a, b, n, k):
    for i in range(n):
        a[i] = b[i]
    for i in range(n):
        a[i] = b[i*i]
    for i in range(n):
        y = i + k
    for i in range(n):
        use(xs[i+k])
    for i in range(n):
        use(xs[i+1])
    for x in xs:
        use(x)

def g(xs, k):
    z = lambda x:x
    for i in range(5):
        use(xs[i+k])
    for i in range(5):
        use(xs[i+1])

def h(xs):
    acc = 0
    for x in xs:
        acc ^= x
    return acc

def pure(xs: list[int]):
    acc = 0
    for x in xs:
        t = transform(x)
        acc ^= t
    return acc

def dead():
    return
    for i in range(10):
        x = i + 2

def regional(xs: list[int]):
    z = lambda x:x
    acc = 0
    for x in xs:
        t = x
        acc ^= t
    return acc
"""


@pytest.fixture(name="replay")
def _replay(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    programs = [
        corpus.Program("example", "1", "a.py", "holdout", _SOURCE, {}),
        corpus.Program("other", "2", "b.py", "train", "for i in range(2): pass", {}),
    ]
    monkeypatch.setattr(corpus, "programs", lambda _: programs)
    store.extract(None, tmp_path / "facts")
    monkeypatch.setattr(sys, "argv", ["lab", "--work", str(tmp_path), "lower"])
    main()
    return tmp_path


def test_counterfactuals(replay, monkeypatch):
    original = (replay / "holdout.json").read_bytes()
    monkeypatch.setattr(
        sys, "argv", ["lab", "--work", str(replay), "ceiling", "--project", "example"]
    )
    main()
    assert original == (replay / "holdout.json").read_bytes()
    report = experiment.read(replay, "ceiling")
    rows = sorted(
        report["loops"].values(), key=lambda r: int(r["location"].rsplit(":", 1)[1])
    )
    assert len(rows) == 12
    assert rows[0]["bundles"] == [["alias"]]
    assert rows[1]["residual"]["affine"] == "non-affine index"
    assert rows[1]["accepted"] == ["index"] and not rows[1]["bundles"]
    assert rows[2]["required"] == {"scalar": ["types"]}
    assert rows[3]["required"] == {"index": ["types"]}
    assert rows[4]["accepted"] == ["index"]
    assert not rows[5]["shape"]
    assert rows[6]["bundles"] == [["flow", "types"]]
    assert rows[7]["bundles"] == [["flow"]]
    assert rows[8]["required"] == {"fold": ["types"]}
    assert rows[9]["baseline_reasons"]["fold"] == "call in slice"
    assert rows[9]["residual"]["fold"] == "unsupported temporary expression"
    assert not rows[10]["bundles"]
    assert set(rows[10]["residual"].values()) == {"unreachable"}
    assert rows[11]["required"] == {"fold": ["flow"]}
    assert report["summary"]["totals"]["projected"] == 9
    assert "Outside every projection shape" in (replay / "ceiling.md").read_text()


def test_invalid_inputs(replay):
    with pytest.raises(ValueError, match="unknown project"):
        ceiling.run(replay, ["missing"])
    data = experiment.read(replay, "holdout")
    data["rejected"][0]["reason"] = "stale"
    experiment.save(replay, "holdout", data)
    with pytest.raises(ValueError, match="baseline mismatch"):
        ceiling.run(replay, [])


@pytest.mark.skipif(not os.getenv("LAB_OPT"), reason="MLIR lab integration")
def test_verify_ir(replay):
    ceiling.run(replay, ["example"], os.environ["LAB_OPT"])
    report = experiment.read(replay, "ceiling")
    assert report["summary"]["verified_ir"] == {"index": 3, "fold": 2, "scalar": 1}
