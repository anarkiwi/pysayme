"""Production coverage across all syntax, before ranking or projection."""

import sys

import pytest

from pysayme import Config
from tools.lab import audit, corpus, experiment, facts, store
from tools.lab.__main__ import main


def _rows(source, path="example.py"):
    tree = facts.replay(
        row for table, row in facts.rows("key", source) if table == "operations"
    )
    return {
        row["line"]: dict(row, op=op) for op, row in audit.inspect(tree, path, Config())
    }


def test_scope_boundaries():
    source = """
class C:
    for x in xs: pass
    @njit
    def compiled(self, xs):
        for x in xs: pass
    async def work(self,xs):
        async for x in xs: pass
def f(xs):
    for x in xs:
        for y in x: work(y)
"""
    rows = _rows(source)
    assert set(rows) == {3, 6, 8, 10, 11}
    assert rows[3]["exclusion"] == "class body"
    assert (
        rows[6]["scope"] == "C.compiled" and rows[6]["exclusion"] == "compiled function"
    )
    assert rows[8]["exclusion"] == "async iteration"
    assert rows[11]["parent"] == rows[10]["op"]
    assert rows[10]["advisor"]["findings"][0]["kind"] == "PARALLEL"
    assert rows[11]["advisor"]["reason"] == "outer loop advised"
    assert rows[10]["vectorizer"]["reason"] == "no array import"
    assert rows[10]["review"] == ["unknown dependence", "unresolved call"]
    assert rows[10]["sites"]["unresolved"] == rows[11]["sites"]["unresolved"]
    excluded = _rows(source, "tests/test_example.py")
    assert excluded[10]["advisor"]["reason"] == "excluded file"
    assert not excluded[10]["review"]


def test_control_flow():
    source = """
def f(xs):
    a=lambda x:x
    for x in xs:
        for y in x: work(y)
    for x in xs: yield x
    try:
        for x in xs: pass
    finally:
        close()
def g(xs):
    return
    for x in xs: pass
"""
    rows = _rows(source)
    assert rows[4]["cfg"]["status"] == "opaque outside only"
    assert rows[4]["cfg"]["regional"] and not rows[6]["cfg"]["regional"]
    assert rows[4]["cfg"]["outside"] and not rows[4]["cfg"]["inside"]
    assert "incomplete control flow" in rows[4]["review"]
    assert rows[6]["cfg"]["status"] == "opaque inside"
    assert rows[8]["cfg"]["status"] == "no header"
    assert rows[13]["cfg"]["status"] == "unreachable"


def test_evidence():
    source = """
import numpy as np
def run(xs, n:int):
    output=[]
    for x in xs:
        for v in x:
            output.append(expensive(v,n))
    return output
"""
    rows = _rows(source)
    outer = rows[5]
    assert outer["dependency"] == "shared-write"
    assert outer["advisor"]["parallel_check"] == "ordered collection"
    assert "shared write" in outer["review"]
    assert outer["vectorizer"]["reason"] != "no array import"
    assert set(outer["scalar_hints"].values()) == {"int"}
    assert set(outer["origins"].values()) == set(outer["sites"]["shared_writes"])


def test_corpus(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    programs = [
        corpus.Program("empty", "1", "a.py", "train", "pass", {}),
        corpus.Program("app", "2", "file.py", "holdout", "for i in range(2): pass", {}),
    ]
    monkeypatch.setattr(corpus, "programs", lambda _: programs)
    store.extract(None, tmp_path / "facts")
    counts = audit.run(tmp_path, [])["totals"]
    assert counts["source"] == counts["inventory"] == 1 and "projected" not in counts
    with pytest.raises(ValueError, match="unknown project"):
        audit.run(tmp_path, ["missing"])
    for args in (["lower"], ["audit", "--project", "app"]):
        monkeypatch.setattr(sys, "argv", ["lab", "--work", str(tmp_path), *args])
        main()
    report = experiment.read(tmp_path, "audit")
    (uid,) = report["loops"]
    assert uid.startswith(programs[1].key + ":")
    assert report["loops"][uid]["rejected"]
    assert report["summary"]["totals"]["projected"] == 0
    assert "below minimum trip count" in (tmp_path / "audit.md").read_text()
    experiment.save(tmp_path, "holdout", {"cases": {}, "rejected": []})
    with pytest.raises(ValueError, match="projection inventory"):
        audit.run(tmp_path, [])


def test_call_sites_counted_once_across_nesting():
    source = """
def f(xs):
    for x in xs:
        for y in x:
            z = int(y) + len([])
"""
    rows = _rows(source)
    loops = {f"key:{k}": dict(v, project="demo") for k, v in rows.items()}
    summary = audit.summarize(loops)
    assert summary["totals"]["library targets"] == 2
    assert summary["totals"]["unresolved"] == 2
    assert summary["decisions"]["Library effects by call site"] == {
        "read": 1,
        "unknown": 1,
    }
    assert summary["decisions"]["Unresolved library protocols by call site"] == {
        "protocol.int": 1
    }
