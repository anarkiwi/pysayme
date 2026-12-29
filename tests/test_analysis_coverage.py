"""Snapshot reporting, denominators and oracle protocol validation."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

# pylint: disable=wrong-import-position,wrong-import-order,import-error
import affine_check
import analysis_coverage as audit

SAMPLE = """
def update(a, size: int):
    seen = []
    for i in range(1, 8):
        a[i] = a[i - 1]
    for x in a:
        seen.append(x)
    while size:
        callback(size)
        break

def deferred(a):
    for x in a:
        yield x
"""


def test_report(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(audit, "resolve", lambda *_: "commit")
    monkeypatch.setattr(audit, "sources", lambda *_: [("p.py", SAMPLE)])
    summary = tmp_path / "coverage.md"
    ir = tmp_path / "cases.mlir"
    baseline = tmp_path / "control.json"
    args = ["audit", ".", "pkg", "--markdown", str(summary), "--emit", str(ir)]
    monkeypatch.setattr(sys, "argv", args)
    audit.main()
    first = json.loads(capsys.readouterr().out)
    assert first["metrics"]["reachable CFG"] == [3, 4]
    assert first["metrics"]["affine models"] == [1, 4]
    assert first["metrics"]["resolved calls"] == [1, 2]
    assert "agreement" not in first["metrics"]
    assert first["cases"]["loop0"]["native"] == "dependent"
    assert "affine.store" in ir.read_text()
    assert "graph / Yield" in summary.read_text()
    first["metrics"]["reachable CFG"] = [2, 4]
    baseline.write_text(json.dumps(first))
    args.extend(["--baseline", str(baseline), "--oracle", "docker"])
    monkeypatch.setattr(audit, "check", lambda *_: {"loop0": "independent"})
    audit.main()
    second = json.loads(capsys.readouterr().out)
    assert second["change_pp"]["reachable CFG"] == 25
    assert second["metrics"]["agreement"] == [0, 1]
    assert "Python dependent, MLIR independent" in summary.read_text()
    first["commit"] = "different"
    with pytest.raises(ValueError, match="same package"):
        audit.compare(second, first)


def test_empty_or_unknown(monkeypatch):
    monkeypatch.setattr(audit, "resolve", lambda *_: "commit")
    monkeypatch.setattr(audit, "sources", lambda *_: [])
    with pytest.raises(ValueError, match="no Python files"):
        audit.measure(".", "pkg", "HEAD")
    monkeypatch.setattr(audit, "sources", lambda *_: [("p.py", SAMPLE)])
    monkeypatch.setattr(audit, "check", lambda *_: {"loop0": "unknown"})
    report = audit.measure(".", "pkg", "HEAD", "docker")
    assert report["metrics"]["comparable"] == [0, 1]
    assert report["metrics"]["agreement"] == [0, 0]
    assert "| agreement | 0/0 | —" in "\n".join(audit.markdown(report))


@pytest.mark.parametrize("answer", ['{"x":"ok"}', '{"x":1,"x":2}', "[]", "{"])
def test_invalid_protocol(monkeypatch, answer):
    def run(command, **kwargs):
        assert command[0] == "docker"
        assert kwargs["check"]
        return subprocess.CompletedProcess(command, 0, stdout=answer)

    monkeypatch.setattr(affine_check.subprocess, "run", run)
    with pytest.raises(ValueError):
        affine_check.check({}, "docker")


def test_index_coverage_and_rejected_loop(monkeypatch):
    source = """
def f(a):
    for i in range(8):
        for j in range(8):
            a[i] = a[i*j]
def g():
    pass
"""
    monkeypatch.setattr(audit, "resolve", lambda *_: "commit")
    monkeypatch.setattr(audit, "sources", lambda *_: [("p.py", source)])
    report = audit.measure(".", "pkg", "HEAD")
    assert report["metrics"]["affine subscripts"] == [1, 4]
    assert report["metrics"]["affine models"] == [0, 2]
    assert "No eligible loops." in list(audit.markdown(report))
