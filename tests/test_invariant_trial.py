"""Comparison of scalar dependencies and actual xDSL loop-invariant code motion."""

import ast
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

# pylint: disable=wrong-import-position,wrong-import-order,import-error
import invariant_trial as trial

CHAIN = """def work(data):
    size = len(data)
    varying = 3
    for i in range(8):
        stride = size * varying
        offset = stride - 2
        data[i] = (offset + 1) * i
"""


@pytest.mark.parametrize("backend", ["native", "xdsl"])
def test_locations_and_dependencies(backend, monkeypatch, capsys):
    if backend == "xdsl":
        pytest.importorskip("xdsl")
    monkeypatch.setattr(trial, "resolve", lambda *_: "snapshot")
    monkeypatch.setattr(trial, "sources", lambda *_: [("sample.py", CHAIN)])
    monkeypatch.setattr(sys, "argv", ["trial", ".", "pkg", "--backend", backend])
    trial.main()
    report = json.loads(capsys.readouterr().out)
    assert report["counts"]["operations"] == 4
    assert report["hits"] == [
        ["sample.py", 4, 5, 17, "size * varying"],
        ["sample.py", 4, 6, 17, "stride - 2"],
        ["sample.py", 4, 7, 19, "offset + 1"],
    ]


@pytest.mark.parametrize(
    "statement",
    [
        "x = data[0] * 2",
        "x = size // 0",
        "x = opaque * 2",
        "x = (2 + 3) * 4",
        "x = [size * 2 for size in data]",
        "x = (size := i) + 4",
        "size += 1; x = size * 2",
        "if i: x = size * 2",
    ],
)
def test_negative_controls(statement):
    source = f"""def f(data, opaque: int):
    size = len(data)
    for i in range(3):
        {statement}
"""
    assert next(trial.trials(ast.parse(source)))[1] == "no scalar slice"


def test_induction_dependency():
    tree = ast.parse(
        "def f():\n    for i in range(4):\n        x = i * 3\n        y = x - 1"
    )
    _, _, ops, _ = next(trial.trials(tree))
    assert len(ops) == 2
    assert not trial.native(ops)
    pytest.importorskip("xdsl")
    assert not pytest.importorskip("invariant_xdsl").detect(ops)


@pytest.mark.parametrize(
    "header,reason",
    [
        ("while True", "loop form"),
        ("for i in data", "iterator"),
        ("for i in range(0)", "short range"),
        ("for i in range(1)", "short range"),
        ("for i in range(0, 3, -1)", "short range"),
        ("for i in range(1, 3, 0)", "invalid step"),
        ("for i in range(len(data))", "eligible"),
    ],
)
def test_trip_domain(header, reason):
    source = f"def f(data):\n    size = 3\n    {header}:\n        x = size * 3"
    assert next(trial.trials(ast.parse(source)))[1] == reason


def test_shadowed_builtins():
    tree = ast.parse("from other import len\n" + CHAIN)
    assert next(trial.trials(tree))[1] == "no scalar slice"
