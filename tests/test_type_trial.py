"""Source positions, backend controls and separation of type facts from advice."""

import ast
from importlib import import_module
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

import pytest

from conftest import write_tree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

# pylint: disable=wrong-import-position,wrong-import-order,import-error
import type_trial

CONTROL = """
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from .sizes import width


def f(n: int, uncertain: int | float, opaque: Any, typed: NDArray[np.complex64],
      raw: np.ndarray, flag: bool, lit: Literal[3]):
    step = width()
    gain = 3.0
    text = "μ"
    data = np.zeros(8, dtype=np.float32)
    return "😀", n, step, gain, text, flag, lit, uncertain, opaque, typed, raw, data
"""
EXPECTED = {
    "n": "int",
    "step": "int",
    "gain": "float",
    "text": "other",
    "flag": "bool",
    "lit": "int",
    "uncertain": "ambiguous",
    "opaque": "unknown",
    "typed": "array:complex64",
    "raw": "array",
    "data": "array:float32",
}


@pytest.mark.parametrize("backend", ["annotations", "astroid", "mypy", "pyright"])
def test_backend(tmp_path, backend):
    if backend == "pyright":
        pytest.importorskip("pylsp_jsonrpc")
        if not shutil.which("pyright-typeserver"):
            pytest.skip("Pyright type server is optional")
    if backend == "mypy":
        pytest.importorskip("mypy")
    path = "sample/main.py"
    files = {
        "sample/__init__.py": "",
        "sample/sizes.py": "def width() -> int:\n    return 4\n",
        path: CONTROL,
    }
    root = write_tree(tmp_path / "snapshot", files)
    names = {
        (node.lineno, node.col_offset): node.id
        for node in ast.parse((root / path).read_bytes()).body[-1].body[-1].value.elts
        if isinstance(node, ast.Name)
    }
    queries = {name: set() for name in files}
    queries[path] = set(names)
    adapter = import_module("infer_" + backend)
    facts = adapter.infer(root, queries)
    result = {name: facts[path, *pos] for pos, name in names.items()}
    if backend == "annotations":
        assert result["n"] == "int" and result["flag"] == "bool"
        assert result["step"] == "unknown"
    elif backend == "astroid":
        assert result["data"] == "array"
        assert result["step"] == "int" and result["gain"] == "float"
        assert result["typed"] == "unknown"
    else:
        assert result == EXPECTED
    if backend != "annotations":
        _check_edit(backend, adapter, root, queries, names)


def _check_edit(backend, adapter, root, queries, names):
    helper = "sample/sizes.py"
    revised = "def width() -> float:\n    return 4.5\n"
    step = next(key for key, name in names.items() if name == "step")
    key = ("sample/main.py", *step)
    if backend == "pyright":
        with adapter.server(root) as rpc:
            adapter.open_documents(rpc, root, queries)
            assert adapter.query(rpc, root, queries)[key] == "int"
            start = perf_counter()
            rpc.notify(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": (root / helper).as_uri(), "version": 2},
                    "contentChanges": [{"text": revised}],
                },
            )
            changed = adapter.query(rpc, root, queries)
            elapsed = perf_counter() - start
    else:
        (root / helper).write_text(revised, encoding="utf8")
        start = perf_counter()
        changed = adapter.infer(root, queries)
        elapsed = perf_counter() - start
    assert changed[key] == "float"
    print(f"{backend} edit {elapsed:.4f}s")


def test_filtered_inputs(monkeypatch, capsys):
    source = """def scale(n: int, flag: bool, value: int | float):
    for i in range(4):
        a = n * 2 + i
        b = flag * 2
        c = value + 3
    for i in range(4):
        value += 3
    for i in range(4):
        d = 3 * n
"""
    monkeypatch.setattr(type_trial, "resolve", lambda *_: "snap")
    monkeypatch.setattr(type_trial, "sources", lambda *_: [("pkg/a.py", source)])
    monkeypatch.setattr(sys, "argv", ["trial", ".", "pkg", "--backend", "annotations"])
    type_trial.main()
    report = json.loads(capsys.readouterr().out)
    assert report["queries"] == 3
    assert report["baseline"] == 0
    assert report["eligible"] == 2
    assert [hit[-1] for hit in report["new_hits"]] == ["n * 2", "3 * n"]
