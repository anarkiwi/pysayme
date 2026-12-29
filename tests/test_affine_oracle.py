"""Cross-check actual MLIR with two-access examples and concrete execution."""

import ast
from itertools import product
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

# pylint: disable=wrong-import-position,wrong-import-order,import-error
from affine_check import check
from affine_model import extract
from pysayme import Config, vectorize

ORACLE = os.environ.get("PYSAYME_MLIR_ORACLE")
pytestmark = pytest.mark.skipif(not ORACLE, reason="optional upstream MLIR oracle")


def _model(statement, bound):
    source = f"def kernel(a, n):\n    for i in range({bound}):\n        {statement}"
    scope = list(vectorize.scopes(ast.parse(source), Config()))[-1][-1]
    model, reason = extract(scope, next(iter(scope.iterations())))
    assert model, (source, reason)
    return model


def test_dependence():
    cases = {
        "forward": ("a[i + 1] = a[i]", "dependent"),
        "anti": ("a[i] = a[i + 1]", "dependent"),
        "output": ("a[0] = i", "dependent"),
        "same": ("a[i] = a[i] + 1", "independent"),
        "parity": ("a[2*i] = a[2*i + 1]", "independent"),
    }
    models = {name: _model(stmt, "n") for name, (stmt, _) in cases.items()}
    expected = {name: result for name, (_, result) in cases.items()}
    assert check(models, ORACLE) == expected
    assert {key: m.native() for key, m in models.items()} == expected


def _concrete(trips, write, read):
    writes, reads = set(), set()
    for i in range(trips):
        w = write[0] * i + write[1]
        r = read[0] * i + read[1]
        if w in writes or w in reads or r in writes:
            return "dependent"
        writes.add(w)
        reads.add(r)
    return "independent"


def test_generated_access_pairs():
    terms = list(product(range(3), repeat=2))
    models, expected = {}, {}
    for n, w, r in product((1, 2, 5), terms, terms):
        name = f"n{n}_w{w[0]}_{w[1]}_r{r[0]}_{r[1]}"
        stmt = f"a[{w[0]}*i + {w[1]}] = a[{r[0]}*i + {r[1]}]"
        models[name] = _model(stmt, n)
        expected[name] = _concrete(n, w, r)
    results = check(models, ORACLE)
    for name, model in models.items():
        assert results[name] == expected[name] == model.native(), model.mlir(name)


def test_unsupported_ir():
    empty = SimpleNamespace(mlir=lambda name: f"func.func @{name}() {{ func.return }}")
    assert check({"empty": empty}, ORACLE) == {"empty": "unknown"}
