"""Trip normalization, memory projection and dependence boundaries."""

import ast
from pathlib import Path
import sys

import pytest

from pysayme import Config, vectorize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

# pylint: disable=wrong-import-position,wrong-import-order,import-error
from affine_model import Access, Model, extract


def _project(source):
    tree = ast.parse(source)
    scope = list(vectorize.scopes(tree, Config()))[-1][2]
    return extract(scope, next(iter(scope.iterations())))


def test_projection():
    source = """
def f(x):
    for i in range(1, 14, 3):
        a = -x[i-1] + x[0]
        x[2*i] += a
"""
    model, reason = _project(source)
    assert not reason
    assert model.trips == 5
    assert model.accesses == (
        Access(False, 3, 0),
        Access(False, 0, 0),
        Access(False, 6, 2),
        Access(True, 6, 2),
    )
    code = model.mlir("stride")
    assert "affine.for %i = 0 to 5" in code
    assert "affine.load %buf[0]" in code
    assert "affine.store %v, %buf[%i * 6 + 2]" in code


@pytest.mark.parametrize(
    "source,expected",
    [
        ("for i in range(n): x[i] = x[i] * 2", "independent"),
        ("for i in range(1, len(x)): x[i] = x[i-1]", "dependent"),
        ("for i in range(x.size): x[i*2] = x[i*2+1]", "independent"),
        ("for i in range(5): t = x[0] + x[i]", "independent"),
        ("for i in range(0): x[0] = i", "independent"),
        ("for i in range(1): x[0] = i", "independent"),
        ("for i in range(2): x[0] = i", "dependent"),
        ("for i in range(n): x[i] = x[7]", "dependent"),
        ("for i in range(7): x[i] = x[7]", "independent"),
        ("for i in range(7): x[7] = x[i]", "dependent"),
        ("for i in range(4): x[3*i] = x[4*i]", "independent"),
        ("for i in range(5): x[3*i] = x[4*i]", "dependent"),
        ("for i in range(3): x[3*i] = x[4*i+2]", "dependent"),
        ("for i in range(3): x[4*i+2] = x[3*i]", "dependent"),
    ],
)
def test_conflicts(source, expected):
    model, reason = _project(source)
    assert not reason
    assert model.native() == expected


def test_symbolic_domain():
    model, _ = _project("for i in range(2, n): x[i] = x[i-2]")
    assert model == Model(None, (Access(False, 1, 0), Access(True, 1, 2)))
    assert "affine.for %i = 0 to %n" in model.mlir("symbolic")


@pytest.mark.parametrize(
    "source,reason",
    [
        ("while n: n -= 1", "not scalar range"),
        ("range = fake\ndef f():\n    for i in range(n): x[i] = i", "shadowed range"),
        ("len = fake\ndef f():\n    for i in range(len(x)): x[i] = i", "shadowed len"),
        ("for i in range(0,n,0): x[i] = i", "zero step"),
        ("for i in range(1<<65): x[i] = i", "nonconstant or invalid bound"),
        (
            "for i in range(9223372036854775808): x[i] = i",
            "nonconstant or invalid bound",
        ),
        ("for i in range(n): x[i-1] = i", "negative or oversized index"),
        ("for i in range(n): x[i*i] = i", "non-affine index"),
        ("for i in range(n): x[i:] = i", "non-affine index"),
        ("for i in range(n): x[i] = opaque(i)", "unsupported expression"),
        ("for i in range(n): a.t = x[i]", "unsupported target"),
        ("for i in range(n): pass", "unsupported statement"),
        ("for i in range(n): obj.x[i] = i", "indirect base"),
        ("for i in range(n): x[i] = y[i]", "unresolved alias"),
        ("for i in range(n): t = i", "no memory access"),
        ("for i in range(n): i = x[i]", "rebound base or index"),
        ("for i in range(n): x = x[i]", "rebound base or index"),
        ("for i in range(n): i[0] = 1", "rebound base or index"),
    ],
)
def test_rejections(source, reason):
    assert _project(source) == (None, reason)
