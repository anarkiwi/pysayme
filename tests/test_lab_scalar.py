"""Scalar range probes and arithmetic measurement."""

import ast

import pytest

from pysayme import Config, vectorize
from tools.lab import scalar


def _project(source):
    scope = list(vectorize.scopes(ast.parse(source), Config()))[-1][2]
    return scalar.lower(scope, next(iter(scope.iterations())), "sample")


def test_integer_inputs_and_sinks():
    source = """
def f(out, a: int, b: int, n):
    stride = 4
    for i in range(n):
        tmp = a * b
        out[i] = tmp + i - stride
"""
    function, reason = _project(source)
    assert not reason
    assert "func.func @sample(%upper: index," in function
    assert "arith.constant 4 : index" in function
    assert "arith.muli %arg0, %arg1 : index" in function
    assert "arith.addi %v0, %i : index" in function
    assert "memref.store %v0, %out0[%i]" in function
    assert "memref.store %v3, %out1[%i]" in function
    assert scalar.observe(function) == {"inside": 3, "total": 3}


def test_shared_inputs():
    source = """
def f(n: int):
    step = 2
    for i in range(n):
        result = n * step + i * step
"""
    function, reason = _project(source)
    assert not reason
    assert "arith.muli %upper" in function
    assert function.count("arith.constant 2 : index") == 1


def test_constant_domain():
    function, reason = _project("for i in range(2, 9, 3): y = i + 2")
    assert not reason
    assert "%upper" not in function
    assert "scf.for %i = %c0 to %c2 step %c1" in function
    assert function.count("arith.constant 2 : index") == 1
    assert "arith.addi %i, %c0" in function


def test_hoisted_operation():
    text = """
func.func @sample(%a: index, %b: index, %out: memref<?xindex>) {
  %0 = arith.muli %a, %b : index
  scf.for %i = %a to %b step %a {
    %1 = arith.addi %0, %i : index
    memref.store %1, %out[%i] : memref<?xindex>
  }
  return
}
"""
    assert scalar.observe(text) == {"inside": 1, "total": 2}


@pytest.mark.parametrize(
    "source,reason",
    [
        ("while running: pass", "not scalar range"),
        ("for i in range(1): x = i", "short range"),
        ("for i in range(n): i = 2", "rebound induction"),
        ("for i in range(n): x = x + 1", "carried scalar"),
        ("for i in range(n): x = p + i", "unknown scalar"),
        ("for i in range(n): x = True", "non-index literal"),
        ("for i in range(n): x = f(i)", "unsupported scalar expression"),
        ("for i in range(n): x += i", "unsupported scalar statement"),
        ("for i in range(n): x[0] = i", "unsupported scalar target"),
    ],
)
def test_exclusions(source, reason):
    assert _project(source) == (None, reason)
