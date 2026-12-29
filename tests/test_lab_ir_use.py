"""MLIR pass measurements separate loop structure from Python call sites."""

import os

import pytest

from tools.lab.ir_use import _changes, _profile, evaluate

_LOOP = """
module {
  func.func private @py_load_21() -> i64
  func.func private @py_store_22(i64)
  func.func @probe() {
    %0 = scf.while : () -> i64 {
      %1 = func.call @py_load_21() : () -> i64
      %flag = arith.constant false
      scf.condition(%flag) %1 : i64
    } do {
    ^bb0(%arg0: i64):
      func.call @py_store_22(%arg0) : (i64) -> ()
      scf.yield
    }
    return
  }
}
"""


def test_ssa_renaming_and_while_regions():
    sites, operations = _profile(_LOOP)
    assert sites == {"py_load_21": 1, "py_store_22": 1}
    renamed = _LOOP.replace("%1", "%x").replace("func.call", "call")
    baseline = {"probe": (sites, operations)}
    assert not _changes(baseline, {"probe": renamed})
    flipped = renamed.replace("constant false", "constant true")
    assert _changes(baseline, {"probe": flipped}) == {
        "probe": {"removed": [], "hoisted": [], "plumbing": True}
    }


def test_unexpected_source_operations():
    with pytest.raises(ValueError, match="duplicated"):
        _profile(_LOOP.replace("py_store_22", "py_load_21"))
    with pytest.raises(ValueError, match="unexpected"):
        _profile(_LOOP.replace("py_load_21", "arbitrary"))
    with pytest.raises(ValueError, match="introduced"):
        _changes({"probe": _profile(_LOOP)}, {"probe": _LOOP.replace("_22", "_23")})


@pytest.mark.skipif(not os.getenv("LAB_OPT"), reason="MLIR lab integration")
def test_loop_trip_counts():
    source = """
func.func private @py_invoke_32() -> ()
func.func @probe(%n: index) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  scf.for %i = %zero to %n step %one {
    func.call @py_invoke_32() : () -> ()
  }
  func.return
}
"""
    inputs = {
        "probe": source,
        "empty": source.replace("@probe", "@empty").replace("to %n", "to %zero"),
        "once": source.replace("@probe", "@once").replace("to %n", "to %one"),
    }
    arms = evaluate(inputs, os.environ["LAB_OPT"])
    assert not arms["cse"] and not arms["loop-invariant-code-motion"]
    for key in ("canonicalize", "combined"):
        assert set(arms[key]) == {"empty", "once"}
        assert arms[key]["empty"]["removed"] == ["py_invoke_32"]
        assert arms[key]["once"]["hoisted"] == ["py_invoke_32"]
