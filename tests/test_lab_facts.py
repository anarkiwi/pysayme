"""Relational syntax fidelity, name flow and iteration identity."""

import ast
from collections import defaultdict
import json

import pytest


from tools.lab import facts


def _relations(source):
    result = defaultdict(list)
    for table, row in facts.rows("example", source):
        result[table].append(row)
    return result


def test_replay_without_source(monkeypatch):
    source = r"""
def apply(x, *, limit, y=None):
    global a, b
    a = b = {**x, "tag": [..., 1e400, 3j, 0x123456789ABCDEF01234, b"\xFF", "\ud800"]}
    return (x + y) + limit if y else [x for x in a if x]
"""
    expected = ast.parse(source)
    operations = _relations(source)["operations"]
    monkeypatch.setattr(ast, "parse", None)
    result = facts.replay(reversed(operations))
    assert ast.dump(result, include_attributes=True) == ast.dump(
        expected, include_attributes=True
    )
    assert {node.op_id for node in ast.walk(result)} == set(range(len(operations)))
    adds = [op for op in ast.walk(result) if isinstance(op, ast.Add)]
    assert len(adds) == 2 and adds[0].op_id != adds[1].op_id


def test_bindings_and_loop_links():
    source = """
def f(data: list, n: int) -> int:
    i: int = 0
    while i < n:
        for k in range(1, n, 2):
            data[k] += obj.scale(data[i])
        i += 1
    return i
"""
    tables = _relations(source)
    assert tables == _relations(source)
    assert tables.keys() == facts.SCHEMA.keys()
    fn = facts.replay(tables["operations"]).body[0]
    outer = fn.body[1]
    inner = outer.body[0]
    start, stop, step = inner.iter.args
    call = inner.body[0].value
    target = inner.body[0].target
    _, scope, name, params, unsupported, entry, _ = tables["functions"][1]
    assert scope == fn.op_id and name == "f"
    assert json.loads(params) == ["data", "n"] and not json.loads(unsupported)
    assert {r[-1] for r in tables["annotations"]} == {
        "assignment",
        "parameter",
        "return",
    }
    assert ("example", scope, entry, "n", "write") in tables["bindings"]
    assert (
        "example",
        call.op_id,
        call.func.op_id,
        call.func.value.op_id,
        "obj.scale",
    ) in tables["calls"]
    assert (
        "example",
        target.op_id,
        target.value.op_id,
        target.slice.op_id,
        "update",
    ) in tables["accesses"]
    header = next(
        r[2] for r in tables["control_blocks"] if r[3:] == (inner.op_id, "header")
    )
    assert (
        "example",
        scope,
        inner.op_id,
        "range",
        outer.op_id,
        header,
        start.op_id,
        stop.op_id,
        step.op_id,
    ) in tables["loops"]
    edges = [r for r in tables["control_edges"] if r[1:3] == (scope, header)]
    assert [r[3] for r in edges] == [0, 1]
    assert any(r[1] == scope and r[-1] == header for r in tables["control_edges"])


def test_opaque_nodes_preserve_structure():
    source = """
def suspended(xs):
    with manager():
        for value in xs:
            yield dispatch[value](value)
"""
    tables = _relations(source)
    assert json.loads(tables["functions"][1][4]) == ["With"]
    assert tables["loops"][0][5] is None
    assert tables["calls"][-1][-1] is None
    assert ast.dump(facts.replay(tables["operations"])) == ast.dump(ast.parse(source))


def test_reject_mixed_or_invalid_operations():
    root, child = _relations("pass")["operations"]
    with pytest.raises(ValueError, match="no operations"):
        facts.replay([])
    with pytest.raises(ValueError, match="program"):
        facts.replay([root, ("other", *child[1:])])
    with pytest.raises(ValueError, match="field"):
        facts.replay([root, (*child[:3], "__dict__", *child[4:])])
    with pytest.raises(ValueError, match="schema"):
        facts.replay([(*root[:-1], "{}")])
