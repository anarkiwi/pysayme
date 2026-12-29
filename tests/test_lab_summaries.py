"""Interprocedural evidence for direct calls in replayed modules."""

import ast

import pytest

from tools.lab import evidence, facts


def _caller(source):
    tree = facts.replay(
        row for table, row in facts.rows("module", source) if table == "operations"
    )
    results = evidence.analyze(tree)
    caller = next(fn for fn in tree.body if getattr(fn, "name", None) == "caller")
    return {
        ast.unparse(node): results[node.op_id]
        for node in ast.walk(caller)
        if isinstance(node, ast.Call)
        or isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
    }


def test_callee_evidence():
    source = """
def caller():
    return constant(), identity(3), fresh(), logged()

def constant():
    return 42

def identity(value: int):
    return value

def fresh():
    return [1, 2]

def logged():
    external()
    return 3
"""
    results = _caller(source)
    assert results["constant()"] == ("int", "pure")
    assert results["identity(3)"] == ("int", "read")
    assert results["fresh()"] == ("sequence", "allocate")
    assert results["logged()"] == ("int", "unknown")


def test_transitive_result():
    source = """
def caller():
    result = forward()
    return result

def forward():
    return adapter()

def adapter():
    return source()

def source():
    return 9
"""
    results = _caller(source)
    assert results["forward()"][0] == "int"
    assert results["result"] == ("int", "read")


@pytest.mark.parametrize(
    "definitions,parameters",
    [
        ("def f(): return g()\ndef g(): return f()", ""),
        ("@decorate\ndef f(): return 1", ""),
        ("async def f(): return 1", ""),
        ("def f(): yield 1", ""),
        ("def f(): return 1", "f"),
        ("def f(): return 1\nf = other", ""),
    ],
)
def test_unresolved_callee(definitions, parameters):
    results = _caller(f"{definitions}\ndef caller({parameters}): return f()")
    assert results["f()"] == ("dynamic", "unknown")


@pytest.mark.parametrize(
    "definition,kind",
    [
        ("def f(x):\n    if x: return 1", "dynamic"),
        ("def f(x):\n    if x: return 1\n    return 2", "int"),
        ("def f(x):\n    if x: return 1\n    return 2.5", "dynamic"),
        ("def f(x) -> 'list[int]': return external(x)", "sequence"),
        ("def f(x) -> np.ndarray: return external(x)", "array"),
        ("def f(x) -> None: external(x)", "none"),
        ("def f(x) -> 'bad[': return external(x)", "dynamic"),
        ("def f(x) -> float: return external(x)", "float"),
        ("def f(x):\n    try: return 1\n    finally: cleanup()", "dynamic"),
    ],
)
def test_normal_exits(definition, kind):
    results = _caller(f"{definition}\ndef caller(): return f(1)")
    assert results["f(1)"] == (kind, "unknown")


def test_operand_dependencies():
    source = """
def seed(): return 1
def helper(): return seed()+1
def caller():
    return helper(), helper(**options), helper(*args)
"""
    results = _caller(source)
    assert results["helper()"] == ("int", "unknown")
    assert (
        results["helper(**options)"]
        == results["helper(*args)"]
        == ("dynamic", "unknown")
    )


def test_recursive_observations():
    source = """
def a(x):
    global saved
    saved = x.attr
    x[0] = 1
    b(x)

def b(x):
    a(x)
    raise Error()

def caller():
    return b(obj)
"""
    tree = facts.replay(
        row for table, row in facts.rows("module", source) if table == "operations"
    )
    links = {}
    results = evidence.analyze(tree, links)
    call = tree.body[-1].body[0].value
    assert links[call.op_id] == (
        tree.body[1].op_id,
        [
            "Attribute.read",
            "Subscript.write",
            "raise",
            "shared.write",
            "unresolved.call",
        ],
    )
    assert results[call.op_id][1] == "unknown"
