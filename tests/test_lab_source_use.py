"""Loop review sites and negative evidence from binding lifetimes."""

from textwrap import indent

import pytest

from pysayme import Config, vectorize
from tools.lab import facts, source_use


def _scope(body):
    source = "def f(xs, *args, **kwargs):\n" + indent(body, "    ")
    tree = facts.replay(
        row for table, row in facts.rows("key", source) if table == "operations"
    )
    module, function, *_ = list(vectorize.scopes(tree, Config()))
    assert not source_use.local_names(module[-1])
    return function[-1]


def _findings(body):
    scope = _scope(body)
    return source_use.analyze(scope, next(iter(scope.iterations())))


def test_local_names():
    source = """
global output
def inner():
    return caught
caught = 1
helper = lambda: late
late = 2
values = [shared for shared in external]
output = result
"""
    names = source_use.local_names(_scope(source))
    assert {"xs", "args", "kwargs", "helper", "values"} <= names
    assert not names.intersection({"shared", "caught", "late", "output", "result"})


def test_dead_binding():
    source = """
for x in xs:
    _ = side_effect(x)
    alias = x
    const = 0
    if False:
        never = f(x)
    if test(x):
        dropped = side_effect(x)
    seen = h(x)
    use(seen)
"""
    scope = _scope(source)
    loop = scope.body[0]
    stmt = loop.body[4].body[0]
    assert source_use.analyze(scope, loop) == [
        {
            "kind": "unused binding",
            "op": stmt.op_id,
            "line": 10,
            "target": stmt.targets[0].op_id,
            "value": stmt.value.op_id,
        }
    ]


def test_nested_ownership():
    source = """
for row in xs:
    for x in row:
        unused = work(x)
"""
    scope = _scope(source)
    outer, inner = scope.iterations()
    assert not source_use.analyze(scope, outer)
    assert source_use.analyze(scope, inner)[0]["op"] == inner.body[0].op_id


@pytest.mark.parametrize(
    "body",
    [
        "return\nfor x in xs: a = work(x)",
        "global a\nfor x in xs: a = work(x)",
        "for x in xs: a = work(x)\nreturn a",
        "for x in xs: a = work(a, x)",
        "for x in xs: a = work(x)\nreturn lambda: a",
        "for x in xs: a = work(x)\nreturn locals()",
        "for x in xs: a = work(x)\nreturn [a for x in xs]",
    ],
)
def test_binding_exclusions(body):
    assert not _findings(body)


@pytest.mark.parametrize("statement", ["out.append(x)", "if x: out.append(f(x))"])
def test_collection(statement):
    source = f"out = []\nfor x in xs:\n    {statement}\nreturn out"
    (finding,) = _findings(source)
    assert finding["kind"] == "list construction"
    assert finding["origin"] < finding["op"] < finding["append"]


@pytest.mark.parametrize(
    "body",
    [
        "out = []\nfor x in xs: out.append(x)\nreturn out, x",
        "out = []\nfor x in xs: out.append(x)\nelse: use(x)\nreturn out",
        "out = []\nfor x in xs: out.append(x)",
        "out = []\nfor x in xs: out.append(len(out))\nreturn out",
        "out = []\nfor x in iter(out): out.append(x)\nreturn out",
        "out = []\nfor x in xs: out.extend(x)\nreturn out",
        "out = []\nfor x in xs: pass\nreturn out",
        "out = []\nfor x in xs: out.append(x)\nreturn lambda: out",
        "out = []\nuse(out)\nfor x in xs: out.append(x)\nreturn out",
        "other = []\nout = []\nfor x in xs: other.append(x)\nreturn out",
    ],
)
def test_collection_exclusions(body):
    assert not _findings(body)
