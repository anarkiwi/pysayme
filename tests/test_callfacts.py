"""Library effects, aliases, and dynamic dispatch on production scopes."""

import ast

import pytest

from pysayme import Config, vectorize


def _loop(source):
    scope = list(vectorize.scopes(ast.parse(source), Config()))[-1][-1]
    return scope, scope.effects(next(iter(scope.iterations())))


def test_local_calls_preserve_argument_effects():
    source = """
import math as m
from builtins import len as size
def f(items):
    for item in items:
        x = m.sqrt(4)
        y = size([process(item)])
        z = int(item)
"""
    scope, effects = _loop(source)
    calls = scope.call_effects()
    assert {calls[c].effect for c in effects.containers.library} == {"pure", "read"}
    assert {ast.unparse(c) for c in effects.containers.unresolved} == {
        "process(item)",
        "int(item)",
    }
    assert effects.mutations == {"item"}
    assert effects.dependency == "unknown"


@pytest.mark.parametrize(
    "prefix",
    [
        "len = custom\ndef f(xs):",
        "from foo import *\ndef f(xs):",
        "def f(xs, len):",
        "def f(xs, *len):",
        "def f(xs):\n    from foo import len",
        "def f(xs):\n    global len",
        "def f(xs):\n    len = custom",
        "def outer(len):\n  def f(xs):",
        "from builtins import len\nfrom foo import len\ndef f(xs):",
    ],
)
def test_shadowed(prefix):
    _, effects = _loop(prefix + "\n    for x in xs: result = len([])")
    assert effects.containers.unresolved and not effects.containers.library


def test_copied_constructor():
    source = """
import builtins as b
class C:
    def f(self, xs):
        out = b.list()
        alias = out
        for x in xs:
            local = dict()
            local[x] = len(alias)
            alias.append(local)
"""
    scope, effects = _loop(source)
    sites = effects.containers
    assert not sites.unresolved
    assert sites.shared_writes == sites.reused_outputs == {scope.body[0].value}
    assert len(sites.library) == 2
    assert effects.dependency == "shared-write"


def test_dynamic_input_and_fresh_return():
    source = """
def f(xs):
    for x in xs:
        a = sorted(x)
        a.append(1)
        n = len(a)
"""
    _, effects = _loop(source)
    sites = effects.containers
    assert {ast.unparse(c) for c in sites.unresolved} == {"sorted(x)"}
    assert len(sites.appends) == len(sites.library) == 1
    assert not sites.shared_writes
    assert effects.mutations == {"a", "x"}


def test_join_does_not_prove_identity():
    source = """
def f(xs, flag):
    out = list() if flag else []
    for x in xs:
        out.append(x)
        size = len(out)
"""
    _, effects = _loop(source)
    assert len(effects.containers.unresolved) == 2


def test_numeric_origins_through_copies_and_range():
    source = """
import math
def f(xs):
    n = len(xs)
    alias = n
    for i in range(n):
        a = math.sqrt(i + alias)
        b = max(i, -n)
        c = range(0, int(i))
        d = round(n / 2)
"""
    scope, effects = _loop(source)
    assert not effects.containers.unresolved
    assert len(effects.containers.library) == 5
    assert effects.dependency == "independent"
    assert scope.call_effects()[scope.body[0].value].effect == "unknown"


def test_unknown_numeric_dispatch():
    source = """
def f(xs, n: int):
    for x in xs:
        a = int(float(x))
        b = int(n)
        c = max(x)
        d = int(*x)
        e = abs(x + 1)
"""
    _, effects = _loop(source)
    assert {ast.unparse(c) for c in effects.containers.library} == {"int(float(x))"}
    assert len(effects.containers.unresolved) == 5
    assert effects.dependency == "unknown"


def test_redefined_range_target():
    source = """
def f(xs):
    for i in range(len(xs)):
        if xs:
            i = xs[0]
        x = int(i)
"""
    _, effects = _loop(source)
    assert not effects.containers.library


def test_comprehension_allocations():
    source = """
def f(xs):
    out = [x for x in xs]
    for x in xs:
        local = {y: y for y in x}
        local[x] = len(out)
        out.append(x)
"""
    scope, effects = _loop(source)
    assert effects.containers.shared_writes == {scope.body[0].value}
    assert not effects.containers.unresolved
