"""Cross-file linking without loading modules from the host."""

import ast

import pytest

from tools.lab import evidence, facts


def _file(key, path, source):
    return (
        key,
        path,
        facts.replay(
            row for table, row in facts.rows(key, source) if table == "operations"
        ),
    )


def test_cycle_and_relative_imports():
    left = _file(
        "a",
        "src/pkg/__init__.py",
        "from . import helper as h\ndef f(x) -> int: return h.g(x)",
    )
    right = _file(
        "b",
        "src/pkg/helper.py",
        "from . import f as back\ndef g(x):\n    x[0]=1\n    return back(x)",
    )
    for files in ([left, right], [right, left]):
        results = evidence.snapshot(files)
        for caller, callee in ((left, right), (right, left)):
            values, links = results[caller[0]]
            call = next(n for n in ast.walk(caller[2]) if isinstance(n, ast.Call))
            assert values[call.op_id] == ("int", "unknown")
            assert links[call.op_id] == (
                f"{callee[0]}:{callee[2].body[1].op_id}",
                ["Attribute.read", "Subscript.write"],
            )


@pytest.mark.parametrize(
    "imports,expr",
    [
        ("from pkg.core import n as size", "size()"),
        ("import pkg.core", "pkg.core.n()"),
        ("from .core import n", "n()"),
    ],
)
def test_absolute_and_relative(imports, expr):
    source = _file(
        "source", "pkg/core.py", "from math import sqrt\ndef n(): return sqrt(4)"
    )
    app = _file("app", "pkg/app.py", f"{imports}\ndef run(): return {expr}")
    result = evidence.snapshot([app, source])
    values, links = result["app"]
    (call,) = links
    assert values[call] == ("float", "read")
    assert links[call][0].startswith("source:")


@pytest.mark.parametrize(
    "imports,params",
    [
        ("from pkg.core import n", "n"),
        ("from pkg.core import n\nn=other", ""),
        ("from pkg.core import n\nfrom other import *", ""),
        ("from pkg.core import n\nfrom other import n", ""),
        ("from ..pkg.core import n", ""),
    ],
)
def test_ambiguous_bindings(imports, params):
    app = _file("app", "pkg/app.py", f"{imports}\ndef run({params}): return n()")
    source = _file("source", "pkg/core.py", "def n(): return 1")
    assert not evidence.snapshot([app, source])["app"][1]


def test_library_shadow_and_duplicate_paths():
    app = _file("app", "pkg/app.py", "import math\ndef f(): return math.sqrt(1)")
    local = _file("local", "math.py", "def sqrt(x): return 'local'")
    duplicate = _file("other", "src/math.py", "def sqrt(x): return 2")
    results, links = evidence.snapshot([app, local])["app"]
    (call,) = links
    assert results[call] == ("str", "pure")
    assert not evidence.snapshot([app, local, duplicate])["app"][1]


def test_unpacking():
    app = _file(
        "app",
        "app.py",
        "import numpy as np\ndef f(args): return complex(*args), np.linspace(*args)",
    )
    results, links = evidence.snapshot([app])["app"]
    assert {target: results[op] for op, (target, _) in links.items()} == {
        "builtins.complex": ("complex", "unknown"),
        "numpy.linspace": ("dynamic", "unknown"),
    }
