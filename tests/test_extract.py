"""AST normalization, definitions, constants and module records."""

import ast
from textwrap import dedent

import numpy as np
import pytest

from pysayme import extract

BASE = """
def f(a, b):
    '''Doc.'''
    out = []
    for x in a:
        if x.size > b:
            out.append(x.size * 2)
    return out, "tag"
"""


def sh(src):
    return extract.shingles(ast.parse(dedent(src)).body[0])


def lit(src):
    return extract.literal(ast.parse(src, mode="eval").body)


def test_shingle_hashes_deterministic_sorted_unique():
    toks = ["a", "b", "c", "d", "a", "b", "c", "d", "e"]
    h = extract.shingle_hashes(toks)
    assert h.dtype == np.uint64 and len(h) == 5
    assert np.all(np.diff(h.astype(np.float64)) > 0)
    np.testing.assert_array_equal(h, extract.shingle_hashes(list(toks)))
    assert len(extract.shingle_hashes(toks[:3])) == 0


@pytest.mark.parametrize(
    "src, same",
    [
        (
            BASE.replace("out", "acc")
            .replace("x", "item")
            .replace("(a, b)", "(p, q)")
            .replace("in a", "in p")
            .replace("> b", "> q"),
            True,
        ),
        (BASE.replace("'''Doc.'''", "'''Something else entirely.'''"), True),
        (BASE.replace("    '''Doc.'''\n", ""), True),
        (BASE.replace(".size", ".length"), False),
        (BASE.replace("* 2", "* 3"), False),
        (BASE.replace('"tag"', '"other"'), False),
        (BASE.replace("[]", "list()"), False),
    ],
)
def test_shingles_rename_invariant(src, same):
    assert np.array_equal(sh(src), sh(BASE)) is same


def test_long_strings_collapse():
    a = BASE.replace('"tag"', '"' + "x" * 30 + '"')
    b = BASE.replace('"tag"', '"' + "y" * 30 + '"')
    np.testing.assert_array_equal(sh(a), sh(b))


def test_walk_defs_public_flags():
    tree = ast.parse(dedent("""
            def pub():
                def inner(): pass
            def _priv():
                pass
            class C:
                def m(self): pass
                def _h(self): pass
                class D:
                    def deep(self): pass
            class _K:
                def m(self): pass
            async def co(): pass
            """))
    got = {q: p for q, _, p in extract.walk_defs(tree)}
    assert got == {
        "pub": True,
        "pub.inner": False,
        "_priv": False,
        "C": True,
        "C.m": True,
        "C._h": False,
        "C.D": True,
        "C.D.deep": True,
        "_K": False,
        "_K.m": False,
        "co": True,
    }


def test_functions_min_shingles_and_module():
    tree = ast.parse(dedent(BASE) + "\ndef tiny():\n    return 1\n")
    fs = extract.functions(tree, "p.py", "pkg.mod")
    assert [(f.qualname, f.where()) for f in fs] == [("pkg.mod:f", "p.py:2")]
    assert [f.qualname for f in extract.functions(tree, "p.py", min_shingles=0)] == [
        "f",
        "tiny",
    ]


def test_parse_failure(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("def (:\n")
    assert extract.parse(bad) is None
    assert extract.parse(tmp_path / "missing.py") is None


def test_constants():
    tree = ast.parse(dedent("""
            A, B = "alpha", ("x", "y")
            C: int = 4096
            D = frozenset(["q", "p", "r"])
            E = {"b": 2, "a": 1}
            F = [3, 1, 2]
            G = {"z", "y"}
            T = True
            N = None
            ONE = 1
            S = "ab"
            EMPTY = ()
            __version__ = "1.2.3"
            X = some_call()
            Y = 2 ** 10
            Z: int
            a.b = 5
            P, Q = R = 7, 8
            HALF = 0.5
            QUARTER: float = 0.25
            TEN = 10
            TOL = 1e-9
            BIG = 1000000
            ODD = 0.3
            REGISTRY: dict[str, Feature] = {}
            NOTHING = []
            UNKNOWN = "unknown"
            RESOLVED = "resolved"
            NOT_FOUND = "not-found"
            LABEL = "unknown"
            """))
    got = {c.qualname: c.value for c in extract.constants(tree, "m.py", "m")}
    assert got == {
        "m:A": "alpha",
        "m:B": ("x", "y"),
        "m:C": 4096,
        "m:D": ("p", "q", "r"),
        "m:E": {"b": 2, "a": 1},
        "m:F": (1, 2, 3),
        "m:G": ("y", "z"),
        "m:R": (7, 8),
        "m:ODD": 0.3,
        "m:LABEL": "unknown",
    }


def test_literal_errors():
    with pytest.raises(ValueError):
        lit("f(x)")
    assert lit("tuple([2, 1])") == (1, 2)


@pytest.mark.parametrize(
    "src, module, package, want",
    [
        (
            "from ._core import a, b as c\nfrom .sub.x import d\n",
            "pkg",
            True,
            [("pkg._core", "a", "a"), ("pkg._core", "b", "c"), ("pkg.sub.x", "d", "d")],
        ),
        (
            "from ._core import a\nfrom .. import b\n",
            "pkg.sub.mod",
            False,
            [("pkg.sub._core", "a", "a"), ("pkg", "b", "b")],
        ),
        ("from os.path import join\n", "m", False, [("os.path", "join", "join")]),
        ("from ... import a\n", "pkg.mod", False, []),
        (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n    from ._t import T\n"
            "try:\n    from ._c import fast\nexcept ImportError:\n"
            "    from ._p import fast\n"
            "else:\n    from ._d import d\nfinally:\n    from ._e import e\n",
            "pkg",
            True,
            [
                ("typing", "TYPE_CHECKING", "TYPE_CHECKING"),
                ("pkg._t", "T", "T"),
                ("pkg._c", "fast", "fast"),
                ("pkg._p", "fast", "fast"),
                ("pkg._d", "d", "d"),
                ("pkg._e", "e", "e"),
            ],
        ),
    ],
)
def test_module_info_imports(src, module, package, want):
    assert list(extract.module_info(ast.parse(src), module, package).imports) == want


def info(src, module="pkg", package=True):
    return extract.module_info(ast.parse(dedent(src)), module, package)


def test_module_info_stars_and_bound():
    m = info("""
        import os.path
        import numpy as np
        from . import _sub
        from ._a import *
        from .b import *
        def f(): pass
        class C: pass
        X, _y = 1, 2
        Z: int = 3
        def _hidden(): pass
        """)
    assert m.name == "pkg" and m.stars == ("pkg._a", "pkg.b")
    assert m.bound == {"os", "np", "f", "C", "X", "Z"}
    assert m.all_names is None and m.all_from == ()


@pytest.mark.parametrize(
    "src, names, mods",
    [
        ("__all__ = ['a', 'b']", {"a", "b"}, ()),
        ("__all__: list = ('a',)\n__all__.append('b')", {"a", "b"}, ()),
        (
            "from . import _x, _y\n__all__ = _x.__all__.copy()\n"
            "__all__ += _y.__all__\n__all__.extend(['z'])",
            {"z"},
            ("pkg._x", "pkg._y"),
        ),
        (
            "import pkg._q as q\nimport pkg.r\n"
            "__all__ = ['a', *q.__all__] + list(pkg.r.__all__)",
            {"a"},
            ("pkg._q", "pkg.r"),
        ),
        ("__all__ = sorted({'b', 'a'})\n__all__.remove('a')", {"a", "b"}, ()),
    ],
)
def test_module_info_all(src, names, mods):
    m = info(src)
    assert (m.all_names, m.all_from) == (names, mods)


@pytest.mark.parametrize(
    "src",
    [
        "__all__ = names()",
        "__all__ = [s for s in dir()]",
        "__all__ = ['a', f()]",
        "__all__ = [*g()]",
        "__all__ = ['a'] + h()",
        "__all__ = other.__all__",
        "__all__ = f().__all__",
        "__all__: list",
        "__all__ = ['a']\n__all__ += k()",
        "__getattr__, __all__ = attach(__name__)",
        "__all__ = ['a']\n__all__.extend(z)",
    ],
)
def test_module_info_all_unknown(src):
    m = info(src)
    assert (m.all_names, m.all_from) == (None, ())


def test_module_info_all_ignores_other_calls():
    m = info("__all__ = ['a']\nprint(1)\nx.append('b')\n__all__.sort()\nf(1)")
    assert m.all_names == {"a"}


def test_private_module():
    assert extract.private_module("a._b.c") and not extract.private_module("a.b")


def test_registered_defs_are_not_public():
    tree = ast.parse(dedent("""
        @overload(np.sum)
        def np_sum(a):
            pass
        @registry.lower_cast(types.Integer, types.Float)
        def cast(context, builder, fromty, toty, val):
            pass
        @intrinsic
        def fast(typingctx, x):
            pass
        @infer_global(len)
        class LenTemplate:
            def generic(self):
                pass
        @register_jitable
        def helper(x):
            pass
        @functools.lru_cache()
        def cached():
            pass
        """))
    got = {q: p for q, _, p in extract.walk_defs(tree)}
    assert got == {
        "np_sum": False,
        "cast": False,
        "fast": False,
        "LenTemplate": False,
        "LenTemplate.generic": False,
        "helper": True,
        "cached": True,
    }


def test_wrapped_set_is_order_insensitive():
    assert lit("frozenset(('q', 'p', 'r'))") == lit("{'r', 'q', 'p'}")


def free(src):
    return extract.free_names(ast.parse(dedent(src)).body[0])


def test_free_names_ignore_locals_and_keep_callees():
    base = free("def f(a, b):\n    t = a + b\n    return np.sum([x for x in t])\n")
    renamed = free("def g(p, q):\n    u = p + q\n    return np.sum([y for y in u])\n")
    other = free("def h(a, b):\n    t = a + b\n    return _helper([x for x in t])\n")
    nested = free("def k(a):\n    def inner():\n        return a\n    return inner()\n")
    assert base == renamed != other
    assert nested == free("def m(z):\n    return z\n")


@pytest.mark.parametrize(
    "value, name, want",
    [
        (None, "X", True),
        (False, "X", True),
        (16, "X", True),
        (-16, "X", True),
        (17, "X", False),
        (0.5, "HALF", True),
        (0.25, "X", True),
        (2.0, "X", True),
        (10, "X", True),
        (1000, "X", True),
        (1e-9, "TOL", True),
        (0.001, "X", True),
        (300, "TIMEOUT", False),
        (4096, "X", False),
        (0.3, "X", False),
        (3.14159, "X", False),
        (float("inf"), "X", False),
        ((), "X", True),
        ({}, "REGISTRY", True),
        (("a", "b"), "X", False),
        ({"a": 1}, "X", False),
        ("ab", "X", True),
        ("unknown", "UNKNOWN", True),
        ("resolved", "RESOLVED", True),
        ("not-found", "NOT_FOUND", True),
        ("unknown", "LABEL", False),
        ("unknown", None, False),
        (b"\x00\x01", "X", False),
    ],
)
def test_trivial(value, name, want):
    assert extract.trivial(value, name) is want


INIT = """
class Base:
    def __init__(self, a, b=3, *, c=None):
        super().__init__(a)
        self.a = a
        self.b, self.c = b, c
        self.items: list = []
        self.flag = True
        self.mode = "fast"
        self.limits = (0, 255)
        pass

class Worker:
    def __init__(self, a, b):
        self.a = a
        self.b = len(b)
        self.c = a
        self.d = b
        self.e = a

class Free:
    def __init__(self, a):
        self.a = a
        self.b = GLOBAL
        self.c = a
        self.d = a
        self.e = a

def plain(a, b, c):
    a.x = b
    a.y = c
    a.z = b
    a.w = c
    a.v = b

def nothing():
    x.y = 1
    x.z = 2
    x.w = 3
    x.v = 4
"""


def test_boilerplate_bodies_are_not_indexed():
    tree = ast.parse(dedent(INIT))
    got = {f.qualname for f in extract.functions(tree, "p.py", min_shingles=0)}
    assert got == {"Worker.__init__", "Free.__init__", "nothing"}


CALLS = """
import os
from .vcs import run_git as _git

def git_rev(path=None):
    named = os.environ.get(REVISION_ENV, "").strip()
    return named or _git(path, "rev-parse", "--short", "HEAD") or ""

def nested(x):
    return helper(other(x, 1), 2) + obj.method(3) + len(x) + a.b.deep(4)
"""


def test_detail_records_calls():
    tree = ast.parse(dedent(CALLS))
    found = extract.functions(tree, "p.py", min_shingles=0, detail=True)
    rev, nested = found[0], found[1]
    assert set(rev.calls) == {"run_git"}
    assert rev.name == "git_rev"
    sites, held = rev.calls["run_git"]
    assert sites == 1
    assert len(held) and np.isin(held, rev.shingles).all()
    rest = np.setdiff1d(rev.shingles, held)
    assert len(rest) and not np.isin(rest, held).any()
    assert set(nested.calls) == {"helper", "other", "method"}
    assert len(nested.calls["helper"][1]) >= len(nested.calls["other"][1])
    plain = extract.functions(tree, "p.py", min_shingles=0, detail=False)
    assert [f.calls for f in plain] == [None, None]


def test_facts():
    tree = ast.parse(dedent("""
        import numpy.linalg as la, os
        from scipy import signal
        from . import sibling
        from .pkg import thing

        def f():
            import yaml

            class Inner:
                def g(self):
                    pass
    """))
    tops, defs = extract.facts(tree)
    assert tops == {"numpy", "os", "scipy", "yaml"}
    assert defs == {"f", "Inner", "g"}


def callee_names(func):
    """The dotted targets `func`'s callee signatures name."""
    sigs = (func.callees or {}).values()
    return {target for sig in set().union(*sigs) for _, target in sig}


KNOWN = """
from lib.m import find as locate
from . import sibling
from .near import close

def helper(x):
    return x

def project(image, start):
    buf = helper(image)
    near = close(buf)
    return locate(buf, start) + len(buf) + image.find(start) + sibling(near)
"""


def test_project_callees_are_known_by_their_absolute_imports_alone():
    tree = ast.parse(dedent(KNOWN))
    fn = extract.functions(tree, "p.py", min_shingles=0)[1]
    assert fn.name == "project" and callee_names(fn) == {"lib.m.find"}
    assert all(h in fn.shingles for h in fn.callees)


def test_library_callees_are_its_imports_relative_ones_and_its_own_definitions():
    tree = ast.parse(dedent(KNOWN))
    known = {"lib.m.find", "pkg.sub.helper", "pkg.sub.near.close", "pkg.sub.sibling"}
    fn = extract.functions(tree, "p.py", "pkg.sub", 0, package=True)[1]
    assert callee_names(fn) == known
    fn = extract.functions(tree, "p.py", "pkg.sub.mod", 0)[1]
    assert callee_names(fn) == known - {"pkg.sub.helper"} | {"pkg.sub.mod.helper"}


SHADOWED = """
from lib import find, scan, walk

def outer(find, xs):
    scan = xs.pop
    def inner(y):
        from other import walk
        return find(y) + scan(y) * walk(y)
    return inner(xs) + walk(xs)
"""


def test_a_name_a_function_or_one_around_it_binds_is_no_known_callee():
    tree = ast.parse(dedent(SHADOWED))
    outer, inner = extract.functions(tree, "p.py", min_shingles=0)
    assert callee_names(outer) == {"lib.walk"}
    assert callee_names(inner) == {"other.walk"}


def test_a_shingle_that_also_occurs_away_from_a_known_call_is_left_out():
    src = """
        from lib import known

        def once(a):
            x = known(a)
            return x

        def twice(a):
            x = known(a)
            y = unknown(a)
            return x + y
    """
    once, twice = extract.functions(ast.parse(dedent(src)), "p.py", min_shingles=0)
    assert len(once.callees) == 4
    offsets = sorted(
        o for sigs in twice.callees.values() for sig in sigs for o, _ in sig
    )
    assert offsets == [0, 1]
    assert set().union(*once.callees.values()) >= set().union(*twice.callees.values())
