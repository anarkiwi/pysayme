"""AST extraction: normalized shingle sets of functions, and module-level literal
constants."""

from __future__ import annotations

import ast
import builtins
import math
import sys
import threading
import warnings
import zlib
from collections import ChainMap, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np

K = 4
BUILTINS = frozenset(dir(builtins))
_MIX = np.uint64(0x100000001B3)
_TOKEN_IDS: dict[str, int] = {}
DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
#: Nodes whose bodies are a scope of their own: not the enclosing code's to run.
SCOPES = DEFS + (ast.Lambda,)
#: Binary operators whose operands commute (and associate).
COMMUTATIVE = (ast.Add, ast.Mult, ast.BitOr, ast.BitAnd, ast.BitXor)
REGISTRATIONS = frozenset(
    (
        "box",
        "infer",
        "infer_getattr",
        "infer_global",
        "intrinsic",
        "lower",
        "lower_builtin",
        "lower_cast",
        "lower_constant",
        "lower_getattr",
        "lower_getattr_generic",
        "lower_setattr",
        "lower_setattr_generic",
        "overload",
        "overload_attribute",
        "overload_classmethod",
        "overload_method",
        "register_model",
        "type_callable",
        "unbox",
    )
)


def short_name(qualname):
    """The last component of a ``module:qualname``: what a call site names."""
    return qualname.rsplit(":", 1)[-1].rsplit(".", 1)[-1]


class _Located:  # pylint: disable=too-few-public-methods
    """Something defined at its `path` and `line`."""

    path: str
    line: int

    def where(self):
        return f"{self.path}:{self.line}"


@dataclass
class Func(_Located):
    """One function, method or nested function, with its sorted unique shingles."""

    qualname: str
    path: str
    line: int
    shingles: np.ndarray = field(repr=False, compare=False)
    public: bool = True
    free: int = 0
    calls: dict | None = field(default=None, repr=False, compare=False)
    #: {shingle hash: its signatures} of the shingles that hold, wherever they
    #: occur, the name of a call to a known callee (_callee_sites).
    callees: dict | None = field(default=None, repr=False, compare=False)

    positions: tuple | None = field(default=None, repr=False, compare=False)

    @property
    def name(self):
        return short_name(self.qualname)


@dataclass
class Const(_Located):
    """A module-level ``NAME = literal`` (int, str, or a tuple/set/dict of them)."""

    qualname: str
    path: str
    line: int
    value: object
    public: bool = True


class _Tokens(ast.NodeVisitor):
    """Normalized preorder token stream: every non-builtin name is one token, so
    renames vanish; attribute names, builtins, operators and literals are kept."""

    def __init__(self, aliases=None):
        self.out = []
        self.calls = []
        self.named = []
        self.aliases = aliases or {}

    @staticmethod
    def name(ident):
        return ident if ident in BUILTINS else "v"

    def generic_visit(self, node):
        self.out.append(type(node).__name__)
        super().generic_visit(node)

    def visit_Call(self, node):  # pylint: disable=invalid-name
        start = len(self.out)
        if isinstance(node.func, ast.Name) and node.func.id not in BUILTINS:
            self.named.append((start + 1, node.func.id))
        self.generic_visit(node)
        name = callee(node)
        if name and name not in BUILTINS:
            self.calls.append((self.aliases.get(name, name), start, len(self.out)))

    def visit_Name(self, node):  # pylint: disable=invalid-name
        self.out.append(self.name(node.id))

    def visit_arg(self, node):
        self.out.append("arg:" + self.name(node.arg))

    def visit_Attribute(self, node):  # pylint: disable=invalid-name
        self.visit(node.value)
        self.out.append("." + node.attr)

    def visit_Constant(self, node):  # pylint: disable=invalid-name
        v = node.value
        if isinstance(v, bool) or v is None:
            self.out.append(repr(v))
        elif isinstance(v, int):
            self.out.append(f"i{v}")
        elif isinstance(v, (str, bytes)):
            self.out.append("s" if len(v) > 24 else f"s{v!r}")
        else:
            self.out.append(type(v).__name__)

    def visit_FunctionDef(self, node):  # pylint: disable=invalid-name,unused-argument
        self.out.append("def")

    visit_AsyncFunctionDef = visit_Lambda = visit_ClassDef = visit_FunctionDef


def _token_id(tok):
    tid = _TOKEN_IDS.get(tok)
    if tid is None:
        tid = _TOKEN_IDS[tok] = zlib.crc32(tok.encode())
    return tid


def callee(call):
    """The name a call names: ``f`` of ``f(...)`` and of ``obj.f(...)``."""
    f = call.func
    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
        return f.attr
    return getattr(f, "id", None)


def _shingle_run(tokens, k=K):
    """64-bit hash of the run of `k` tokens starting at each position."""
    if len(tokens) < k:
        return np.empty(0, np.uint64)
    ids = np.fromiter(map(_token_id, tokens), np.uint64, len(tokens))
    n = len(ids) - k + 1
    h = ids[:n].copy()
    for i in range(1, k):
        h *= _MIX
        h ^= ids[i : i + n]
    return h


def shingle_hashes(tokens, k=K):
    """Sorted unique 64-bit hashes of every run of `k` consecutive tokens."""
    return np.unique(_shingle_run(tokens, k))


def _call_shingles(run, calls, k=K):
    """{callee: (call sites, hashes only shingles overlapping a call to it hold)}."""
    spans = defaultdict(list)
    for name, start, end in calls:
        spans[name].append((start, end))
    out = {}
    for name, where in spans.items():
        mark = np.zeros(len(run) + 1, np.int64)
        for start, end in where:
            mark[max(0, start - k + 1)] += 1
            mark[min(len(run), end)] -= 1
        inside = np.cumsum(mark[:-1]) > 0
        out[name] = (len(where), np.setdiff1d(run[inside], run[~inside]))
    return out


def _callee_sites(run, named, known, k=K):
    """{shingle hash: frozenset of signatures} of the shingles of `run` every
    occurrence of which holds the name token of a call to a callee in `known`
    ({name: dotted target}); `named` is (token index, name) of each call of a bare
    name. A signature is ((offset in the shingle, dotted target), ...) of one
    occurrence: what the name tokens it erases stood for."""
    at = defaultdict(list)
    for t, ident in named:
        target = known.get(ident)
        if target is not None:
            for i in range(max(0, t - k + 1), min(t, len(run) - 1) + 1):
                at[i].append((t - i, target))
    if not at:
        return None
    where = np.fromiter(at, np.int64, len(at))
    hashes, counts = np.unique(run[where], return_counts=True)
    total = np.unique(run[np.isin(run, hashes)], return_counts=True)[1]
    out = defaultdict(set)
    for i, sig in at.items():
        out[int(run[i])].add(tuple(sorted(sig)))
    return {int(h): frozenset(out[int(h)]) for h in hashes[counts == total]}


def body(fn):
    """`fn`'s statements without its docstring."""
    stmts = fn.body
    if stmts and isinstance(stmts[0], ast.Expr):
        if isinstance(stmts[0].value, ast.Constant):
            return stmts[1:]
    return stmts


def _tokens(fn, aliases=None):
    t = _Tokens(aliases)
    for stmt in body(fn):
        t.visit(stmt)
    return t


def shingles(fn, k=K):
    return shingle_hashes(_tokens(fn).out, k)


def _plain(value, params):
    if isinstance(value, ast.Name):
        return value.id in params
    if isinstance(value, ast.Tuple):
        return all(_plain(e, params) for e in value.elts)
    try:
        ast.literal_eval(value)
    except ValueError:
        return False
    return True


def _super_init(stmt):
    call = stmt.value if isinstance(stmt, ast.Expr) else None
    f = getattr(call, "func", None)
    return (
        isinstance(call, ast.Call)
        and isinstance(f, ast.Attribute)
        and f.attr == "__init__"
        and isinstance(f.value, ast.Call)
        and getattr(f.value.func, "id", None) == "super"
    )


def boilerplate(fn):
    """Whether `fn`'s body only stores parameters or literals on its first argument
    (``self.x = x``), after an optional ``super().__init__(...)``: nothing to share."""
    params = {a.arg for a in ast.walk(fn.args) if isinstance(a, ast.arg)}
    first = fn.args.posonlyargs + fn.args.args
    if not first:
        return False
    own = first[0].arg
    for stmt in body(fn):
        if _super_init(stmt) or isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets, value = [stmt.target], stmt.value
        elif isinstance(stmt, ast.Assign):
            targets, value = stmt.targets, stmt.value
        else:
            return False
        elts = [e for t in targets for e in getattr(t, "elts", [t])]
        if not all(
            isinstance(e, ast.Attribute) and getattr(e.value, "id", None) == own
            for e in elts
        ) or not _plain(value, params - {own}):
            return False
    return True


def registered(node):
    """Whether a def is decorated by a REGISTRATIONS name, bare or called: an
    implementation handed to a registry rather than API."""
    for d in node.decorator_list:
        f = d.func if isinstance(d, ast.Call) else d
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
        if name in REGISTRATIONS:
            return True
    return False


def private_module(module):
    return any(p.startswith("_") for p in module.split("."))


def walk_defs(tree):
    """(qualname, node, public) of every def and class; `public` is importable API:
    no ``_private`` component, not nested in a function, not registered."""

    def walk(node, prefix, public):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, DEFS):
                name = f"{prefix}.{child.name}" if prefix else child.name
                pub = public and not child.name.startswith("_")
                pub = pub and not isinstance(node, _FUNCS) and not registered(child)
                yield name, child, pub
                yield from walk(child, name, pub)

    yield from walk(tree, "", True)


_PARSE_LOCK = threading.RLock()


def parse_source(source, filename="<unknown>", mode="exec"):
    """Keep scanned code's syntax warnings out of redirected diagnostics."""
    if sys.stderr and sys.stderr.isatty():
        return ast.parse(source, filename, mode)
    with _PARSE_LOCK, warnings.catch_warnings(action="ignore", category=SyntaxWarning):
        return ast.parse(source, filename, mode)


def parse(path):
    try:
        return parse_source(Path(path).read_bytes(), filename=str(path))
    except (SyntaxError, ValueError, OSError):
        return None


def parsed(entries):
    """(tree, path, display, module) of each (path, display, module) of `entries` that
    parses; the rest are skipped."""
    for path, display, module in entries:
        tree = parse(path)
        if tree is not None:
            yield tree, path, display, module


def _names(fn):
    """(names `fn`'s body loads, names it binds, whether a ``from`` import is
    anywhere in it)."""
    loads, bound = set(), {a.arg for a in ast.walk(fn.args) if isinstance(a, ast.arg)}
    imports = False
    for stmt in body(fn):
        for n in ast.walk(stmt):
            if isinstance(n, ast.Name):
                (loads if isinstance(n.ctx, ast.Load) else bound).add(n.id)
            elif isinstance(n, ast.arg):
                bound.add(n.arg)
            elif isinstance(n, DEFS):
                bound.add(n.name)
            elif isinstance(n, ast.ImportFrom):
                imports = True
    return loads, bound, imports


def free_names(fn):
    """Hash of the names `fn`'s body loads but never binds: its globals and callees."""
    loads, bound, _ = _names(fn)
    return zlib.crc32("\0".join(sorted(loads - bound)).encode())


def _own_imports(node):
    """The ``from`` imports in `node`'s own scope, not a nested one's."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ImportFrom):
            yield child
        elif not isinstance(child, SCOPES):
            yield from _own_imports(child)


def _import_targets(nodes, parts, relative):
    """{local name: dotted target} of what the ``from M import x as y`` statements
    among `nodes` bind, in a module whose package is `parts`; relative imports
    only when `relative`."""
    return {
        local: sys.intern(target)
        for node in nodes
        if isinstance(node, ast.ImportFrom) and (relative or not node.level)
        for local, target, _ in _imported(node, parts)[0]
    }


def callee_targets(tree, module="", package=False):
    """({name: dotted target} of the callees `tree`'s module level makes known,
    the package relative imports resolve in). ``from M import x as y`` binds ``y``
    to ``M.x``. With a `module` name (a library's; `package` when it is an
    ``__init__``), relative imports resolve and each def and class of the module is
    ``module.name``; without one (project code) those are the project's own, which
    may be copies of anything, and are left out."""
    parts = module.split(".") if module else []
    parts = parts if package else parts[:-1]
    top = list(_module_level(tree.body))
    known = _import_targets(top, parts, bool(module))
    if module:
        known.update(
            (n.name, sys.intern(f"{module}.{n.name}"))
            for n in top
            if isinstance(n, DEFS)
        )
    return known, parts


def import_map(tree):
    """{local name: dotted target} of every absolute import in `tree`, at any depth:
    ``import a.b`` binds ``a``, ``import a.b as c`` binds ``c`` to ``a.b``, and
    ``from m import x as y`` binds ``y`` to ``m.x``."""
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                top = a.name.split(".")[0]
                out[a.asname or top] = a.name if a.asname else top
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            for a in n.names:
                out[a.asname or a.name] = f"{n.module}.{a.name}"
    return out


def import_aliases(tree):
    """{local name: imported name} of `tree`'s renaming ``from M import a as b``."""
    return {
        a.asname: a.name
        for node in _module_level(tree.body)
        if isinstance(node, ast.ImportFrom)
        for a in node.names
        if a.asname
    }


def shapes(tree, min_shingles):
    """Indexable function bodies, retaining the full normalized token order."""
    for name, node, _ in walk_defs(tree):
        if isinstance(node, _FUNCS) and not boilerplate(node):
            tokens = _tokens(node).out
            if (
                len(tokens) >= min_shingles + K - 1
                and len(shingle_hashes(tokens)) >= min_shingles
            ):
                yield tuple(tokens), name, node.lineno


def functions(
    tree, display, module="", min_shingles=12, k=K, detail=False, package=False
):
    """Funcs of `tree`'s defs with `min_shingles` or more shingles, except
    boilerplate ones, each with the shingles that name its known callees
    (callee_targets of `module` and `package`, and the function's own imports,
    less the names it or a function around it binds or imports); with `detail`,
    each records the shingles its calls hold."""
    return list(_functions(tree, display, module, min_shingles, k, detail, package))


def _functions(tree, display, module, min_shingles, k, detail, package):
    aliases = import_aliases(tree) if detail else None
    known, parts = callee_targets(tree, module, package)
    bound = {}
    for name, node, pub in walk_defs(tree):
        if not isinstance(node, _FUNCS):
            continue
        loads, mine, imports = _names(node)
        own = _own_imports(node) if imports else ()
        local = _import_targets(own, parts, bool(module))
        path = name.split(".")
        outer = (".".join(path[:i]) for i in range(1, len(path)))
        around = [bound[q] for q in outer if q in bound]
        bound[name] = mine | local.keys()
        if boilerplate(node):
            continue
        t = _tokens(node, aliases)
        run = _shingle_run(t.out, k)
        if detail:
            sh, positions = np.unique(run, return_index=True)
        else:
            sh = np.unique(run)
        if len(sh) >= min_shingles:
            q = f"{module}:{name}" if module else name
            free = zlib.crc32("\0".join(sorted(loads - mine)).encode())
            f = Func(q, display, node.lineno, sh, pub, free)
            hidden = mine.union(*around) - local.keys() | mine
            scope = ChainMap(local, known)
            visible = {
                n: scope[n] for _, n in t.named if n in scope and n not in hidden
            }
            f.callees = _callee_sites(run, t.named, visible, k)
            if detail:
                f.positions = k, positions
                f.calls = _call_shingles(run, t.calls, k)
            yield f


def facts(tree):
    """(top-level modules `tree` imports absolutely, names it defines)."""
    tops, defs = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            tops.update(a.name.split(".", 1)[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            tops.add(node.module.split(".", 1)[0])
        elif isinstance(node, DEFS):
            defs.add(node.name)
    return tops, defs


def _fold(text):
    return "".join(ch for ch in text.lower() if ch.isalnum())


def _simple_number(v):
    """Small ints, binary fractions of sixteenths up to 16, and powers of ten."""
    if isinstance(v, int) and abs(v) <= 16:
        return True
    if isinstance(v, float) and not math.isfinite(v):
        return False
    if abs(v) <= 16 and float(v * 16).is_integer():
        return True
    if v == 0:
        return False
    exp = round(math.log10(abs(v)))
    return abs(v) == 10**exp if exp >= 0 else abs(v) == float(f"1e{exp}")


def trivial(v, name=None):
    """Whether a constant's value carries no information: None, a bool, an empty
    container, a short string or one spelling its own `name`, or a simple number."""
    if isinstance(v, bool) or v is None:
        return True
    if isinstance(v, str):
        return len(v) < 4 or (name is not None and _fold(v) == _fold(name))
    if isinstance(v, (tuple, dict)):
        return not v
    return isinstance(v, (int, float)) and _simple_number(v)


def _assignments(tree):
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        elif isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        else:
            continue
        for t in targets:
            if isinstance(t, ast.Name):
                yield node.lineno, t.id, value
            elif isinstance(t, ast.Tuple) and isinstance(value, ast.Tuple):
                for e, v in zip(t.elts, value.elts):
                    if isinstance(e, ast.Name):
                        yield node.lineno, e.id, v


def literal(v):
    """The value of a literal expression (``frozenset((...))`` and friends unwrapped,
    sets and lists as sorted tuples), or raise ValueError."""
    if (
        isinstance(v, ast.Call)
        and isinstance(v.func, ast.Name)
        and v.func.id in ("frozenset", "set", "tuple")
        and len(v.args) == 1
        and not v.keywords
    ):
        unordered = v.func.id != "tuple"
        v = v.args[0]
    else:
        unordered = False
    try:
        lit = ast.literal_eval(v)
    except (TypeError, SyntaxError, MemoryError, RecursionError) as e:
        raise ValueError(str(e)) from e
    if isinstance(lit, (list, set, frozenset)) or (
        unordered and isinstance(lit, tuple)
    ):
        lit = tuple(sorted(lit, key=repr))
    return lit


def constants(tree, display, module=""):
    out = []
    for line, name, value in _assignments(tree):
        if name.startswith("__"):
            continue
        try:
            lit = literal(value)
        except ValueError:
            continue
        if not trivial(lit, name):
            q = f"{module}:{name}" if module else name
            out.append(Const(q, display, line, lit))
    return out


def _module_level(stmts):
    for node in stmts:
        yield node
        if isinstance(node, ast.If):
            yield from _module_level(node.body + node.orelse)
        elif isinstance(node, ast.Try):
            handlers = [x for h in node.handlers for x in h.body]
            yield from _module_level(
                node.body + handlers + node.orelse + node.finalbody
            )


class Module(NamedTuple):
    """What one module (or its ``.pyi`` stub) binds and exports, statically:
    `declared` when it assigns ``__all__`` at all, `explicit` the names it
    re-exports with the ``import x as x`` idiom."""

    name: str
    imports: tuple
    stars: tuple
    bound: frozenset
    all_names: frozenset | None
    all_from: tuple
    declared: bool = False
    explicit: frozenset = frozenset()


_SEQUENCE_CALLS = frozenset(("list", "tuple", "sorted", "set", "frozenset"))


def _dotted(node, aliases):
    if isinstance(node, ast.Name):
        return aliases.get(node.id)
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value, aliases)
        return base and f"{base}.{node.attr}"
    return None


def _element(node, aliases):
    if isinstance(node, ast.Starred):
        return _all_parts(node.value, aliases)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}, []
    return None


def _unwrapped(node):
    """The sequence a ``list(x)``-style or ``x.copy()`` call copies, else None."""
    if not isinstance(node, ast.Call) or node.keywords or len(node.args) > 1:
        return None
    f = node.func
    if isinstance(f, ast.Name) and f.id in _SEQUENCE_CALLS and node.args:
        return node.args[0]
    if isinstance(f, ast.Attribute) and f.attr == "copy" and not node.args:
        return f.value
    return None


def _all_parts(node, aliases):
    """(names, modules whose ``__all__`` is included) of an ``__all__`` value, or
    None when it is not statically known."""
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        parts = [_element(e, aliases) for e in node.elts]
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        parts = [_all_parts(node.left, aliases), _all_parts(node.right, aliases)]
    elif isinstance(node, ast.Attribute) and node.attr == "__all__":
        mod = _dotted(node.value, aliases)
        parts = [mod and (set(), [mod])]
    else:
        inner = _unwrapped(node)
        parts = [None if inner is None else _all_parts(inner, aliases)]
    if None in parts:
        return None
    return set().union(*(p[0] for p in parts)), [m for p in parts for m in p[1]]


def _is_all(node):
    return isinstance(node, ast.Name) and node.id == "__all__"


def _all_updates(node):
    """The values `node` assigns or adds to ``__all__``: ``[]`` for none, None for
    one that is not statically known."""
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(isinstance(t, ast.Tuple) and any(map(_is_all, t.elts)) for t in targets):
            return None
        hit = node.value is not None and any(map(_is_all, targets))
        return [node.value] if hit else []
    call = node.value if isinstance(node, ast.Expr) else None
    f = getattr(call, "func", None)
    if not (
        isinstance(call, ast.Call)
        and isinstance(f, ast.Attribute)
        and _is_all(f.value)
        and len(call.args) == 1
    ):
        return []
    return {"extend": call.args, "append": [ast.List([call.args[0]])]}.get(f.attr, [])


def _imported(node, parts):
    """(local name, dotted target, re-export or None) of each name an import
    binds, and the sources of its ``*`` imports."""
    if isinstance(node, ast.Import):
        tops = [(a, a.asname or a.name.split(".", 1)[0]) for a in node.names]
        return [(t, a.name if a.asname else t, None) for a, t in tops], []
    keep = len(parts) - node.level + 1 if node.level else 0
    if keep < 0:
        return [], []
    src = ".".join(parts[:keep] + ([node.module] if node.module else []))
    named = [a for a in node.names if a.name != "*"]
    got = [(a.asname or a.name, f"{src}.{a.name}", a) for a in named]
    stars = [src] if len(named) < len(node.names) else []
    return [(loc, t, (src, a.name, loc)) for loc, t, a in got], stars


def _assigned(node):
    if isinstance(node, DEFS):
        return [node.name]
    if not isinstance(node, (ast.Assign, ast.AnnAssign)):
        return []
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    elts = [e for t in targets for e in (t.elts if isinstance(t, ast.Tuple) else [t])]
    return [e.id for e in elts if isinstance(e, ast.Name)]


def module_info(tree, module, package):
    """`tree`'s Module record: its module-level ``from M import`` re-exports and
    ``*`` imports (``if``/``try`` blocks included), public bound names and
    ``__all__``, whose parts may name other modules' ``__all__``."""
    parts = module.split(".") if module else []
    if not package:
        parts = parts[:-1]
    imports, stars, bound, aliases = [], [], set(), {}
    names, mods, known, explicit = set(), [], None, set()
    for node in _module_level(tree.body):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            explicit.update(a.asname for a in node.names if a.asname == a.name)
            got, star = _imported(node, parts)
            stars += star
            for local, target, imp in got:
                aliases[local] = target
                bound.add(local)
                imports += [imp] if imp else []
        bound.update(_assigned(node))
        updates = _all_updates(node)
        for got in (
            [None] if updates is None else (_all_parts(v, aliases) for v in updates)
        ):
            if got is None:
                known = False
            elif known is not False:
                known = True
                names |= got[0]
                mods += got[1]
    return Module(
        module,
        tuple(imports),
        tuple(stars),
        frozenset(b for b in bound if not b.startswith("_")),
        frozenset(names) if known else None,
        tuple(mods) if known else (),
        known is not None,
        frozenset(explicit),
    )
