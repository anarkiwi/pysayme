"""Input kinds of callables' parameters, seeded probe inputs, and output digests:
what behavioural fingerprinting runs and compares, in parent and worker alike."""

from __future__ import annotations

import ast
import faulthandler
import functools
import hashlib
import importlib
import importlib.util
import inspect
import itertools
import os
import signal
import sys
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .extract import parse_source

KINDS = ("bytes", "f8[]", "c16[]", "bool[]", "int", "float")
FALLBACK = frozenset(("f8[]", "int"))
UNKNOWN = frozenset()
MAX_REQUIRED = 3
CALL_TIMEOUT = 2.0
EDGE_TIMEOUT = 0.25
OUTPUT_CAP = 1 << 20
PROBES = (
    {"bytes": (0, 1, 5, 17), "array": (7, 64, 7, 64), "int": (3, 8, 5, 12)},
    {"bytes": (2, 9, 31, 64), "array": (11, 33, 11, 33), "int": (4, 6, 9, 7)},
    {
        "bytes": (3, 255, 256, 257, 1, 1000, 4, 0),
        "array": (1, 2, 129, 1000, 5, 3, 256, 33),
        "int": (1 << 15, -(1 << 15), 1 << 16, 1 << 31, -(1 << 31), 1 << 32)
        + ((1 << 63) - 1, -3),
        "scale": (1e3, -1.0, 2.0**15, 2.0**31, 1e9, -(2.0**16), 1e12, 1e-6),
    },
)
N_PROBES = 4
EDGE = 2
SHAPES = 3
KINDLY = 4
N_FOREIGN = 7
N_PAIRS = 4
REPEATED = (3, 1, 3, 2, 1, 0, 2)
_ARRAYS = (
    "ndarray",
    "NDArray",
    "ArrayLike",
    "array_like",
    "array-like",
    "array",
    "sequence",
)
_SEQUENCES = frozenset(("list", "tuple", "Sequence", "Iterable", "Collection"))
_NAMES = {
    "bytes": "bytes",
    "bytearray": "bytes",
    "memoryview": "bytes",
    "Buffer": "bytes",
    "ReadableBuffer": "bytes",
    "ByteString": "bytes",
    "buffer": "bytes",
    "bytes-like": "bytes",
    "int": "int",
    "ints": "int",
    "integer": "int",
    "integers": "int",
    "SupportsIndex": "int",
    "Integral": "int",
    "_IntLike_co": "int",
    "float": "float",
    "floats": "float",
    "scalar": "float",
    "number": "float",
    "Real": "float",
    "_FloatLike_co": "float",
}
_DOC = {k.lower(): v for k, v in _NAMES.items()}
_IGNORED = frozenset(("none", "nonetype", "optional", "default", "or", "of", "type"))
_UNSUPPORTED = frozenset(
    ("str", "string", "dict", "mapping", "callable", "function", "path", "pathlike")
    + ("bool", "boolean", "literal", "set", "slice", "file", "complex")
)


class Spec(NamedTuple):
    """Kinds of each required positional parameter (UNKNOWN: no evidence), and the
    keyword bindings to probe: the defaults first, then one alternative each."""

    kinds: tuple
    bindings: tuple = ((),)


def _element(words, default="f8[]"):
    """The array kind whose element type `words` name; None for integer elements
    or, unless `default`, unnamed ones."""
    low = " ".join(words).lower()
    if "complex" in low:
        return "c16[]"
    if "bool" in low:
        return "bool[]"
    if any(w in low for w in ("float", "real", "double", "inexact", "number")):
        return "f8[]"
    return None if "int" in low else default


def _arraylike(name):
    return name not in _NAMES and any(a in name for a in _ARRAYS)


def _word(name, inner=(), strict=True):
    """Kinds one type name means, with `inner` the names it is parametrised by:
    {"?"} for a name that is no probed kind, None for an unknown one unless
    `strict`."""
    if name in _NAMES:
        return {_NAMES[name]}
    if _arraylike(name):
        return {_element([name, *inner]) or "?"}
    if name in _SEQUENCES:
        return {_element(inner, None) or "?"}
    if name.lower() in _IGNORED:
        return set()
    return {"?"} if strict or name.lower() in _UNSUPPORTED else None


def _last(node):
    return node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")


def _names(node):
    return [
        _last(n) for n in ast.walk(node) if isinstance(n, (ast.Name, ast.Attribute))
    ]


def annotation_kinds(node, strict=True):
    """Kinds an annotation AST, object or source text allows: UNKNOWN when it gives
    no evidence, ``{"?"}`` when it allows no probed kind. Unless `strict`, a name
    that is no known type is no evidence."""
    if node is None or node is inspect.Parameter.empty:
        return UNKNOWN
    if not isinstance(node, (str, ast.AST)):
        node = inspect.formatannotation(node)
    got = _ann(ast.Constant(node) if isinstance(node, str) else node, strict)
    return UNKNOWN if got is None else frozenset(got - {"?"}) or frozenset(("?",))


def _ann(node, strict):  # pylint: disable=too-many-return-statements
    if isinstance(node, ast.Constant):
        if node.value is None:
            return set()
        try:
            return _ann(parse_source(str(node.value), mode="eval").body, strict)
        except SyntaxError:
            return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _union(_ann(node.left, strict), _ann(node.right, strict))
    if isinstance(node, ast.Subscript):
        base = _last(node.value)
        elts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if base in ("Optional", "Union"):
            return _union(*(_ann(e, strict) for e in elts))
        if base == "Annotated":
            return _ann(elts[0], strict)
        return _word(base, _names(node.slice), strict)
    if isinstance(node, (ast.Name, ast.Attribute)):
        name = _last(node)
        return None if name in ("Any", "object") else _word(name, (), strict)
    return {"?"} if strict else None


def _union(*parts):
    known = [p for p in parts if p is not None]
    return set().union(*known) if known else None


def merge(*evidence):
    """One parameter's kinds from several sources: the probed kinds any allows,
    else ``{"?"}`` when one rules them out, else UNKNOWN."""
    every = frozenset().union(*evidence)
    return (every & frozenset(KINDS)) or (every and frozenset(("?",)))


def doc_types(doc):
    """{parameter: type text} of a numpydoc ``Parameters`` section."""
    lines = inspect.cleandoc(doc).splitlines() if isinstance(doc, str) else []
    out = {}
    for i, line in enumerate(lines[:-1]):
        if line.strip() == "Parameters" and _rule(lines[i + 1]):
            for j in range(i + 2, len(lines)):
                text = lines[j]
                if j + 1 < len(lines) and _rule(lines[j + 1]) and text.strip():
                    break
                if text and not text[0].isspace() and text.strip():
                    names, _, typ = text.partition(":")
                    for n in names.split(","):
                        out.setdefault(n.strip().lstrip("*"), typ.strip())
            break
    return out


def _rule(line):
    s = line.strip()
    return len(s) >= 3 and set(s) == {"-"}


def doc_kinds(typ):
    """(kinds, literal choices) of a numpydoc type line."""
    choices = ()
    lo, hi = typ.find("{"), typ.find("}")
    if 0 <= lo < hi:
        try:
            choices = tuple(sorted(ast.literal_eval(typ[lo : hi + 1]), key=repr))
        except (ValueError, SyntaxError, TypeError):
            choices = ()
        typ = typ[:lo] + typ[hi + 1 :]
    for ch in ",()[]":
        typ = typ.replace(ch, " ")
    words = typ.split()
    if not words:
        return UNKNOWN, choices
    kinds, skip = set(), 0
    for i, w in enumerate(words):
        if i < skip:
            continue
        if w.lower() in _DOC:
            kinds.add(_DOC[w.lower()])
        elif _arraylike(w.lower()):
            of = words[i + 1 : i + 2] == ["of"]
            kinds.add(_element(words[i + 2 : i + 3]) if of else "f8[]")
            skip = i + 3 if of else 0
    kinds.discard(None)
    return frozenset(kinds) or frozenset(("?",)), choices


@functools.lru_cache(maxsize=None)
def _stub(path):
    try:
        tree = parse_source(Path(path).read_bytes())
    except (OSError, SyntaxError, ValueError):
        return {}
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            out.setdefault(node.name, []).append(node.args)
    return out


def _stub_kinds(obj, modules):
    """{parameter: kinds} of `obj` in the ``.pyi`` stub of one of `modules`,
    united over overloads."""
    name = getattr(obj, "__name__", None)
    for mod in modules:
        file = getattr(sys.modules.get(mod), "__file__", None)
        if not file or not name:
            continue
        found = _stub(str(Path(file).with_suffix(".pyi"))).get(name)
        if found:
            out = defaultdict(frozenset)
            for args in found:
                for a in args.posonlyargs + args.args:
                    out[a.arg] |= annotation_kinds(a.annotation, strict=False)
            return out
    return {}


_OPERATORS = (ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp)
_OPERATOR_PARTS = _OPERATORS + (
    ast.Name,
    ast.Constant,
    ast.operator,
    ast.unaryop,
    ast.cmpop,
    ast.boolop,
    ast.expr_context,
)


def _returned(obj):
    """The expression `obj`'s body returns when the body is that one return (or
    `obj` is that lambda), with its parameter names; else (None, ())."""
    try:
        tree = parse_source(inspect.cleandoc("\n" + inspect.getsource(obj)))
    except (OSError, TypeError, SyntaxError, ValueError):
        return None, ()
    node = next(
        (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.Lambda))),
        None,
    )
    if node is None:
        return None, ()
    params = {a.arg for a in ast.walk(node.args) if isinstance(a, ast.arg)}
    if isinstance(node, ast.Lambda):
        return node.body, params
    stmts = node.body
    if stmts and isinstance(stmts[0], ast.Expr):
        if isinstance(stmts[0].value, ast.Constant):
            stmts = stmts[1:]
    if len(stmts) == 1 and isinstance(stmts[0], ast.Return):
        return stmts[0].value, params
    return None, ()


def operator_only(obj):
    """Whether library callable `obj` is an operator by another name: an alias of
    an ``operator`` function, or a function whose body only returns one operator
    expression of its parameters and literals (``return b - a``), or one call on
    its parameters alone (``return op(a, b)``). Matching one says nothing."""
    if getattr(obj, "__module__", None) in ("operator", "_operator"):
        return True
    if not inspect.isfunction(obj):
        return False
    expr, params = _returned(obj)
    if isinstance(expr, ast.Call):
        return (
            bool(expr.args)
            and not expr.keywords
            and all(isinstance(a, ast.Name) and a.id in params for a in expr.args)
        )
    if not isinstance(expr, _OPERATORS):
        return False
    names = [n.id for n in ast.walk(expr) if isinstance(n, ast.Name)]
    return all(isinstance(n, _OPERATOR_PARTS) for n in ast.walk(expr)) and all(
        n in params for n in names
    )


def spec(obj, module=None):
    """Spec of a library callable, or None when it is not probed: a class, a
    generator or coroutine, an operator by another name (operator_only), no
    signature, or no 1 to MAX_REQUIRED required positional parameters (or any
    required keyword-only one)."""
    obj = inspect.unwrap(obj)
    if (
        inspect.isclass(obj)
        or inspect.isgeneratorfunction(obj)
        or inspect.iscoroutinefunction(obj)
        or inspect.isasyncgenfunction(obj)
        or operator_only(obj)
    ):
        return None
    docs = doc_types(getattr(obj, "__doc__", None))
    if isinstance(obj, np.ufunc):
        names = [f"x{i + 1}" if obj.nin > 1 else "x" for i in range(obj.nin)]
        kinds = tuple(doc_kinds(docs.get(n, ""))[0] for n in names)
        return Spec(kinds) if 1 <= obj.nin <= MAX_REQUIRED else None
    try:
        params = list(inspect.signature(obj).parameters.values())
    except (TypeError, ValueError):
        return None
    empty = inspect.Parameter.empty
    positional = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
    required = [p for p in params if p.kind in positional and p.default is empty]
    if any(p.kind == p.KEYWORD_ONLY and p.default is empty for p in params):
        return None
    if not 1 <= len(required) <= MAX_REQUIRED:
        return None
    stub = _stub_kinds(obj, [module, getattr(obj, "__module__", None)])
    kinds = tuple(
        merge(
            annotation_kinds(p.annotation, strict=False),
            stub.get(p.name, UNKNOWN),
            doc_kinds(docs.get(p.name, ""))[0],
        )
        for p in required
    )
    bindings = [()]
    for p in params:
        if p.default is empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if p.kind == p.POSITIONAL_ONLY:
            continue
        if isinstance(p.default, bool):
            bindings.append(((p.name, not p.default),))
        else:
            for c in doc_kinds(docs.get(p.name, ""))[1]:
                if c != p.default:
                    bindings.append(((p.name, c),))
    return Spec(kinds, tuple(bindings))


def kind_tuples(kinds, unknown=FALLBACK):
    """Every kind tuple a spec's parameters allow, with `unknown` for each
    parameter without evidence; none when a parameter allows no probed kind."""
    sets = [sorted((k or unknown) & set(KINDS)) for k in kinds]
    return list(itertools.product(*sets))


def project_specs(tree):
    """(qualname, line, kinds) of `tree`'s module-level functions and the static
    methods of its module-level classes that take 1 to MAX_REQUIRED required
    positional parameters, pytest tests and fixtures excluded."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            yield from _project_spec(node, node.name)
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and "staticmethod" in [
                    getattr(d, "id", None) for d in sub.decorator_list
                ]:
                    yield from _project_spec(sub, f"{node.name}.{sub.name}")


def _project_spec(node, qualname):
    a = node.args
    if node.name.startswith("test") or any(
        "fixture" in _names(d) for d in node.decorator_list
    ):
        return
    if any(d is None for d in a.kw_defaults):
        return
    pos = a.posonlyargs + a.args
    required = pos[: len(pos) - len(a.defaults)]
    if 1 <= len(required) <= MAX_REQUIRED:
        kinds = tuple(annotation_kinds(r.annotation) for r in required)
        yield qualname, node.lineno, kinds


def _rng(probe_set, kind, param, index):
    return np.random.default_rng([probe_set, KINDS.index(kind), param, index])


def _array(kind, rng, n, scale=1.0):
    if kind == "bool[]":
        return rng.random(n) < 0.5
    x = rng.standard_normal(n)
    if kind == "c16[]":
        x = x + 1j * rng.standard_normal(n)
    x[rng.integers(n)] = 0
    return x * scale


def _foreign(i):
    """Foreign input `i`: one of no kind the parameter was read as."""
    values = (
        None,
        "a/b/c",
        [1.5, -2.25, 0.0],
        np.arange(6.0).reshape(2, 3) - 2.5,
        {"k": 1.5, "j": [2, 3]},
        [[1.0], [2.0, 3.0]],
        np.float64(2.5),
    )
    return values[i % N_FOREIGN]


def _pair(i, param):
    """Pair probe `i` for parameter position `param`: values that compare equal
    under a tolerance or across sequence types but not under ``==``."""
    near = 0.1 + 0.2
    pairs = (
        (near, 0.3),
        ([1.0, near], [1.0, 0.3]),
        ({"k": near}, {"k": 0.3}),
        ([1.0, 2.5], (1.0, 2.5)),
    )
    return pairs[i][min(param, 1)]


def _repeated(kind, param):
    """A probe of `kind` holding repeated values, offset by `param`."""
    if kind == "int":
        return 2 + param
    if kind == "float":
        return 1.5 + param
    if kind == "bytes":
        return bytes(v + param for v in REPEATED)
    x = np.array(REPEATED, np.float64) + param
    if kind == "bool[]":
        return x % 2 == 1
    return x * (1 + 1j) if kind == "c16[]" else x


def _shaped(kind, param, index):
    """Shape probe `index` for parameter position `param`: KINDLY probes of
    `kind` (a long array, a bool for an int, a large float; values a hair apart
    across parameters, ints included; tiny magnitudes; repeated values), then
    foreign inputs, then pair probes."""
    if index >= KINDLY + N_FOREIGN:
        return _pair(index - KINDLY - N_FOREIGN, param)
    if index >= KINDLY:
        return _foreign(index - KINDLY + param)
    if index == 3:
        return _repeated(kind, param)
    return _kindly(kind, param, index)


def _kindly(kind, param, index):
    rng = _rng(SHAPES, kind, 0, index)
    if kind == "int":
        return (True, 6, np.int64(-7))[index]
    if kind == "float":
        return (2.5e6 + 0.125, (0.1 + 0.2) if param % 2 == 0 else 0.3, 1.25e-7)[index]
    n = (1200, 9, 5)[index]
    if kind == "bytes":
        return rng.bytes(n)
    x = _array(kind, rng, n, 1e-7 if index == 2 else 1.0)
    if index != 1 or kind == "bool[]":
        return x
    x[1] = 6.0 + 6e-12
    return x * (1 + param * 1e-12)


def make(kind, probe_set, param, index):
    """Probe input `index` of `kind` for parameter position `param`; numeric
    arrays hold one zero."""
    if probe_set == SHAPES:
        return _shaped(kind, param, index)
    table = PROBES[probe_set]
    shifted = (index + param) % n_probes(probe_set)
    rng = _rng(probe_set, kind, param, index)
    scale = table.get("scale", (1.0,) * len(table["int"]))[shifted]
    if kind == "bytes":
        return rng.bytes(table["bytes"][shifted])
    if kind == "int":
        return table["int"][shifted]
    if kind == "float":
        return float(np.round(rng.uniform(-1.0, 3.0), 3)) * scale
    return _array(kind, rng, table["array"][index], scale)


def n_probes(probe_set):
    """The number of probes in probe set `probe_set`."""
    if probe_set == SHAPES:
        return KINDLY + N_FOREIGN + N_PAIRS
    return len(PROBES[probe_set]["int"])


class Raised(NamedTuple):
    """A call that raised, by exception type."""

    name: str


def _numeric(h, x, scale):
    kind = x.dtype.kind
    tag = {"u": "i"}.get(kind, kind)
    if scale and x.size >= 2 and kind in "iufc":
        x = x.astype(np.complex128 if kind == "c" else np.float64)
        finite = np.isfinite(x)
        norm = np.linalg.norm(x[finite])
        x = np.where(finite, x / (norm or 1.0), x)
        kind = tag = x.dtype.kind
    h.update(f"{tag}{x.shape}".encode())
    if kind in "biu":
        h.update(x.astype(np.int64).tobytes())
        return
    v = np.ascontiguousarray(x, np.complex128 if kind == "c" else np.float64)
    v = v.view(np.float64).ravel()
    finite = np.isfinite(v)
    if not finite.all():
        h.update(np.where(np.isnan(v), 1, np.where(v > 0, 2, 3) * ~finite).tobytes())
        v = np.where(finite, v, 0.0)
    top = float(np.abs(v).max()) if v.size else 0.0
    h.update(f"{top:.9g}".encode())
    if top:
        h.update(np.rint(v / top * 1e9).astype(np.int64).tobytes())


def _feed(h, x, scale, budget, mask, inner=False):
    """Hash `x`'s canonical form into `h`, a part whose digest is in `mask` as a
    marker; whether any part of it is informative. A scalar `inner` to a list,
    tuple or dict is tagged numpy (a numpy scalar or 0-d array) or Python."""
    # pylint: disable=too-many-return-statements
    if mask and digest(x, scale)[0] in mask:
        h.update(b"=")
        return False
    if isinstance(x, Raised):
        h.update(b"!" + x.name.encode())
        return False
    if inner and (
        isinstance(x, (bool, int, float, complex, np.generic))
        or (isinstance(x, np.ndarray) and not x.ndim)
    ):
        h.update(b"n" if isinstance(x, (np.generic, np.ndarray)) else b"p")
    if x is None or isinstance(x, (bool, np.bool_)):
        h.update(repr(None if x is None else bool(x)).encode())
        return True
    if isinstance(x, (int, np.integer)):
        h.update(b"i%d" % int(x))
        return True
    if isinstance(x, (float, complex, np.number)):
        x = np.asarray(x)
    if isinstance(x, np.ndarray):
        budget[0] -= x.size
        if budget[0] < 0 or x.dtype.kind not in "biufc":
            h.update(b"?")
            return False
        _numeric(h, x, scale)
        return True
    if isinstance(x, (bytes, bytearray, memoryview, str)):
        data = x.encode() if isinstance(x, str) else bytes(x)
        budget[0] -= len(data)
        h.update(b"s" if isinstance(x, str) else b"y")
        h.update(b"%d:" % len(data) + data)
        return budget[0] >= 0
    if isinstance(x, (list, tuple)):
        h.update(b"[%d" % len(x) if isinstance(x, list) else b"(%d" % len(x))
        oks = [_feed(h, e, scale, budget, mask, True) for e in x]
        return any(oks)
    if isinstance(x, (dict, set, frozenset)):
        items = x.values() if isinstance(x, dict) else x
        keys = x.keys() if isinstance(x, dict) else [None] * len(x)
        parts = sorted(digest((k, v), scale, mask) for k, v in zip(keys, items))
        h.update(b"{" if isinstance(x, dict) else b"<")
        h.update(b"%d" % len(parts) + b"".join(d for d, _ in parts))
        return any(ok for _, ok in parts)
    h.update(b"?")
    return False


def digest(x, scale=False, mask=frozenset()):
    """(8-byte hash, informative?) of an output's canonical form: numbers rounded
    to 1e-9 of their array's largest magnitude, numeric arrays divided by their
    norm if `scale`. Exceptions, opaque objects and `mask`ed parts inform nothing."""
    h = hashlib.blake2b(digest_size=8)
    ok = _feed(h, x, scale, [OUTPUT_CAP], mask)
    return h.digest(), ok


class Fingerprint(NamedTuple):
    """Output digests over a probe set, exact and scale-normalised, and whether
    each distinguishes the function (see `fingerprint`)."""

    exact: tuple
    scale: tuple
    exact_ok: bool
    scale_ok: bool


ROUNDINGS = (np.trunc, np.floor, np.ceil, np.rint)


def near_identities(x):
    """What `x` is when passed through cast or cut to whole numbers: a scalar as a
    0-d int64 or float64 array; each of `ROUNDINGS` of a float array of 2 or more
    elements, as floats and as int64; none for anything else."""
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return [np.asarray(x, np.int64), np.asarray(x, np.float64)]
    if not isinstance(x, np.ndarray) or x.dtype.kind != "f" or x.size < 2:
        return []
    whole = [r(x) for r in ROUNDINGS]
    return whole + [w.astype(np.int64) for w in whole]


def _passed_through(args, scale):
    return frozenset(
        digest(v, scale)[0] for a in args for v in (a, *near_identities(a))
    )


def fingerprint(outputs, inputs):
    """Fingerprint of `outputs` given each probe's `inputs`. It distinguishes when,
    with inputs passed through masked (unchanged, or a float array cut to whole
    numbers), 2+ distinct outputs inform, and two probes whose inputs differ only
    in array values give different outputs."""
    shapes = [
        tuple(np.shape(a) if isinstance(a, np.ndarray) else digest(a) for a in args)
        for args in inputs
    ]
    pairs = [
        (i, j) for j in range(len(shapes)) for i in range(j) if shapes[i] == shapes[j]
    ]
    parts = []
    for scale in (False, True):
        masks = [_passed_through(args, scale) for args in inputs]
        seen = [digest(o, scale, m) for o, m in zip(outputs, masks)]
        useful = {d for d, ok in seen if ok}
        varies = not pairs or any(seen[i][0] != seen[j][0] for i, j in pairs)
        exact = tuple(digest(o, scale)[0] for o in outputs)
        parts.append((exact, len(useful) >= 2 and varies))
    return Fingerprint(parts[0][0], parts[1][0], parts[0][1], parts[1][1])


class _Late(BaseException):
    """A probe call ran past CALL_TIMEOUT."""


def _disarm():
    """Stop the C watchdog and the alarm `_call` started, the alarm last: while either
    runs, the alarm still ticks, and a tick outside `_call` stops both."""
    faulthandler.cancel_dump_traceback_later()
    signal.setitimer(signal.ITIMER_REAL, 0)


def _alarm(_signum, frame):
    """Interrupt the `_call` running; with none, the call it timed is over (its own
    cleanup was cut short by an earlier tick), so stop the timers."""
    while frame is not None:
        if frame.f_code is _call.__code__:
            raise _Late
        frame = frame.f_back
    _disarm()


def _call(fn, args, kw, late=False):
    """`fn(*args, **kw)`, or its Raised; SIGALRM interrupts it after CALL_TIMEOUT
    (raised on), or with `late` after EDGE_TIMEOUT (a Raised), and faulthandler's
    C watchdog ends the process if C code holds on past CALL_TIMEOUT."""
    signal.signal(signal.SIGALRM, _alarm)
    limit = EDGE_TIMEOUT if late else CALL_TIMEOUT
    signal.setitimer(signal.ITIMER_REAL, limit, limit)
    faulthandler.dump_traceback_later(2 * CALL_TIMEOUT + 1, exit=True)
    try:
        with np.errstate(all="ignore"):
            return fn(*args, **kw)
    except _Late:
        if late:
            return Raised("_Late")
        raise
    except BaseException as e:  # pylint: disable=broad-exception-caught
        return Raised(type(e).__name__)
    finally:
        _disarm()


def resolve(target):
    """The callable a (sys.path entry, module or file, qualname) target names."""
    root, module, qualname = target
    if root and root not in sys.path:
        sys.path.insert(0, root)
    if module.endswith(".py"):
        name = "_pysayme_" + hashlib.blake2b(module.encode(), digest_size=8).hexdigest()
        mod = sys.modules.get(name)
        if mod is None:
            loc = importlib.util.spec_from_file_location(name, module)
            mod = importlib.util.module_from_spec(loc)
            sys.modules[name] = mod
            loc.loader.exec_module(mod)
    else:
        mod = importlib.import_module(module)
    obj = mod
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def edge_digests(outputs):
    """Per probe, (exact, scale-normalised) digests of an output that informs, or
    None for an exception, opaque object or anything else that does not."""
    out = []
    for o in outputs:
        exact, ok = digest(o)
        out.append((exact, digest(o, True)[0]) if ok else None)
    return tuple(out)


def _tag(x):
    if isinstance(x, str):
        return "s"
    return "b" if isinstance(x, (bool, np.bool_)) else ""


def shape_digests(outputs):
    """Per shape probe, edge_digests' (exact, scale-normalised) digests of an
    output and its tag: "s" for a str, "b" for a truth value, else ""; None for
    an exception; () for a call past EDGE_TIMEOUT or an output that does not
    inform."""
    out = []
    for o, e in zip(outputs, edge_digests(outputs)):
        if isinstance(o, Raised):
            out.append(() if o.name == "_Late" else None)
        else:
            out.append((*e, _tag(o)) if e else ())
    return tuple(out)


def run(task):
    """{(binding, kinds): Fingerprint} of a (target, bindings, kind tuples, probe
    set) task, or None when the target cannot be resolved or a call times out. On
    the EDGE and SHAPES sets a call that times out counts as raising, and each
    value is edge_digests or shape_digests."""
    target, bindings, tuples, probe_set = task
    late = probe_set in (EDGE, SHAPES)
    cwd = os.getcwd()
    try:
        fn = resolve(target)
        out = {}
        for binding, kinds in itertools.product(bindings, tuples):
            outs, ins = [], []
            for i in range(n_probes(probe_set)):
                args = [make(k, probe_set, j, i) for j, k in enumerate(kinds)]
                ins.append([make(k, probe_set, j, i) for j, k in enumerate(kinds)])
                outs.append(_call(fn, args, dict(binding), late))
                os.chdir(cwd)
            if probe_set == SHAPES:
                out[binding, kinds] = shape_digests(outs)
            elif probe_set == EDGE:
                out[binding, kinds] = edge_digests(outs)
            else:
                out[binding, kinds] = fingerprint(outs, ins)
        return out
    except BaseException:  # pylint: disable=broad-exception-caught
        return None
    finally:
        os.chdir(cwd)


def _digests(row, n, form, late):
    """Whether `row` is a tuple of `n` entries, each None, () if `late`, or a tuple
    of values of the types `form`."""
    return (
        isinstance(row, tuple)
        and len(row) == n
        and all(
            d is None
            or (late and d == ())
            or (
                isinstance(d, tuple)
                and len(d) == len(form)
                and all(map(isinstance, d, form))
            )
            for d in row
        )
    )


def answered(task, out):
    """Whether `out` has the shape `run` gives `task`."""
    _, bindings, tuples, probe_set = task
    n = n_probes(probe_set)

    def shaped(v):
        if probe_set == SHAPES:
            return _digests(v, n, (bytes, bytes, str), True)
        if probe_set == EDGE:
            return _digests(v, n, (bytes, bytes), False)
        return (
            isinstance(v, Fingerprint)
            and all(
                isinstance(t, tuple)
                and len(t) == n
                and all(isinstance(d, bytes) for d in t)
                for t in v[:2]
            )
            and all(isinstance(b, bool) for b in v[2:])
        )

    return (
        isinstance(out, dict)
        and set(out) == set(itertools.product(bindings, tuples))
        and all(map(shaped, out.values()))
    )
