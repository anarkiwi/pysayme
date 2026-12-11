"""Memory mode: arrays held that need not be (see docs/memory.md).

Static checks, per function, project code only, on `vectorize`'s array provenance:

- ``COPY``: a copy of an array (``.copy()``, ``np.copy``, ``np.array``) bound to a local
  name that is only read, whose source is never written either, and that does not leave the
  function. A copy that is written, returned, stored or handed to a callee that may write it
  is a snapshot and is never reported.
- ``FRESH``: a copy (``.copy()``, ``np.copy``, ``np.array``) of an array that was just
  made and that nothing else holds: ``x.astype(f).copy()``, ``np.copy(a * b)``,
  ``x[mask].copy()``. Wherever the copy goes, written or returned, the copied array could
  have gone there itself. ``np.asarray(x, dtype)`` and ``np.ascontiguousarray`` are a view
  when nothing needs converting, so a copy of one is ``likely``.
- ``ROUNDTRIP``: an array turned into a Python list and back (``np.array(a.tolist())``).
- ``CHAIN``: a full-size elementwise intermediate bound to a name that is read once, as an
  operand of the next elementwise expression. numpy reuses an unnamed temporary in place
  (temporary elision); a name holds it alive, so each one costs a whole array. Reported
  when one function holds at least ``CHAIN_MIN`` of them.
- ``WIDEN``: a bool mask stored as ``int64`` or ``float64`` (``(a > 0).astype(float)``,
  ``np.where(c, 1, 0)``), 8 bytes for one bit; numpy arithmetic takes the bool array.

The quadratic accumulation (``np.concatenate`` in a loop) is `vectorize`'s ``GROW``.

The traced checks (``narrow:`` and ``replica:``) are in `pysayme.trace`, recorded while a
trace runs with ``trace-memory``, and judged by `judge`.

Each finding is keyed ``mem:path:qualname -> KIND``, so the allowlist, its reasons and its
shrink-only rule apply unchanged.
"""

# pylint: disable=too-many-branches,too-many-return-statements,too-many-boolean-expressions

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from fnmatch import fnmatch
from typing import NamedTuple

import numpy as np

from .vecexpr import ARRAY, LIKELY, LISTED, PROVED, _aliases, _own, _text
from .trace import DISTINCT_MAX, RETAIN_RATIO
from .vectorize import _Scope, _decorated, _defs

MEM = "mem:"
NARROW = "narrow:"
REPLICA = "replica:"
BROADCAST = "broadcast:"
RETAIN = "retain:"
#: Returns a broadcast must hold at, each with the axis longer than one.
BROADCAST_CALLS = 2
#: Named single-use elementwise intermediates one function must hold to be reported.
CHAIN_MIN = 2
#: Provenance passes beyond `vectorize`'s three, until the kinds stop changing.
SETTLE = 12
COPIERS = frozenset(("numpy.copy", "numpy.array"))
#: Methods that write the array they are called on.
WRITERS = frozenset(
    """fill sort resize put itemset setfield partition byteswap setflags __setitem__
    __iadd__ __isub__ __imul__""".split()
)
#: numpy functions that write an argument (the first, unless an ``out=`` names another).
NP_WRITERS = frozenset(
    """copyto put place putmask fill_diagonal random.shuffle add.at subtract.at
    multiply.at""".split()
)
ELEMENTWISE = (
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift,
)  # fmt: skip
WIDE = frozenset(
    ("int", "float", "numpy.int64", "numpy.float64", "numpy.int_", "numpy.double")
)
#: Methods of an array that return a new array (a reduction only with an axis).
FRESH_METHODS = frozenset(
    """astype flatten copy round clip cumsum cumprod take repeat conj conjugate dot
    argsort compress searchsorted""".split()
)
#: Views whose copy changes the layout (a contiguous transpose), a reason to copy.
LAYOUT = frozenset(("transpose", "swapaxes", "moveaxis"))
#: The ones whose name alone says so, on a receiver of unknown kind too.
FRESH_ANY = frozenset(("astype", "flatten", "copy"))
REDUCING = frozenset("sum mean std var prod max min any all ptp argmax argmin".split())
#: numpy functions returning a new array (besides every ufunc called without ``out``).
FRESH_NP = frozenset(
    """zeros ones empty full zeros_like ones_like empty_like full_like arange linspace
    logspace geomspace concatenate stack vstack hstack dstack column_stack where outer
    convolve correlate diff cumsum cumprod sort argsort unique tile repeat array copy
    diag kron cross interp polyval meshgrid histogram bincount""".split()
)
#: numpy functions that convert only when they must: a view of an array already right.
MAYBE_NP = frozenset(("asarray", "ascontiguousarray", "asfortranarray", "asanyarray"))
#: numpy and scipy functions that return a tuple of arrays: unpacked, each name is an
#: array (the positions that are, when not every one is).
TUPLED = {
    **dict.fromkeys(
        """linalg.svd linalg.qr linalg.eig linalg.eigh meshgrid histogram histogram2d
        divmod modf frexp nonzero indices tril_indices triu_indices diag_indices
        broadcast_arrays split array_split hsplit vsplit dsplit""".split()
    ),
    "linalg.lstsq": (0, 1, 3),
    "histogramdd": (0,),
}
SCIPY_TUPLED = {
    **dict.fromkeys(
        """signal.welch signal.periodogram signal.csd signal.coherence signal.stft
        signal.istft signal.spectrogram signal.freqz signal.freqs signal.sosfreqz
        signal.group_delay linalg.svd linalg.qr linalg.eig linalg.eigh linalg.lu
        linalg.lu_factor""".split()
    ),
    "signal.find_peaks": (0,),
}
#: Of `TUPLED`, the ones whose arrays are views of their arguments.
TUPLED_VIEWS = frozenset(
    "split array_split hsplit vsplit dsplit broadcast_arrays".split()
)
#: Filter designs that return ``(b, a)`` unless an ``output=`` asks for another form.
DESIGNS = frozenset(
    "butter cheby1 cheby2 ellip bessel iirfilter iirnotch iirpeak iirdesign".split()
)
HOW = {
    "FRESH": "the copied array is new and held by nothing else: drop the copy and use "
    "it directly",
    "COPY": "the copy is only read and its source is never written: use the array itself "
    "(a view, or np.asarray)",
    "ROUNDTRIP": "the array goes to a Python list and back: use it (or .astype) directly",
    "CHAIN": "each named intermediate is read once by the next elementwise step, so it "
    "holds a whole array numpy would otherwise reuse in place: write the steps as one "
    "expression, or update one array in place (c -= m; c *= c)",
    "WIDEN": "a bool mask stored 8 bytes an element: keep the bool array; numpy "
    "arithmetic and reductions take it as 0 and 1",
}


class Finding(NamedTuple):
    """One statement that holds memory it need not."""

    path: str
    line: int
    qualname: str
    kind: str
    source: str
    detail: str = ""
    tier: str = PROVED

    def key(self):
        return f"{MEM}{self.path}:{self.qualname} -> {self.kind}"

    def __str__(self):
        extra = f" ({self.detail})" if self.detail else ""
        return (
            f"{self.path}:{self.line} {self.qualname} {self.kind}: `{self.source}`"
            f"{extra}; {HOW[self.kind]} [{self.key()}]"
        )


def _unpacked(sc, target, value):
    """`(name, part, kind)` of each name a tuple assignment binds, `part` the expression
    its array comes from where the value spells it, else the whole value; `kind` `ARRAY`
    when the value says so, else None. A starred target, or a value whose length is not
    known, binds nothing known."""
    if not isinstance(target, (ast.Tuple, ast.List)):
        return []
    elts = target.elts
    if any(not isinstance(e, ast.Name) for e in elts):
        return []
    if isinstance(value, (ast.Tuple, ast.List)):
        if len(value.elts) != len(elts) or any(
            isinstance(v, ast.Starred) for v in value.elts
        ):
            return []
        return [(e.id, v, sc.kind(v)) for e, v in zip(elts, value.elts)]
    if not isinstance(value, ast.Call):
        return [(e.id, value, None) for e in elts]
    full = sc.res(value.func) or ""
    head, _, tail = full.partition(".")
    kws = {kw.arg for kw in value.keywords}
    table = TUPLED if head == "numpy" else SCIPY_TUPLED if head == "scipy" else {}
    if tail in table:
        at = table[tail]
    elif (
        head == "numpy"
        and tail == "unique"
        and kws & {"return_index", "return_inverse", "return_counts"}
    ):
        at = None
    elif head == "numpy" and tail == "where" and len(value.args) == 1:
        at = None
    elif (
        head == "scipy"
        and tail.startswith("signal.")
        and (tail.removeprefix("signal.") in DESIGNS and "output" not in kws)
    ):
        at = None
    elif head == "scipy" and tail == "signal.lfilter" and "zi" in kws:
        at = None
    else:
        return [(e.id, value, None) for e in elts]
    return [
        (e.id, value, ARRAY if at is None or i in at else None)
        for i, e in enumerate(elts)
    ]


class _MemScope(_Scope):
    """`vectorize`'s provenance, and the names a tuple assignment binds:
    ``u, s, vh = np.linalg.svd(m)``, ``f, p = welch(x)``, ``a, b = x * 2, y + 1``."""

    def _pass(self):
        super()._pass()
        kinds = defaultdict(set)
        single = set()
        for n in _own(self.body):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        single.add(t.id)
                    for name, _, kind in _unpacked(self, t, n.value):
                        kinds[name].add(kind)
            elif isinstance(n, (ast.AugAssign, ast.For, ast.AnnAssign)):
                single.update(_names(n.target))
            elif isinstance(n, (ast.With, ast.AsyncWith)):
                for item in n.items:
                    if item.optional_vars is not None:
                        single.update(_names(item.optional_vars))
        for name, got in kinds.items():
            if got != {ARRAY}:
                self.env.pop(name, None)
            elif name not in single:
                self.env[name] = ARRAY
            elif self.env.get(name) != ARRAY:
                self.env.pop(name, None)


def _names(node):
    return [n.id for n in ast.walk(node) if isinstance(n, ast.Name)]


VIEWS = frozenset(
    "reshape view ravel squeeze transpose swapaxes T real imag flat diagonal".split()
)


def _aliased(node):
    """The local names whose array `node` may be, or be a view of: ``x``, ``x[1:]``,
    ``x.T``, ``(x, y)``, ``x.reshape(...)``; not a new array computed from them."""
    if isinstance(node, (ast.Name, ast.Subscript, ast.Attribute)):
        base = _base(node)
        return [base] if base else []
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return [n for e in node.elts for n in _aliased(e)]
    if isinstance(node, ast.Starred):
        return _aliased(node.value)
    if isinstance(node, ast.IfExp):
        return _aliased(node.body) + _aliased(node.orelse)
    if isinstance(node, ast.Dict):
        return [n for v in node.values for n in _aliased(v)]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in VIEWS
    ):
        return _aliased(node.func.value)
    if isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)):
        return _names(node)
    return []


def _base(node):
    """The local name an expression reads its array from (``x[a:b]`` and ``x.T`` read
    ``x``), or None."""
    while isinstance(node, (ast.Subscript, ast.Attribute)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


class _Uses:
    """How each local name of one function is used: written, escaping, read."""

    def __init__(self, body, sc):
        self.sc = sc
        self.written, self.escapes = set(), set()
        self.loads = Counter()
        self.binops = defaultdict(
            list
        )  # name -> the BinOp/UnaryOp nodes it is an operand of
        self.aliases = defaultdict(set)  # name -> the names whose arrays it may be
        for n in _own(body):
            self._visit(n)
        self.resolve()

    def alias(self, name, value):
        """`name = value`: what is written through `name`, or leaves through it, is
        written or leaves for each array `value` may be."""
        for other in _aliased(value):
            if other != name:
                self.aliases[name].add(other)

    def _unpack(self, target, value):
        """`a, b = value`: each name may be the array of the part it is bound from; the
        parts of ``np.split`` and ``np.broadcast_arrays`` are views of their arguments.
        """
        for name, part, _ in _unpacked(self.sc, target, value):
            if isinstance(part, ast.Call):
                full = self.sc.res(part.func) or ""
                if full.removeprefix("numpy.") in TUPLED_VIEWS:
                    for a in part.args:
                        self.alias(name, a)
                continue
            self.alias(name, part)

    def resolve(self):
        """Spread writes and escapes from each name to the names it may alias, and writes
        back: a view's values change when the array it views is written."""
        for _ in range(4):
            for name, others in self.aliases.items():
                if name in self.written:
                    self.written |= others
                elif self.written & others:
                    self.written.add(name)
                if name in self.escapes:
                    self.escapes |= others

    def _store(self, target):
        name = _base(target)
        if name and not isinstance(target, ast.Name):
            self.written.add(name)

    def _visit(self, n):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            self.loads[n.id] += 1
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            for t in getattr(n, "targets", [getattr(n, "target", None)]):
                if t is not None:
                    self._store(t)
                    if isinstance(t, (ast.Attribute, ast.Subscript)):
                        self.escapes.update(_aliased(n.value))
                    elif isinstance(t, ast.Name):
                        self.alias(t.id, n.value)
                    if isinstance(t, (ast.Tuple, ast.List)):
                        for e in t.elts:
                            self._store(e)
                        self._unpack(t, n.value)
        elif isinstance(n, ast.AugAssign):
            name = _base(n.target)
            if name:
                self.written.add(name)
        elif isinstance(n, (ast.Return, ast.Yield, ast.YieldFrom)):
            if n.value is not None:
                self.escapes.update(_aliased(n.value))
        elif isinstance(n, (ast.BinOp, ast.UnaryOp)):
            for part in (n.left, n.right) if isinstance(n, ast.BinOp) else (n.operand,):
                if isinstance(part, ast.Name):
                    self.binops[part.id].append(n)
        elif isinstance(n, ast.Call):
            self._call(n)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            self.escapes.update(n.names)
        elif isinstance(n, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef)):
            # A closure may write or keep what it captures.
            self.escapes.update(_names(n))

    def _call(self, n):
        func = n.func
        full = self.sc.res(func) or ""
        if isinstance(func, ast.Attribute) and func.attr in WRITERS:
            name = _base(func.value)
            if name:
                self.written.add(name)
        for kw in n.keywords:
            if kw.arg == "out":
                self.written.update(_names(kw.value))
        np_call = full.split(".")[0] in self.sc.roots
        if np_call:
            tail = full.split(".", 1)[-1]
            if tail in NP_WRITERS and n.args:
                self.written.update(_names(n.args[0]))
            return
        method_of_array = isinstance(func, ast.Attribute) and self.sc.kind(
            func.value
        ) in (ARRAY,)
        if method_of_array or full in ("len", "print", "isinstance", "float", "int"):
            return
        # Any other callee may write or keep an array it is given.
        for a in list(n.args) + [kw.value for kw in n.keywords]:
            if isinstance(a, ast.Starred):
                a = a.value
            self.escapes.update(_aliased(a))


class _Finder:
    def __init__(self, sc, body, params, rel, qual):
        self.sc, self.body, self.rel, self.qual = sc, list(body), rel, qual
        self.params = {p.arg for p in params}
        self.uses = _Uses(self.body, sc)
        self.out = []
        self.fresh = set()  # id() of the copy calls reported as FRESH
        self._strict = None

    def add(self, node, kind, detail="", tier=PROVED):
        self.out.append(
            Finding(self.rel, node.lineno, self.qual, kind, _text(node), detail, tier)
        )

    def run(self):
        chain = []
        for n in _own(self.body):
            if isinstance(n, ast.Call):
                self._fresh_copy(n)
        for n in _own(self.body):
            if isinstance(n, ast.Assign):
                self._assign(n, chain)
            if isinstance(n, ast.Call):
                self._roundtrip(n)
        if len(chain) >= CHAIN_MIN:
            first, *_ = chain
            names = ", ".join(t for t, _ in chain)
            self.add(first[1], "CHAIN", f"{len(chain)} intermediates: {names}", LIKELY)
        return self.out

    def _copied(self, v):
        """The expression a copy call `v` copies, whatever its kind, or None."""
        if not isinstance(v, ast.Call):
            return None
        func = v.func
        if isinstance(func, ast.Attribute) and func.attr == "copy" and not v.args:
            if {kw.arg for kw in v.keywords} <= {"order"}:
                return func.value
            return None
        if (self.sc.res(func) or "") in COPIERS and len(v.args) == 1:
            if {kw.arg for kw in v.keywords} <= {"copy"} and not any(
                isinstance(kw.value, ast.Constant) and not kw.value.value
                for kw in v.keywords
            ):
                return v.args[0]
        return None

    def _fresh(self, e):
        """`PROVED` when `e` makes a new array nothing else holds, `LIKELY` when it may be a
        view of one already held, else None."""
        if isinstance(e, ast.BinOp) and isinstance(e.op, ELEMENTWISE + (ast.MatMult,)):
            return PROVED if self.sc.kind(e) == ARRAY else None
        if isinstance(e, ast.Compare) or (
            isinstance(e, ast.UnaryOp) and not isinstance(e.op, ast.Not)
        ):
            return PROVED if self.sc.kind(e) == ARRAY else None
        if isinstance(e, ast.Subscript):
            if self.sc.kind(e.value) != ARRAY:
                return None
            index = e.slice.elts if isinstance(e.slice, ast.Tuple) else [e.slice]
            if any(
                isinstance(i, (ast.Compare, ast.List)) or self.sc.kind(i) == ARRAY
                for i in index
            ):
                return PROVED  # an index array: numpy gathers into a new array
            return self._fresh(e.value)  # a view of a new array is unshared too
        if isinstance(e, ast.Attribute) and e.attr in ("real", "imag"):
            return self._fresh(e.value)
        if isinstance(e, ast.Attribute) and e.attr == "T":
            return None  # copying a transpose lays it out contiguously: not redundant
        if not isinstance(e, ast.Call):
            return None
        func, kws = e.func, {kw.arg: kw.value for kw in e.keywords}
        full = self.sc.res(func) or ""
        head, _, tail = full.partition(".")
        if full.startswith(("numpy.fft.", "scipy.fft.")) and "out" not in kws:
            return PROVED
        if head == "numpy":
            if "out" in kws:
                return None
            if tail in MAYBE_NP:
                return LIKELY
            if tail in FRESH_NP or tail == "linalg.inv":
                return PROVED
            if isinstance(getattr(np, tail, None), np.ufunc):
                return PROVED
            return None
        if not isinstance(func, ast.Attribute):
            return None
        method, receiver = func.attr, func.value
        if method == "astype" and isinstance(kws.get("copy"), ast.Constant):
            if not kws["copy"].value:
                return LIKELY  # a view when the dtype already matches
        if "out" in kws:
            return None
        if method in LAYOUT:
            return None  # the copy lays the view out contiguously
        if method in VIEWS:
            return self._fresh(receiver)
        array = self.sc.kind(receiver) == ARRAY or self._fresh(receiver) == PROVED
        if method in FRESH_ANY or (array and method in FRESH_METHODS):
            return PROVED
        if array and method in REDUCING and (e.args or "axis" in kws):
            return PROVED
        return None

    def _fresh_copy(self, n):
        copied = self._copied(n)
        if copied is None:
            return
        tier = self._fresh(copied)
        if tier is None:
            return
        self.fresh.add(id(n))
        what = _text(copied)
        what = what if len(what) <= 40 else what[:37] + "..."
        self.add(n, "FRESH", f"copies `{what}`", tier)

    def _copy_source(self, v):
        """The array expression `v` copies, or None."""
        if not isinstance(v, ast.Call):
            return None
        if (
            isinstance(v.func, ast.Attribute)
            and v.func.attr == "copy"
            and not v.args
            and self.sc.kind(v.func.value) == ARRAY
        ):
            return v.func.value
        full = self.sc.res(v.func) or ""
        if full in COPIERS and len(v.args) == 1 and self.sc.kind(v.args[0]) == ARRAY:
            kws = {kw.arg for kw in v.keywords}
            if kws <= {"copy"} and not any(
                kw.arg == "copy"
                and isinstance(kw.value, ast.Constant)
                and not kw.value.value
                for kw in v.keywords
            ):
                return v.args[0]
        if (
            isinstance(v.func, ast.Attribute)
            and v.func.attr == "astype"
            and len(v.args) == 1
            and isinstance(v.args[0], ast.Attribute)
            and v.args[0].attr == "dtype"
            and ast.dump(v.args[0].value) == ast.dump(v.func.value)
            and not v.keywords
        ):
            return v.func.value
        return None

    def _assign(self, n, chain):
        if len(n.targets) != 1 or not isinstance(n.targets[0], ast.Name):
            return
        name, v = n.targets[0].id, n.value
        src = self._copy_source(v)
        if src is not None:
            if id(v) in self.fresh:
                return
            u = self.uses
            clean = name not in u.written and name not in u.escapes
            clean = clean and not any(b in u.written for b in _aliased(src))
            if clean and u.loads[name]:
                self.add(n, "COPY", f"`{name}` is only read")
            return
        if self._widen(v) and name not in self.uses.written:
            self.add(n, "WIDEN")
            return
        if self._chained(name, v):
            chain.append((name, n))

    def _chained(self, name, v):
        """Whether `name = v` is an elementwise intermediate read once, as a direct operand
        of an elementwise expression: one numpy would elide if it were not named."""
        if name in self.params or self.sc.env.get(name) != ARRAY:
            return False
        if not (isinstance(v, ast.BinOp) and isinstance(v.op, ELEMENTWISE)):
            return False
        if self.sc.kind(v) != ARRAY or not self._sized(v):
            return False
        u = self.uses
        if u.loads[name] != 1 or name in u.written or name in u.escapes:
            return False
        users = u.binops.get(name, [])
        return len(users) == 1 and (
            not isinstance(users[0], ast.BinOp) or isinstance(users[0].op, ELEMENTWISE)
        )

    def _sized(self, e):
        """Whether `e` reads an array that is not built from scalars alone: an array
        parameter, or a name `_sized` holds of. ``np.round(4.0 * t)`` of a scalar is a
        scalar whatever provenance says."""
        if self._strict is None:
            self._strict = {p for p in self.params if self.sc.env.get(p) == ARRAY}
            for _ in range(3):
                for n in _own(self.body):
                    if (
                        isinstance(n, ast.Assign)
                        and len(n.targets) == 1
                        and isinstance(n.targets[0], ast.Name)
                        and self.sc.env.get(n.targets[0].id) == ARRAY
                        and set(_names(n.value)) & self._strict
                    ):
                        self._strict.add(n.targets[0].id)
        return bool(set(_names(e)) & self._strict)

    def _widen(self, v):
        if not isinstance(v, ast.Call):
            return False
        func = v.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "astype"
            and len(v.args) == 1
            and isinstance(func.value, ast.Compare)
            and self.sc.kind(func.value) == ARRAY
        ):
            return (self.sc.res(v.args[0]) or "") in WIDE
        full = self.sc.res(func) or ""
        if full == "numpy.where" and len(v.args) == 3 and not v.keywords:
            a, b = v.args[1], v.args[2]
            consts = all(isinstance(x, ast.Constant) for x in (a, b))
            return (
                consts
                and {a.value, b.value} == {0, 1}
                and self.sc.kind(v.args[0]) == ARRAY
                and not all(isinstance(x.value, bool) for x in (a, b))
            )
        return False

    def _roundtrip(self, n):
        full = self.sc.res(n.func) or ""
        if full not in ("numpy.array", "numpy.asarray") or len(n.args) != 1:
            return
        arg = n.args[0]
        if self.sc.kind(arg) == LISTED:
            self.add(n, "ROUNDTRIP")
        elif isinstance(arg, ast.ListComp) and len(arg.generators) == 1:
            gen = arg.generators[0]
            if (
                not gen.ifs
                and isinstance(gen.target, ast.Name)
                and isinstance(arg.elt, ast.Name)
                and arg.elt.id == gen.target.id
                and self.sc.kind(gen.iter) == ARRAY
            ):
                self.add(n, "ROUNDTRIP")


def scan(source, rel, cfg):
    """Findings in one file's `source`."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    aliases = _aliases(tree)
    if not any(v.split(".")[0] in cfg.array_libs for v in aliases.values()):
        return []
    out = []
    for qual, fn in _defs(tree.body):
        if _decorated(fn, aliases):
            continue
        a = fn.args
        params = a.posonlyargs + a.args + a.kwonlyargs
        sc = _MemScope(aliases, {}, cfg, params, fn.body)
        for _ in range(SETTLE):  # a long chain of names takes a pass a link
            held = dict(sc.env)
            sc._pass()  # pylint: disable=protected-access
            if sc.env == held:
                break
        out += _Finder(sc, fn.body, params, rel, qual).run()
    return out


def find(files, cfg, likely=False):
    """{allowlist key: Finding} of every (path, rel, _) in `files`; one finding per key,
    the first in the file. ``CHAIN`` is `LIKELY` (the source cannot say how large the
    arrays are) and is left out unless `likely`."""
    out = {}
    for path, rel, _ in files:
        if any(fnmatch(rel, p) for p in cfg.vectorize_exclude):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for f in scan(text, rel, cfg):
            if f.tier == PROVED or likely:
                out.setdefault(f.key(), f)
    return out


# -- the traced checks ----------------------------------------------------------------------


def _mb(n):
    return f"{n / 1e6:.1f} MB" if n >= 1e5 else f"{n / 1e3:.1f} kB"


def _testing(func, wide):
    return wide is not None and wide(func.rpartition(":")[0])


#: Narrowings exact by construction rather than by the tests' parameters: gated alone.
STRUCTURAL = "structural"
#: Elements per distinct value a float array needs to be an alphabet rather than a grid.
REUSE = 8
#: An integer range that did not grow across returns of different sizes.
FIXED = "fixed range"
#: A float array of few distinct values (an alphabet, levels) that round-trips.
ALPHABET = "alphabet"


def _proof(stored, fits, got):
    """`(why, None)` when a narrowing is gated, `(None, why not)` when it is a notice.

    A ``complex128`` that round-trips through ``complex64`` is exact by construction (the
    data's format), and so is a complex array with no imaginary part in more than one test.
    An integer narrowing (to bool too) must hold across returns of at least two sizes
    without its largest magnitude growing with the size (an index or a count grows). A float
    one must hold few distinct values, each recurring at least `REUSE` times (an alphabet of
    levels); a grid of distinct values is exact only at the tests' rates.
    """
    if stored.kind == "c" and fits == np.complex64:
        return STRUCTURAL, None
    if stored.kind == "c" and fits.kind == "f":
        if len(got["scopes"]) < 2:
            return None, "no imaginary part in one test"
        return STRUCTURAL, None
    if stored.kind in "iu":
        sizes = sorted((int(k), v) for k, v in got.get("sizes", {}).items())
        if len(sizes) < 2:
            return None, "seen at one size"
        if sizes[-1][1] > sizes[0][1]:
            return None, "range grows with size"
        return FIXED, None
    if stored.kind == "f":
        distinct = got.get("distinct", 0)
        if not distinct or distinct > DISTINCT_MAX:
            return None, "many distinct values"
        if got.get("reuse", 0) < REUSE:
            return None, "few values, but few repeats: a grid"
        return ALPHABET, None
    return None, "unproved"


def _fold_narrow(records):
    narrow = {}
    for r in (r for r in records if r.get("kind") == "narrow"):
        k = (r["func"], r["index"], r["dtype"])
        got = narrow.setdefault(
            k,
            {"fits": r["fits"], "calls": 0, "bytes": 0, "scopes": set(), "sizes": {},
             "distinct": 0},
        )  # fmt: skip
        got["fits"] = np.promote_types(got["fits"], r["fits"]).str
        got["calls"] += r["calls"]
        got["bytes"] = max(got["bytes"], r["bytes"])
        got["scopes"].update(r["scopes"])
        got["distinct"] = max(got["distinct"], r.get("distinct", 0))
        if "reuse" in r:
            got["reuse"] = min(got.get("reuse", r["reuse"]), r["reuse"])
        got["constant"] = got.get("constant", 0) + r.get("constant", 0)
        for axis, (seen, held) in r.get("axes", {}).items():
            counts = got.setdefault("axes", {}).setdefault(axis, [0, 0])
            counts[0] += seen
            counts[1] += held
        for size, peak in r.get("sizes", {}).items():
            got["sizes"][size] = max(got["sizes"].get(size, 0), peak)
    return narrow


def judge(records, min_bytes, wide=None, tests=False, retain_ratio=RETAIN_RATIO):
    """`({key: message}, occurred, notices)` of a traced run's memory records
    (`trace.read_memory`).

    - ``narrow:path:qualname[i] -> stored:narrowest``: a project function's return value (its
      i-th member, if it returns a tuple) held wider than every traced call's values need,
      the narrowest being the join (`numpy.promote_types`) of every call's. Gated only when
      `_proof` holds; the rest are counted in the notices.
    - ``replica:path:qualname -> path:qualname``: an array one function returned that holds
      the same values as a live array another function returned, sharing no memory with
      it. A function that returns the same values twice while both are alive computed them
      twice: that is the storage side of a repeat, and is a notice.

    A finding holds at least `min_bytes`; `occurred` is every narrowing and replica key at
    any size and tier, so an allowlist entry does not go stale when its tier changes. A
    ``retain:`` finding is gated on its buffer being at least `retain_ratio` times the
    views that keep it, whatever its size.
    Arrays returned by test code are left out unless `tests`.
    """
    found, occurred, unproved, constant = {}, set(), [], []
    folded = _fold_narrow(records)
    for (func, index, dtype), got in sorted(folded.items()):
        if not tests and _testing(func, wide):
            continue
        where = f"{func}[{index}]" if index >= 0 else func
        key, message = _broadcast(where, got)
        if key:
            occurred.add(key)
            if got["bytes"] >= min_bytes:
                found[key] = message
        if got.get("constant", 0) == got["calls"] and got["bytes"] >= min_bytes:
            constant.append((got["bytes"], where, got))
    for (func, index, dtype), got in sorted(folded.items()):
        stored, fits = np.dtype(dtype), np.dtype(got["fits"])
        if fits.itemsize >= stored.itemsize or (not tests and _testing(func, wide)):
            continue
        where = f"{func}[{index}]" if index >= 0 else func
        key = f"{NARROW}{where} -> {stored.name}:{fits.name}"
        occurred.add(key)
        if got["bytes"] < min_bytes:
            continue
        saved = got["bytes"] - got["bytes"] // stored.itemsize * fits.itemsize
        why, why_not = _proof(stored, fits, got)
        if why is None:
            unproved.append((saved, where, f"{stored.name}:{fits.name}", why_not))
            continue
        found[key] = (
            f"{where} returns {stored.name} arrays whose values fit {fits.name} exactly "
            f"in every traced call ({why}; {got['calls']} calls in "
            f"{len(got['scopes'])} tests, up to {_mb(got['bytes'])}; {_mb(saved)} less "
            f"as {fits.name}) [{key}]"
        )
    replicas, twice = {}, {}
    for r in (r for r in records if r.get("kind") == "replica"):
        if not tests and (_testing(r["func"], wide) or _testing(r["held"], wide)):
            continue
        same = r["func"] == r["held"]
        key = r["func"] if same else f"{REPLICA}{r['func']} -> {r['held']}"
        got = (twice if same else replicas).setdefault(
            key, {"count": 0, "bytes": 0, "scopes": set()}
        )
        got["count"] += r["count"]
        got["bytes"] = max(got["bytes"], r["bytes"])
        got["scopes"].update(r["scopes"])
    for key, got in sorted(replicas.items()):
        occurred.add(key)
        if got["bytes"] >= min_bytes:
            new, _, held = key.removeprefix(REPLICA).partition(" -> ")
            found[key] = (
                f"{new} returns an array holding the same values as a live one {held} "
                f"returned, sharing no memory with it ({got['count']} times in "
                f"{len(got['scopes'])} tests, up to {_mb(got['bytes'])} held twice): return "
                f"the input, a view, or the array already held [{key}]"
            )
    loose = _retained(records, found, occurred, retain_ratio, wide, tests)
    return (
        found,
        occurred,
        _notices(unproved, twice, min_bytes, constant, loose, retain_ratio),
    )


def _retained(records, found, occurred, ratio, wide, tests):
    """Add the ``retain:`` findings, those confirmed with a buffer at least `ratio` times
    the views that alone kept it; the candidates never confirmed, for the notice."""
    folded = {}
    for r in (r for r in records if r.get("kind") == "retain"):
        if not tests and _testing(r["func"], wide):
            continue
        got = folded.setdefault(
            (r["func"], r["where"]),
            {"calls": 0, "view": 0, "root": 0, "held": 0, "drag": 0, "ratio": 0.0,
             "scopes": set()},
        )  # fmt: skip
        for k in ("calls", "held", "drag"):
            got[k] += r[k]
        got["ratio"] = max(got["ratio"], r.get("ratio", 0.0))
        if r["root"] > got["root"]:
            got["root"], got["view"] = r["root"], r["view"]
        got["scopes"].update(r["scopes"])
    loose = []
    for (func, where), got in sorted(folded.items()):
        extra = got["root"] - got["view"]
        key = f"{RETAIN}{func}{where}"
        if not got["held"]:
            if got["root"] >= ratio * max(got["view"], 1):
                loose.append((extra, f"{func}{where}", got))
            continue
        occurred.add(key)
        if got["ratio"] < ratio:
            continue
        found[key] = (
            f"{func}{where} returns a view of {_mb(got['view'])} that alone keeps a "
            f"{_mb(got['root'])} buffer alive, {got['ratio']:.0f}x the views of it "
            "returned: nothing else held the buffer at "
            f"{got['held']} checks in {len(got['scopes'])} tests ({got['calls']} returns). "
            "Copy the part kept (.copy()) so the rest can be freed, or return the indices "
            f"[{key}]"
        )
    return loose


def _broadcast(where, got):
    """`(key, message)` when a returned array is a materialized broadcast: along some axis
    every slice equals the first at each of at least `BROADCAST_CALLS` returns that had the
    axis longer than one, and not along every axis (that is a constant: a notice). Else
    `(None, None)`."""
    axes = got.get("axes", {})
    held = sorted(
        int(a) for a, (seen, same) in axes.items()
        if BROADCAST_CALLS <= seen == same
    )  # fmt: skip
    if not held or len(held) == len(axes):
        return None, None
    names = ",".join(map(str, held))
    key = f"{BROADCAST}{where} -> axis {names}"
    calls = min(axes[str(a)][0] for a in held)
    return key, (
        f"{where} returns arrays whose every slice along axis {names} is equal, in each "
        f"of {calls} returns in {len(got['scopes'])} tests (up to {_mb(got['bytes'])}): "
        "keep one slice and np.broadcast_to it, or let the consumer broadcast "
        f"[{key}]"
    )


def _notices(unproved, twice, min_bytes, constant=(), loose=(), ratio=RETAIN_RATIO):
    lines = []
    if loose:
        lines.append(
            f"{len(loose)} functions returned views of a buffer at least "
            f"{ratio:g}x their size that something else still held at every "
            "check (the largest first):"
        )
        lines += [
            f"  {where}: {_mb(got['view'])} of {_mb(got['root'])}, {got['calls']} returns"
            for _, where, got in sorted(loose, key=lambda t: (-t[0], t[1]))[:NOTICE]
        ]
    if constant:
        lines.append(
            f"{len(constant)} functions returned only constant arrays (a scalar, or a "
            "buffer the caller fills?):"
        )
        lines += [
            f"  {where}: {got['calls']} calls in {len(got['scopes'])} tests, up to "
            f"{_mb(b)}"
            for b, where, got in sorted(constant, key=lambda t: (-t[0], t[1]))[:NOTICE]
        ]
    if unproved:
        lines.append(
            f"{len(unproved)} narrowings left out: exact in every traced call, but the "
            "width may be the tests' (the largest first):"
        )
        lines += [
            f"  {where} {change}: {why_not} ({_mb(saved)})"
            for saved, where, change, why_not in sorted(unproved, reverse=True)[:NOTICE]
        ]
    big = sorted(
        ((g["bytes"], f, g) for f, g in twice.items() if g["bytes"] >= min_bytes),
        key=lambda t: (-t[0], t[1]),
    )
    if big:
        lines.append(
            f"{len(big)} functions returned the same values twice while both were alive: "
            "the storage side of repeated computation (see the repeat findings):"
        )
        lines += [
            f"  {f}: {g['count']} times in {len(g['scopes'])} tests, up to {_mb(b)}"
            for b, f, g in big[:NOTICE]
        ]
    return "\n".join(lines)


#: Rows a memory notice lists.
NOTICE = 10
