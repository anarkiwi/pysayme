"""Vectorize mode: pure-Python loops over numpy arrays that numpy would do faster.

Three static steps per function (see docs/efficiency/vectorize.md):

1. *Provenance*: which local names hold ndarrays, which hold one of their elements.
2. *Legality*: a loop over an array is matched to an idiom only if its body is a pure
   expression of same-index reads (or one recognised accumulator). Translating the
   body to numpy and checking legality are the same walk (`_Vec`): anything it cannot
   translate raises `_Opaque` and the loop stays silent.
3. *Cost*: loops over small literal ranges and arrays are skipped.

Each `Finding` is keyed ``path:qualname -> library:callable`` like the other modes, so
the allowlist, its reasons, and its shrink-only rule apply unchanged.
"""

# pylint: disable=too-many-branches,too-many-return-statements

from __future__ import annotations

import ast
from fnmatch import fnmatch
from functools import partial

from . import callfacts, provenance, vecnest
from .controlflow import FlowScope
from .extract import import_map, parse_source
from .passes import analysis
from .vecexpr import (
    ARRAY,
    ELEM,
    LISTED,
    ARRAYISH,
    CASTS,
    COLLECTORS,
    DEMOTED,
    Finding,
    FRESH,
    GROWERS,
    LIKELY,
    PROVED,
    REDUCERS,
    REDUCE_OPS,
    SCALARS,
    SCANS,
    Src,
    _ASSIGN,
    _EXTEND,
    _Opaque,
    _Vec,
    _appended,
    _array,
    _assigned_name,
    _call,
    _len,
    _names,
    _np,
    _offset,
    _own,
    _pandas_growth,
    _stores,
    _target,
    _text,
    numeric,
)


class _Scope(FlowScope):
    """Provenance and loop recognition for one function (or module body)."""

    def __init__(self, aliases, helpers, cfg, params=(), body=(), like=False):
        self.helpers, self.cfg = helpers, cfg
        self.env, self.lens, self.small, self.num = {}, {}, set(), set()
        self.roots = tuple(cfg.array_libs)
        super().__init__(aliases, params, body)
        self.like = like  # an `ArrayLike` parameter is taken to be an array
        provenance.settle(self)

    @analysis
    def findings(self, rel, qual):
        """Ordered vectorization findings after provenance has settled."""
        return tuple(_Finder(self, rel, qual).run())

    @classmethod
    def of(cls, fn, aliases, helpers, cfg, like=False):
        """The scope of def `fn`'s body, its parameters typed by their annotations;
        `like` takes an `ArrayLike` parameter to be an array, not possibly a list."""
        a = fn.args
        sc = cls(
            aliases, helpers, cfg, a.posonlyargs + a.args + a.kwonlyargs, fn.body, like
        )
        sc.parameters += tuple(p.arg for p in (a.vararg, a.kwarg) if p)
        sc.local = True
        return sc

    # -- bindings -----------------------------------------------------------------
    def counted(self, name):
        """Whether `name` only ever holds the length of an array."""
        return self.single(name) and name in self.lens

    def _is_list(self, e):
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Mult):
            return any(isinstance(side, ast.List) for side in (e.left, e.right))
        if isinstance(e, ast.Call):
            return self.res(e.func) in ("list", "sorted") or (
                isinstance(e.func, ast.Attribute) and e.func.attr == "tolist"
            )
        return isinstance(e, (ast.List, ast.ListComp))

    def _is_fresh(self, e):
        """Whether `e` makes a new list or array, sharing no memory with another."""
        if self._is_list(e):
            return True
        if isinstance(e, ast.Call):
            if any(k.arg in (None, "copy", "out") for k in e.keywords):
                return False
            full = self.res(e.func) or ""
            head, _, last = full.rpartition(".")
            return (head.split(".")[0] == "numpy" and last in FRESH) or (
                isinstance(e.func, ast.Attribute) and e.func.attr == "copy"
            )
        return (
            isinstance(e, (ast.BinOp, ast.UnaryOp, ast.Compare))
            and self.kind(e) == ARRAY
        )

    def storable(self, name):
        """Whether ``name[lo:stop] = array`` stores what ``name[i] = element`` does
        over the same positions: `name` is an array or a list."""
        node = ast.Name(name, ast.Load())
        return self.kind(node) in ARRAYISH or self.made(name, self._is_list)

    def apart(self, out, reads):
        """Whether storing into `out` cannot change what the arrays named in `reads`
        hold. An array made in this scope overlaps nothing older than it, and two
        parameters are their caller's to keep apart; a view taken here may overlap."""
        others = {
            n for n in reads - {out} if self.kind(ast.Name(n, ast.Load())) in ARRAYISH
        }
        if not others or self.made(out, self._is_fresh):
            return True
        params = {p.arg for p in self.params}
        return (
            out in params
            and self.once(out)
            and all(
                self.made(n, self._is_fresh) or (n in params and self.once(n))
                for n in others
            )
        )

    # -- names --------------------------------------------------------------------
    def kind(self, e):
        if isinstance(e, ast.Name):
            return self.env.get(e.id)
        if isinstance(e, ast.Call):
            full = self.res(e.func) or ""
            if full.split(".")[0] in self.roots:
                return None if full.rsplit(".", 1)[-1] in SCALARS else ARRAY
            if isinstance(e.func, ast.Attribute) and self.kind(e.func.value) == ARRAY:
                m = e.func.attr
                return LISTED if m == "tolist" else None if m in REDUCERS else ARRAY
            if (
                full in ("list", "sorted", "tuple")
                and len(e.args) == 1
                and self.kind(e.args[0]) in ARRAYISH
            ):
                return LISTED
            return None
        if isinstance(e, (ast.BinOp, ast.Compare)):
            parts = [e.left] + (
                [e.right] if isinstance(e, ast.BinOp) else e.comparators
            )
            ks = {self.kind(p) for p in parts}
            return ARRAY if ARRAY in ks else ELEM if ELEM in ks else None
        if isinstance(e, ast.UnaryOp):
            return None if isinstance(e.op, ast.Not) else self.kind(e.operand)
        if isinstance(e, ast.Subscript):
            if self.kind(e.value) == ARRAY:
                sl = e.slice
                masked = self.kind(sl) == ARRAY
                sliced = isinstance(sl, ast.Slice) or (
                    isinstance(sl, ast.Tuple)
                    and any(isinstance(x, ast.Slice) for x in sl.elts)
                )
                return ARRAY if masked or sliced else ELEM
            return ELEM if self.kind(e.value) == LISTED else None
        if isinstance(e, ast.Attribute):
            return (
                ARRAY
                if self.kind(e.value) == ARRAY and e.attr in ("T", "real", "imag")
                else None
            )
        if isinstance(e, ast.IfExp):
            a, b = self.kind(e.body), self.kind(e.orelse)
            return a if a == b else None
        return None

    # -- sizes --------------------------------------------------------------------
    def is_small(self, e):
        if not isinstance(e, ast.Call):
            return False
        full = self.res(e.func) or ""
        if (
            full in ("numpy.array", "numpy.asarray")
            and e.args
            and isinstance(e.args[0], (ast.List, ast.Tuple))
        ):
            return len(e.args[0].elts) < self.cfg.vectorize_min_trip
        if (
            full in ("numpy.zeros", "numpy.ones", "numpy.arange", "numpy.empty")
            and e.args
        ):
            a = e.args[-1] if full == "numpy.arange" and len(e.args) == 1 else e.args[0]
            return (
                isinstance(a, ast.Constant)
                and isinstance(a.value, int)
                and a.value < self.cfg.vectorize_min_trip
            )
        return False

    def length_of(self, e):
        """The array whose length `e` is: ``len(A)``, ``A.size``, ``A.shape[0]``."""
        if isinstance(e, ast.Call) and self.res(e.func) == "len" and len(e.args) == 1:
            return e.args[0]
        if isinstance(e, ast.Attribute) and e.attr == "size":
            return e.value
        if (
            isinstance(e, ast.Subscript)
            and isinstance(e.value, ast.Attribute)
            and e.value.attr == "shape"
        ):
            if isinstance(e.slice, ast.Constant) and e.slice.value == 0:
                return e.value.value
        return None

    def bound(self, e):
        arr = self.length_of(e)
        if arr is not None:
            return arr, 0
        if isinstance(e, ast.Name) and self.counted(e.id):
            arr = self.lens[e.id]
            if (
                isinstance(arr, ast.Name)
                and self.once(arr.id)
                and self.kind(arr) == ARRAY
                and not self.resized(arr.id)
            ):
                return arr, 0
            return None, 0
        if (
            isinstance(e, ast.BinOp)
            and isinstance(e.op, ast.Sub)
            and isinstance(e.right, ast.Constant)
        ):
            arr, off = self.bound(e.left)
            if arr is not None and isinstance(e.right.value, int):
                return arr, off + e.right.value
        return None, 0

    def resized(self, name):
        return any(
            isinstance(n, ast.Attribute)
            and n.attr == "resize"
            and isinstance(n.value, ast.Name)
            and n.value.id == name
            for n in self.nodes()
        )

    # -- loops --------------------------------------------------------------------
    def source(self, it, target, check_small=True):
        return self.source_decision(it, target, check_small)[0]

    def source_decision(self, it, target, check_small=True):
        src, reason = self._source(it, target)
        if src is None or not check_small:
            return src, reason
        arrays = list(src.elems.values()) + [root for root, _ in src.bounds]
        if any(
            isinstance(_array(a), ast.Name) and _array(a).id in self.small
            for a in arrays
        ):
            return None, "small array"
        return src, None

    def _source(self, it, target):
        if isinstance(it, ast.Call):
            full = self.res(it.func)
            args = it.args
            if full == "zip" and len(args) >= 2:
                src = self._zip(it, target)
                return src, None if src else "unsupported zip"
            if full in ("enumerate", "range") and it.keywords:
                return None, "iterator keywords"
            if (
                full == "enumerate"
                and len(args) == 1
                and self.kind(_array(args[0])) in ARRAYISH
            ):
                if (
                    isinstance(target, ast.Tuple)
                    and len(target.elts) == 2
                    and all(isinstance(t, ast.Name) for t in target.elts)
                ):
                    i, v = target.elts
                    return Src(i.id, {v.id: args[0]}, ((_array(args[0]), 0),)), None
                return None, "enumerate target"
            if full == "range" and 1 <= len(args) <= 2 and isinstance(target, ast.Name):
                lo = 0
                if len(args) == 2:
                    if not (
                        isinstance(args[0], ast.Constant)
                        and isinstance(args[0].value, int)
                    ):
                        return None, "nonconstant range start"
                    lo = args[0].value
                stop = args[-1]
                arr, hi = self.bound(stop)
                if arr is not None and self.kind(arr) in ARRAYISH:
                    return Src(target.id, {}, ((_array(arr), hi),), lo), None
                if isinstance(stop, ast.Constant) and isinstance(stop.value, int):
                    if stop.value - lo < self.cfg.vectorize_min_trip:
                        return None, "below minimum trip count"
                return Src(target.id, {}, (), lo), None
        if self.kind(_array(it)) in ARRAYISH:
            if not isinstance(target, ast.Name):
                return None, "unpacked array target"
            return Src(None, {target.id: it}), None
        return None, "no inferred array input"

    def _zip(self, it, target):
        """The `Src` of ``zip(A, B, ...)``, which stops with its shortest operand.
        Operands cut from one array (``A``, ``A[1:]``, ``A[:-1]``) bound the loop
        together, by the most any of them leaves out. ``strict=True`` raises unless
        the operands are equally long, so there nothing is cut."""
        args = it.args
        strict = False
        for k in it.keywords:
            if k.arg != "strict" or not isinstance(k.value, ast.Constant):
                return None
            strict = bool(k.value.value)
        if not (
            any(self.kind(a) == ARRAY for a in args)
            and all(self.kind(_array(a)) in ARRAYISH for a in args)
            and isinstance(target, ast.Tuple)
            and len(target.elts) == len(args)
            and all(isinstance(t, ast.Name) for t in target.elts)
        ):
            return None
        names = [t.id for t in target.elts]
        elems = dict(zip(names, args))
        if strict:
            return Src(None, elems)
        spans = [self._span(_array(a)) for a in args]
        short = {}
        for root, k, h in spans:
            key = ast.dump(root)
            short[key] = (root, max(k + h, short.get(key, (root, 0))[1]))
        starts = {name: (root, k) for name, (root, k, _) in zip(names, spans)}
        return Src(None, elems, tuple(short.values()), 0, starts)

    def _span(self, e):
        """``(A, k, h)`` when `e` is ``A[k:]``, ``A[:-h]`` or ``A[k:-h]`` of an array
        name with literal bounds, the elements `e` leaves out at each end; else
        ``(e, 0, 0)``."""
        if (
            isinstance(e, ast.Subscript)
            and isinstance(e.slice, ast.Slice)
            and e.slice.step is None
            and isinstance(e.value, ast.Name)
            and self.kind(e.value) == ARRAY
        ):
            ends = []
            for part, sign in ((e.slice.lower, 1), (e.slice.upper, -1)):
                if part is None:
                    ends.append(0)
                    continue
                if isinstance(part, ast.UnaryOp) and isinstance(part.op, ast.USub):
                    part, sign = part.operand, -sign
                if not (isinstance(part, ast.Constant) and isinstance(part.value, int)):
                    return e, 0, 0
                ends.append(sign * part.value)
            if ends[0] >= 0 and ends[1] >= 0 and (ends[1] or e.slice.upper is None):
                return e.value, ends[0], ends[1]
        return e, 0, 0


class _Finder:
    """Findings of one function body."""

    def __init__(self, scope, rel, qualname):
        self.sc, self.rel, self.qual = scope, rel, qualname
        self.out = []
        self.node = None  # the statement loop being matched

    def add(self, node, idiom, target, after, tier=PROVED, source=None):
        src = source if source is not None else _text(node)
        self.out.append(
            Finding(self.rel, node.lineno, self.qual, idiom, target, src, after, tier)
        )

    def run(self, trace=None, proved=None):
        nodes = self.sc.nodes()
        done = set()
        for n in nodes:
            if isinstance(n, ast.Call):
                self.call(n, done)
        for n in nodes:
            if isinstance(n, (ast.ListComp, ast.GeneratorExp)) and id(n) not in done:
                if isinstance(n, ast.ListComp):
                    self.comp(n, None, n, done)
        for n in self.sc.iterations():
            start = len(self.out)
            growth = self.grow(n)
            if id(n) in done:
                reason = "covered by outer loop"
            elif isinstance(n, ast.While):
                reason = "while without growth"
            else:
                f, reason = self.loop(n, done)
                if f:
                    self.add(n, *f)
            if proved is not None:
                for item in self.out[start:]:
                    if item.tier == PROVED:
                        proved[n] = item, growth
                        break
            if trace is not None:
                emitted = self.out[start:]
                trace[n] = {
                    "reason": "matched" if emitted else reason,
                    "findings": [
                        {
                            "idiom": item.idiom,
                            "target": item.target,
                            "tier": item.tier,
                            "line": item.line,
                        }
                        for item in emitted
                    ],
                }
        return self.out

    # -- calls: builtin reducers on arrays, comprehension consumers ------------------
    def call(self, n, done):
        sc = self.sc
        full = sc.res(n.func) or ""
        if len(n.args) != 1 or n.keywords:
            return
        a = n.args[0]
        if full in DEMOTED and sc.kind(a) == ARRAY:
            t = DEMOTED[full]
            meth = (
                f"{ast.unparse(a)}.{t}()"
                if t != "sort"
                else f"np.sort({ast.unparse(a)})"
            )
            self.add(n, "DEMOTE", t, meth)
        elif isinstance(a, (ast.ListComp, ast.GeneratorExp)):
            if full in ("sum", "min", "max", "any", "all", "len") or full in COLLECTORS:
                self.comp(a, full, n, done)

    def comp(self, c, consumer, whole, done):
        sc = self.sc
        if len(c.generators) != 1 or c.generators[0].is_async:
            return
        g = c.generators[0]
        src = sc.source(g.iter, g.target)
        if src is None or (not src.elems and src.base is None):
            return
        done.add(id(c))
        v = _Vec(sc, src, set())
        try:
            masks = [v.mask(t) for t in g.ifs]
            mask = None
            for m in masks:
                mask = m if mask is None else ast.BinOp(mask, ast.BitAnd(), m)
            if consumer == "len":
                if mask is None:
                    return
                self.add(
                    whole,
                    "REDUCE",
                    "count_nonzero",
                    ast.unparse(_call("count_nonzero", mask)),
                )
                return
            if mask is not None and isinstance(c.elt, ast.Name) and c.elt.id == src.idx:
                pick = _call("flatnonzero", mask)
                if src.lo:
                    pick = ast.BinOp(pick, ast.Add(), ast.Constant(src.lo))
                if consumer is None or consumer in COLLECTORS:
                    self.add(whole, "SELECT", "flatnonzero", ast.unparse(pick))
                return
            e = v.go(c.elt)
            if not v.varies(e):
                return
        except _Opaque as o:
            if o.why == "call-scalar" and any(
                sc.kind(_array(a)) == ARRAY for a in src.elems.values()
            ):
                self.add(
                    whole,
                    "MAPCALL",
                    "ufunc",
                    "a Python call per element: give the callee an array-valued form",
                    LIKELY,
                )
            return
        pick = e if mask is None else ast.Subscript(e, mask, ast.Load())
        plain = consumer in (None, "list", "tuple", "sorted")
        if consumer is None or consumer in COLLECTORS:
            idiom = "MAP" if mask is None else "SELECT"
            target = _target(e) if mask is None else "compress"
            after = ast.unparse(pick) + (
                "  # .tolist() if a list is needed" if plain else ""
            )
            elt = c.elt
            cast = (
                isinstance(elt, ast.Call)
                and sc.res(elt.func) in CASTS
                and len(elt.args) == 1
                and isinstance(elt.args[0], ast.Name)
                and elt.args[0].id in src.elems
            )
            if cast and plain and mask is None:
                self.add(
                    whole,
                    "TOLIST",
                    "ndarray.tolist",
                    f"{ast.unparse(pick)}.tolist()",
                    LIKELY,
                )
                return
            self.add(whole, idiom, target, after)
        elif consumer == "sum":
            self.add(whole, "REDUCE", *self.total(v, e, mask))
        elif consumer in ("min", "max", "any", "all"):
            self.add(whole, "REDUCE", consumer, ast.unparse(_call(consumer, pick)))

    @staticmethod
    def total(v, e, mask=None):
        """``(numpy callable, text)`` of the sum of translated `e`, where `mask`
        holds if given. A product of two arrays is a dot product, and `np.dot` when an
        operand is proved to hold no bool: of two bool arrays `np.dot` says whether
        any product holds, where the loop counts them."""
        if (
            mask is None
            and isinstance(e, ast.BinOp)
            and isinstance(e.op, ast.Mult)
            and v.varies(e.left)
            and v.varies(e.right)
        ):
            if any(numeric(v.scope, side) for side in (e.left, e.right)):
                return "dot", ast.unparse(_call("dot", e.left, e.right))
            return "dot", ast.unparse(_call("sum", e))
        pick = e if mask is None else ast.Subscript(e, mask, ast.Load())
        return "sum", ast.unparse(_call("sum", pick))

    # -- statement loops --------------------------------------------------------------
    def loop(self, node, done):
        sc = self.sc
        if node.orelse:
            return None, "loop else"
        if any(isinstance(s, ast.For) for s in node.body):
            nested = vecnest.rewrite(sc, node, done)
            if nested:
                return nested, "matched"
        src, reason = sc.source_decision(node.iter, node.target)
        if src is None:
            return None, reason
        body = [s for s in node.body if not isinstance(s, ast.Pass)]
        if (not src.elems and src.base is None) or any(
            isinstance(s, ast.For) for s in body
        ):
            return self.outer(body, done), "no outer idiom"
        v = _Vec(sc, src, _stores(body))
        self.node = node
        try:
            found = self.match(body, src, v)
        except _Opaque:
            return None, "opaque expression"
        if found is None:
            return None, "no body idiom"
        if not all(sc.dead(node, n) for n in _names(node.target)):
            return None, "live loop target"
        if v.stored and not sc.apart(v.stored, v.reads):
            return None, "possible alias"
        return found, "matched"

    def live(self, name):
        """Whether the loop being matched must leave accumulator `name` as it does."""
        return not self.sc.dead(self.node, name, exported=True)

    def outer(self, body, done):
        inner = [s for s in body if isinstance(s, ast.For)]
        if len(inner) != 1:
            return None
        f, _ = self.loop(inner[0], done)
        if not f or f[0] not in ("REDUCE", "MAP", "STENCIL"):
            return None
        rest = [s for s in body if s is not inner[0]]
        if not all(isinstance(s, (ast.Assign, ast.Expr, ast.AugAssign)) for s in rest):
            return None
        done.add(id(inner[0]))
        return (
            "OUTER",
            "einsum",
            "broadcast the outer index against the inner array; reduce along an axis",
        )

    @staticmethod
    def stored(s, idx):
        if (
            isinstance(s, ast.Assign)
            and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Subscript)
        ):
            t = s.targets[0]
            if (
                isinstance(t.value, ast.Name)
                and isinstance(t.slice, ast.Name)
                and t.slice.id == idx
            ):
                return t.value.id, s.value
        return None

    def into(self, s, src, v):
        """``(name, put, value)`` of the one-statement store `s`, where ``put(text)``
        is the statement storing every iteration's value at once: ``out.append(e)``
        extends ``out``, ``out[i] = e`` assigns the slice of `out` the loop writes,
        which `v` then refuses to read behind. None when `s` is neither."""
        ap = _appended(s)
        if ap:
            return ap[0], partial(_EXTEND, ap[0]), ap[1]
        st = self.stored(s, src.idx) if src.idx else None
        if st:
            if not self.sc.storable(st[0]):
                raise _Opaque("stores into what may not take a slice")
            v.stored = st[0]
            out = ast.Name(st[0], ast.Load())
            where = ast.Subscript(out, v.window(out), ast.Load())
            return st[0], partial(_ASSIGN, ast.unparse(where)), st[1]
        return None

    def match(self, body, src, v):
        if len(body) == 2:
            return self.scan_pair(body, src, v)
        if len(body) != 1:
            return None
        s = body[0]
        ap = self.into(s, src, v)
        if ap:
            name, put, expr = ap
            if v.stored:
                rec = self.scan_recurrence(name, put, expr, src, v)
                if rec:
                    return rec
            e = v.go(expr)
            if not v.dep:
                return None
            if len(v.offsets) > 1:
                t = (
                    "diff"
                    if isinstance(e, ast.BinOp)
                    and isinstance(e.op, ast.Sub)
                    and v.offsets == {0, 1}
                    else "convolve"
                )
                return "STENCIL", t, put(ast.unparse(e))
            return "MAP", _target(e), put(ast.unparse(e))
        if (
            isinstance(s, ast.AugAssign)
            and isinstance(s.target, ast.Name)
            and type(s.op) in REDUCE_OPS
        ):
            e = v.go(s.value)
            if not v.dep:
                return None
            op = REDUCE_OPS[type(s.op)]
            if op == "sum":
                op, text = self.total(v, e)
                return "REDUCE", op, f"{s.target.id} += {text}"
            fn = (
                _call(op, e)
                if op == "prod"
                else ast.Call(ast.Attribute(_np(op), "reduce", ast.Load()), [e], [])
            )
            after = ast.unparse(ast.AugAssign(s.target, s.op, fn))
            if isinstance(s.op, ast.BitAnd):
                # of no elements the reduction is all ones of the dtype, which for
                # bool is 1 and clears the accumulator's other bits
                after = f"if {ast.unparse(_len(e))}: {after}"
            return "REDUCE", op, after
        if isinstance(s, ast.If) and not s.orelse and len(s.body) in (1, 2):
            return self.guarded(s, src, v)
        return None

    def scan_pair(self, body, src, v):
        a, b = body
        if not (
            isinstance(a, ast.AugAssign)
            and isinstance(a.target, ast.Name)
            and type(a.op) in SCANS
        ):
            return None
        acc = a.target.id
        out = self.into(b, src, v)
        if not out or not (isinstance(out[2], ast.Name) and out[2].id == acc):
            return None
        e = v.go(a.value)
        if not v.dep:
            return None
        fn, join = SCANS[type(a.op)]
        after = out[1](f"{acc} {join} {ast.unparse(_call(fn, e))}")
        if self.live(acc):
            if out[0] in v.reads:
                raise _Opaque("the store changes what the accumulator's total reads")
            total = _call(REDUCE_OPS[type(a.op)], e)
            after += f"; {acc} {join}= {ast.unparse(total)}"
        return "SCAN", fn, after

    def scan_recurrence(self, name, put, expr, src, v):
        """``name[i] = name[i - 1] + e`` as a running sum (or product) seeded by the
        element before the first one written, stored by `put`. The seed is a slice,
        which is empty where the loop's range is."""
        if not (isinstance(expr, ast.BinOp) and type(expr.op) in SCANS):
            return None
        for prev, rest in ((expr.left, expr.right), (expr.right, expr.left)):
            if (
                isinstance(prev, ast.Subscript)
                and isinstance(prev.value, ast.Name)
                and prev.value.id == name
            ):
                if _offset(src.idx, prev.slice) == -1:
                    v.written.discard(name)
                    e = v.go(rest)
                    fn, join = SCANS[type(expr.op)]
                    seed = (
                        f"{name}[{src.lo - 1}:{src.lo}]" if src.lo else f"{name}[-1:]"
                    )
                    return "SCAN", fn, put(f"{seed} {join} {ast.unparse(_call(fn, e))}")
        return None

    def guarded(self, s, src, v):
        inner = s.body
        if len(inner) == 1:
            t = inner[0]
            ap = _appended(t)
            if ap:
                m = v.mask(s.test)
                out, expr = ap
                if isinstance(expr, ast.Name) and expr.id == src.idx:
                    pick = ast.unparse(_call("flatnonzero", m))
                    shift = f" + {src.lo}" if src.lo else ""
                    return "SELECT", "flatnonzero", _EXTEND(out, pick + shift)
                e = v.go(expr)
                if not v.varies(e):
                    raise _Opaque("appends one value, not an element")
                pick = ast.unparse(ast.Subscript(e, m, ast.Load()))
                return "SELECT", "compress", _EXTEND(out, pick)
            if (
                isinstance(t, ast.AugAssign)
                and isinstance(t.target, ast.Name)
                and isinstance(t.op, ast.Add)
            ):
                m = v.mask(s.test)
                e = v.go(t.value)
                if v.varies(e):
                    return "REDUCE", "sum", f"{t.target.id} += {self.total(v, e, m)[1]}"
                count = _call("count_nonzero", m)
                if not (isinstance(e, ast.Constant) and e.value == 1):
                    count = ast.BinOp(e, ast.Mult(), count)
                return (
                    "REDUCE",
                    "count_nonzero",
                    f"{t.target.id} += {ast.unparse(count)}",
                )
        return self.argext(s, src, v)

    def argext(self, s, src, v):
        """A running extreme, ``if x > best: best = x`` with or without ``pos = i``,
        as one test and the assignments of its last update. The loop updates when an
        element beats `best`, never on a NaN, and to the first of equal extremes
        under a strict comparison, else the last."""
        t = s.test
        if not (
            isinstance(t, ast.Compare)
            and len(t.ops) == 1
            and isinstance(t.ops[0], (ast.Gt, ast.GtE, ast.Lt, ast.LtE))
        ):
            return None
        left, right, op = t.left, t.comparators[0], t.ops[0]
        best = x = None
        if isinstance(right, ast.Name) and right.id in v.written:
            best, x = right.id, left
        elif isinstance(left, ast.Name) and left.id in v.written:
            best, x, op = (
                left.id,
                right,
                {ast.Gt: ast.Lt, ast.GtE: ast.LtE, ast.Lt: ast.Gt, ast.LtE: ast.GtE}[
                    type(op)
                ](),
            )
        if best is None:
            return None
        assigns = {}
        for a in s.body:
            name = _assigned_name(a)
            if name is None:
                return None
            assigns[name] = a.value
        if best not in assigns or ast.unparse(assigns[best]) != ast.unparse(x):
            return None
        pos = [
            n
            for n, val in assigns.items()
            if n != best and isinstance(val, ast.Name) and val.id == src.idx
        ]
        if len(assigns) != 1 + len(pos) or len(pos) > 1:
            return None
        ext = "max" if isinstance(op, (ast.Gt, ast.GtE)) else "min"
        e = v.go(x)
        if not v.varies(e):
            return None
        hit = ast.Compare(e, [op], [ast.Name(best, ast.Load())])
        sets = []
        if pos:
            where = f"int({ast.unparse(_call(f'nanarg{ext}', e))})"
            if isinstance(op, (ast.GtE, ast.LtE)):
                back = ast.Subscript(e, ast.Slice(None, None, ast.Constant(-1)))
                where = f"int({ast.unparse(_call(f'nanarg{ext}', back))})"
                where = f"{ast.unparse(_len(e))} - 1 - {where}"
            sets.append(f"{pos[0]} = {f'{src.lo} + ' if src.lo else ''}{where}")
        sets.append(f"{best} = {ast.unparse(_call(f'nan{ext}', e))}")
        return (
            "ARGEXT",
            f"arg{ext}",
            f"if {ast.unparse(_call('any', hit))}: {'; '.join(sets)}",
        )

    def grow(self, loop):
        array_loop = (
            isinstance(loop, ast.While)
            or self.sc.source(loop.iter, loop.target) is not None
            or self.sc.kind(_array(loop.iter))
            or isinstance(loop.iter, ast.Call)
            and self.sc.res(loop.iter.func) == "range"
        )
        for s in _own(loop.body):
            name = _assigned_name(s)
            if not name or not isinstance(s.value, ast.Call):
                continue
            call = s.value
            full = self.sc.res(call.func)
            if full == "pandas.concat" and _pandas_growth(call, name):
                target, op = full, ast.unparse(call.func)
            elif (
                array_loop
                and full in GROWERS
                and any(name in _names(arg) for arg in call.args)
            ):
                target, op = "concatenate", "np.concatenate"
            else:
                continue
            if not _read_elsewhere(loop, s, name):
                self.add(
                    s, "GROW", target, f"collect the pieces in a list, `{op}` once"
                )
                return call
        return None


def _read_elsewhere(loop, grow, name):
    """Does another read in the loop require the intermediate result?"""
    inside = {id(n) for n in ast.walk(grow)}
    scope = list(loop.body) + ([loop.test] if isinstance(loop, ast.While) else [])
    return any(
        isinstance(n, ast.Name)
        and n.id == name
        and isinstance(n.ctx, ast.Load)
        and id(n) not in inside
        for part in scope
        for n in ast.walk(part)
    )


def _helpers(tree):
    """Module-level one-expression functions that may be inlined, by dotted name."""
    out = {}
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and not n.decorator_list:
            body = [
                s
                for s in n.body
                if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
            ]
            a = n.args
            if (
                len(body) == 1
                and isinstance(body[0], ast.Return)
                and body[0].value is not None
            ):
                if not (a.kwonlyargs or a.vararg or a.kwarg or a.defaults):
                    out[n.name] = n
    return out


def _defs(body, prefix=""):
    """(qualname, def) of every function under `body`, methods and nested ones included."""
    for n in _own(body):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield prefix + n.name, n
            yield from _defs(n.body, f"{prefix}{n.name}.")
        elif isinstance(n, ast.ClassDef):
            yield from _defs(n.body, f"{prefix}{n.name}.")


def scopes(tree, cfg, aliases=None):
    """Yield (qualname, definition, scope) for the module and uncompiled functions."""
    aliases = import_map(tree) if aliases is None else aliases
    helpers = _helpers(tree)
    module = _Scope(aliases, helpers, cfg, (), tree.body)
    module_names = frozenset(module.binds)
    module.call_environment = callfacts.environment(tree, module)
    direct = set(tree.body)
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef):
            direct.update(cls.body)
    yield "<module>", None, module
    for qual, fn in _defs(tree.body):
        if not provenance.compiled(fn, aliases):
            scope = _Scope.of(fn, aliases, helpers, cfg)
            scope.module_bindings = module_names
            if fn in direct:
                scope.call_environment = module.call_environment
            yield qual, fn, scope


def trace_loops(scope, rel, qual, trace):
    """Run the production matcher and record loop decisions before ranking."""
    return _Finder(scope, rel, qual).run(trace)


def array_imported(aliases, cfg):
    return any(v.split(".")[0] in cfg.array_libs for v in aliases.values())


def excluded(rel, cfg):
    return any(fnmatch(rel, p) for p in cfg.vectorize_exclude)


def scan(source, rel, cfg, skipped=None):
    """Findings in one file's `source`."""
    try:
        tree = parse_source(source, rel)
    except SyntaxError:
        return []
    aliases = import_map(tree)
    imported = array_imported(aliases, cfg)
    pandas = any(v in {"pandas", "pandas.concat"} for v in aliases.values())
    if not (imported or pandas) and (skipped is None or "for" not in source):
        return []
    out = []
    for qual, _, sc in scopes(tree, cfg, aliases):
        findings = sc.findings(rel, qual) if imported or pandas else ()
        if not imported:
            findings = [f for f in findings if f.target == "pandas.concat"]
        out.extend(findings)
        if skipped is not None:
            skipped.update(
                rel
                for line in provenance.untyped_loops(sc, findings)
                if cfg.includes(rel, line)
            )
    return out


def read_sources(files, cfg):
    """(rel, text) of every readable file of `files` that `cfg.vectorize_exclude` keeps."""
    for path, rel, _ in files:
        if excluded(rel, cfg):
            continue
        try:
            yield rel, path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue


def find(files, cfg, skipped=None):
    """Findings of every (path, rel, _) in `files`, deduplicated by allowlist key and
    filtered to `cfg.vectorize_confidence`."""
    out = {}
    for rel, text in read_sources(files, cfg):
        for f in scan(text, rel, cfg, skipped):
            if f.tier == LIKELY and cfg.vectorize_confidence != LIKELY:
                continue
            if cfg.includes(rel, f.line):
                out.setdefault(f.key(), f)
    return out
