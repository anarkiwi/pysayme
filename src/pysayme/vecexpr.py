"""Expression translation for vectorize mode: provenance kinds, constants, and `_Vec`,
which turns a loop-body expression into a numpy one or raises `_Opaque`."""

# pylint: disable=too-many-branches,too-many-return-statements

from __future__ import annotations

import ast
from collections import deque
from functools import partial
from typing import NamedTuple

from .extract import SCOPES, parse_source

ARRAY, ELEM, LISTED = "array", "elem", "listed"
ARRAYISH = (ARRAY, LISTED)
PROVED, LIKELY = "proved", "likely"
NUMBA = frozenset(("jit", "njit", "vectorize", "guvectorize", "stencil", "cfunc"))
SCALARS = frozenset(
    """sum prod mean std var max min amax amin argmax argmin dot vdot inner any all
    count_nonzero median norm size ndim shape float16 float32 float64 int8 int16 int32
    int64 uint8 uint16 uint32 uint64 complex64 complex128 bool_ isscalar item
    result_type issubdtype dtype finfo iinfo ptp trace cumulative_sum""".split()
)
REDUCERS = frozenset(
    """sum prod mean std var max min argmax argmin any all item ptp trace tolist dot
    tobytes nonzero""".split()
)
MATH = {
    "sin": "sin", "cos": "cos", "tan": "tan", "asin": "arcsin", "acos": "arccos",
    "atan": "arctan", "atan2": "arctan2", "sinh": "sinh", "cosh": "cosh",
    "tanh": "tanh", "exp": "exp", "log": "log", "log10": "log10", "log2": "log2",
    "sqrt": "sqrt", "hypot": "hypot", "floor": "floor", "ceil": "ceil",
    "fabs": "abs", "pow": "float_power", "degrees": "degrees", "radians": "radians",
    "copysign": "copysign", "fmod": "fmod", "trunc": "trunc", "phase": "angle",
}  # fmt: skip
UFUNCS = frozenset(MATH.values()) | frozenset(
    """abs absolute angle conj conjugate real imag sign maximum minimum where clip
    square cbrt remainder floor_divide arcsinh arccosh arctanh expm1 log1p""".split()
)
#: `math` functions of two arguments; every other one translated takes one.
BINARY = frozenset(("atan2", "hypot", "pow", "copysign", "fmod"))
#: `math` functions that return an int.
INTEGRAL = frozenset(("floor", "ceil", "trunc"))
CONSTANTS = frozenset(("pi", "e", "tau", "inf", "nan"))
OPS = {
    ast.Add: "add", ast.Sub: "subtract", ast.Mult: "multiply", ast.Div: "divide",
    ast.FloorDiv: "floor_divide", ast.Mod: "remainder", ast.Pow: "power",
    ast.LShift: "left_shift", ast.RShift: "right_shift", ast.BitAnd: "bitwise_and",
    ast.BitOr: "bitwise_or", ast.BitXor: "bitwise_xor",
    ast.USub: "negative", ast.Invert: "invert", ast.Not: "logical_not",
    ast.Gt: "greater", ast.GtE: "greater_equal", ast.Lt: "less",
    ast.LtE: "less_equal", ast.Eq: "equal", ast.NotEq: "not_equal",
}  # fmt: skip
GROWERS = frozenset(
    ("numpy.append", "numpy.concatenate", "numpy.vstack", "numpy.hstack")
)
DEMOTED = {
    "sum": "sum", "max": "max", "min": "min", "sorted": "sort", "any": "any",
    "all": "all",
}  # fmt: skip
REDUCE_OPS = {
    ast.Add: "sum", ast.Mult: "prod", ast.BitOr: "bitwise_or",
    ast.BitXor: "bitwise_xor", ast.BitAnd: "bitwise_and",
}  # fmt: skip
#: numpy callables that return an array sharing no memory with their arguments.
FRESH = frozenset(
    """zeros ones empty full zeros_like ones_like empty_like full_like arange linspace
    copy array""".split()
)
#: Builtins that cast one value.
CASTS = ("int", "float", "complex", "bool")
#: The casts, and numpy's scalar types, that no bool is an instance of.
NUMBERS = ("int", "float", "complex")
NUMERIC = frozenset(
    """float16 float32 float64 int8 int16 int32 int64 uint8 uint16 uint32 uint64
    complex64 complex128 number integer signedinteger unsignedinteger inexact floating
    complexfloating""".split()
)
#: numpy callables that make an array of floats unless given a dtype, and those whose
#: second positional argument is the dtype.
FLOATS = frozenset(("zeros", "ones", "empty"))
TYPED = FLOATS | frozenset(("asarray", "array"))
#: Consumers of a comprehension that keep each element, in order.
COLLECTORS = ("numpy.array", "numpy.asarray", "list", "tuple", "sorted")
#: The prefix scan of each running accumulation, and its operator's text.
SCANS = {ast.Add: ("cumsum", "+"), ast.Mult: ("cumprod", "*")}
#: The statements appending every element of an array expression to a list, and
#: assigning one to a target, as text.
_EXTEND = "{}.extend({})".format
_ASSIGN = "{} = {}".format
EXCLUDE = ("tests/*", "*/tests/*", "test_*.py", "*/test_*.py", "conftest.py")


class _Opaque(Exception):
    """The loop body cannot be proved vectorizable."""

    def __init__(self, why=""):
        super().__init__(why)
        self.why = why


class Finding(NamedTuple):
    """One loop with an array or dataframe rewrite."""

    path: str
    line: int
    qualname: str
    idiom: str
    target: str
    source: str  # the offending code, one line
    after: str
    tier: str = PROVED

    @property
    def qualified_target(self):
        return self.target if self.target == "pandas.concat" else f"numpy.{self.target}"

    def key(self):
        return f"{self.path}:{self.qualname} -> {self.qualified_target.replace('.', ':', 1)}"

    def __str__(self):
        return (
            f"{self.path}:{self.line} {self.qualname} {self.idiom}: "
            f"`{self.source}` -> `{self.after}` ({self.qualified_target})"
        )


class Src(NamedTuple):
    """What a loop iterates: element variables, an index variable, bounding arrays."""

    idx: str | None
    elems: dict  # variable -> array expression it takes elements of
    #: ``(array, hi)`` pairs: the loop runs from `lo` up to the least ``len(array) - hi``
    bounds: tuple = ()
    lo: int = 0
    #: variable -> ``(array, k)``: at position ``p`` the variable is ``array[p + k]``,
    #: for the element variables that `bounds` cuts short (``zip``)
    starts: dict | None = None

    @property
    def base(self):
        """The array whose length bounds `idx`, if any."""
        return self.bounds[0][0] if self.bounds else None

    @property
    def hi(self):
        return self.bounds[0][1] if self.bounds else 0


def _dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = _dotted(node.value)
        return f"{head}.{node.attr}" if head else None
    return None


def _is_array_annotation(ann, like=True):
    """`np.ndarray`, `NDArray[...]` (optionally ``| None``), and with `like` also
    `ArrayLike`, which a list satisfies; not a list or tuple *of* arrays."""
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        try:
            ann = parse_source(ann.value, mode="eval").body
        except SyntaxError:
            return False
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        return any(_is_array_annotation(x, like) for x in (ann.left, ann.right))
    if isinstance(ann, ast.Subscript):
        ann = ann.value
    last = (_dotted(ann) or "").rsplit(".", 1)[-1]
    return last in ("ndarray", "NDArray") or (like and last == "ArrayLike")


def _annotated_dtype(ann):
    """The element type an array annotation names: ``D`` of ``NDArray[D]`` or
    ``ndarray[S, np.dtype[D]]``, optionally ``| None``; None when it names none."""
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        try:
            ann = parse_source(ann.value, mode="eval").body
        except SyntaxError:
            return None
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        sides = [
            x
            for x in (ann.left, ann.right)
            if not (isinstance(x, ast.Constant) and x.value is None)
        ]
        return _annotated_dtype(sides[0]) if len(sides) == 1 else None
    if not isinstance(ann, ast.Subscript):
        return None
    last = (_dotted(ann.value) or "").rsplit(".", 1)[-1]
    if last == "NDArray":
        return ann.slice
    if last == "ndarray" and isinstance(ann.slice, ast.Tuple):
        d = ann.slice.elts[-1]
        if len(ann.slice.elts) == 2 and isinstance(d, ast.Subscript):
            if (_dotted(d.value) or "").rsplit(".", 1)[-1] == "dtype":
                return d.slice
    return None


def _number_type(scope, node, loose=True):
    """Whether `node` names a type no bool is an instance of: a numpy scalar type, or
    with `loose`, as a dtype argument is, also ``int``, ``float`` or ``complex`` and a
    numpy type's name as a string."""
    if isinstance(node, ast.Constant):
        return loose and node.value in NUMERIC.union(NUMBERS)
    head, _, last = (scope.res(node) or "").rpartition(".")
    return (head == "numpy" and last in NUMERIC) or (
        loose and not head and last in NUMBERS
    )


def numeric(scope, e):
    """Whether `e` is proved to hold a number or an array of numbers and no bool: a
    literal number, a true division, a name ``scope.num`` holds, a cast or an array
    made with a dtype that is not bool's, or arithmetic on one of those that numpy or
    Python's numbers carry out. What is not proved may hold bools."""
    if isinstance(e, ast.Constant):
        return type(e.value) in (int, float, complex)
    if isinstance(e, ast.Name):
        return e.id in scope.num
    if isinstance(e, ast.BinOp):
        sides = (e.left, e.right)
        proved = [numeric(scope, x) for x in sides]
        return isinstance(e.op, ast.Div) or (
            any(proved)
            and (all(proved) or any(scope.kind(x) in (ARRAY, ELEM) for x in sides))
        )
    if isinstance(e, ast.UnaryOp):
        return not isinstance(e.op, ast.Not) and numeric(scope, e.operand)
    if isinstance(e, ast.Subscript):
        return numeric(scope, e.value)
    if isinstance(e, ast.Attribute):
        return e.attr in ("T", "real", "imag") and numeric(scope, e.value)
    return isinstance(e, ast.Call) and _numeric_call(scope, e)


def numbers(scope, users):
    """The names of `scope` proved to hold no bool: a parameter nothing rebinds whose
    array annotation names a number type, and a name every binding of which assigns
    what `numeric` proves."""
    typed = {
        p.arg
        for p in scope.params
        if scope.binds[p.arg] == 1
        and p.annotation is not None
        and _number_type(scope, _annotated_dtype(p.annotation), False)
    }
    made = partial(numeric, scope)
    scope.num.update(typed)
    pending = set(scope.values)
    while pending:
        name = pending.pop()
        if scope.made(name, made):
            scope.num.add(name)
            pending.update(users[name] - scope.num)


def _numeric_call(scope, e):
    f, args = e.func, e.args
    kw = {k.arg: k.value for k in e.keywords}
    if not isinstance(f, ast.Attribute) or None in kw:
        return False
    if f.attr == "astype":
        return len(args) == 1 and not kw and _number_type(scope, args[0])
    ours = _dotted(f) == f"np.{f.attr}" and "np" not in scope.al
    if not ours and scope.res(f) != f"numpy.{f.attr}":
        return False
    if "dtype" in kw or (f.attr in TYPED and len(args) == 2):
        return f.attr in TYPED and _number_type(scope, kw.get("dtype") or args[1])
    if kw or not args:
        return False
    if f.attr in FLOATS or f.attr == "arange":
        return len(args) <= (1 if f.attr in FLOATS else 3)
    return (f.attr in TYPED or f.attr in MATH.values()) and any(
        numeric(scope, a) for a in args
    )


def _np(name):
    return ast.Attribute(ast.Name("np", ast.Load()), name, ast.Load())


def _call(name, *args):
    return ast.Call(_np(name), list(args), [])


def _cast(kind, node):
    return ast.Call(kind, [node], [])


def _len(node):
    return ast.Call(ast.Name("len", ast.Load()), [node], [])


def _shifted(e, k):
    """The expression ``e + k`` for a literal int `k`, folded into a literal `e` is or
    ends with."""
    if isinstance(e, ast.Constant) and isinstance(e.value, int):
        return ast.Constant(e.value + k)
    if k == 0:
        return e
    if (
        isinstance(e, ast.BinOp)
        and isinstance(e.op, (ast.Add, ast.Sub))
        and isinstance(e.right, ast.Constant)
        and isinstance(e.right.value, int)
    ):
        inner = e.right.value if isinstance(e.op, ast.Add) else -e.right.value
        return _shifted(e.left, inner + k)
    return ast.BinOp(e, ast.Add() if k > 0 else ast.Sub(), ast.Constant(abs(k)))


def _counts(e, known=None):
    """Whether `e` is never negative: a literal that is not, a length (``len(A)``,
    ``A.size``, ``A.shape[k]``), a name `known` says holds one, or one of those plus
    such a literal. Anything else, a subtraction or a bare name above all, may go below
    zero."""
    if isinstance(e, ast.Constant):
        return isinstance(e.value, int) and e.value >= 0
    if isinstance(e, ast.BinOp):
        return (
            isinstance(e.op, ast.Add)
            and not isinstance(e.left, ast.Constant)
            and all(_counts(side, known) for side in (e.left, e.right))
        )
    if isinstance(e, ast.Name):
        return known is not None and known(e.id)
    if isinstance(e, ast.Call):
        return isinstance(e.func, ast.Name) and e.func.id == "len"
    if isinstance(e, ast.Subscript):
        e = e.value
        return isinstance(e, ast.Attribute) and e.attr == "shape"
    return isinstance(e, ast.Attribute) and e.attr == "size"


def _stop(e, k=0, known=None):
    """``e + k`` as a slice stop. Below zero a stop would count from the end where the
    loop's range is empty, so one that may get there is clamped."""
    out = _shifted(e, k)
    if _counts(out, known):
        return out
    if isinstance(out, ast.Constant):
        raise _Opaque("range ends below zero")
    return ast.Call(ast.Name("max", ast.Load()), [out, ast.Constant(0)], [])


def _end(base, d, whole):
    """The slice stop at position ``len(base) + d`` of an array.

    `whole` says the array is `base` along that axis, so it ends at ``len(base)`` and
    the stop may be counted from its end; any other array gets the absolute stop."""
    if not whole:
        return _stop(_len(base), d)
    if d > 0:
        raise _Opaque("index past the end")
    return ast.Constant(d) if d else None


def _window(lo, stop):
    """The slice ``[lo:stop]``. A literal `lo` below zero would read from the end,
    which no slice does."""
    if isinstance(lo, ast.Constant):
        if lo.value < 0:
            raise _Opaque("index below zero wraps")
        lo = lo if lo.value else None
    return ast.Slice(lo, stop)


def _sliced(array, sl):
    """`array` cut to slice `sl`, or `array` itself when `sl` is all of it."""
    if sl.lower is None and sl.upper is None:
        return array
    return ast.Subscript(array, sl, ast.Load())


def _text(node, width=90):
    head, *rest = (ln.strip() for ln in ast.unparse(node).splitlines())
    text = " ".join([head, "; ".join(rest)]).strip()
    return text if len(text) <= width else text[: width - 3] + "..."


def _array(node):
    """The array an iterable expression stands for (`A.tolist()` is `A`)."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr == "tolist" and not node.args:
            return node.func.value
    return node


def _own(body):
    """Nodes of `body` not inside a nested function, class or lambda."""
    todo = deque(body)
    while todo:
        n = todo.popleft()
        yield n
        if not isinstance(n, SCOPES):
            todo.extend(ast.iter_child_nodes(n))


def _names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _assigned_name(stmt):
    """The name `stmt` assigns when it is ``name = value``, else None."""
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
    ):
        return stmt.targets[0].id
    return None


def _pandas_growth(call, name):
    """A concat input sequence containing the accumulator once, as a whole."""
    parts = (
        call.args[0]
        if call.args
        else next((kw.value for kw in call.keywords if kw.arg == "objs"), None)
    )
    if not isinstance(parts, (ast.List, ast.Tuple)) or len(parts.elts) < 2:
        return False
    reads = [
        node
        for node in ast.walk(call)
        if isinstance(node, ast.Name) and node.id == name
    ]
    return len(reads) == 1 and reads[0] in parts.elts


def _appended(stmt):
    """``(list, value)`` when `stmt` is ``list.append(value)``, else None."""
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        c = stmt.value
        if (
            isinstance(c.func, ast.Attribute)
            and c.func.attr == "append"
            and isinstance(c.func.value, ast.Name)
            and len(c.args) == 1
        ):
            return c.func.value.id, c.args[0]
    return None


def _stores(body):
    return {
        n.id
        for s in body
        for n in ast.walk(s)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }


def _target(e):
    """The numpy callable that names a translated expression."""
    if isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute):
        return e.func.attr
    if isinstance(e, ast.BinOp):
        return OPS.get(type(e.op), "add")
    if isinstance(e, (ast.UnaryOp,)):
        return OPS.get(type(e.op), "negative")
    if isinstance(e, ast.Compare):
        return OPS.get(type(e.ops[0]), "greater")
    return "copy"


class _Subst(ast.NodeTransformer):
    def __init__(self, mapping):
        self.mapping = mapping

    def visit_Name(self, node):  # pylint: disable=invalid-name
        return self.mapping.get(node.id, node)


def _offset(idx, sl):
    """`k` when `sl` is ``idx``, ``idx + k`` or ``idx - k`` with an int literal `k`."""
    if idx is None:
        return None
    if isinstance(sl, ast.Name) and sl.id == idx:
        return 0
    if isinstance(sl, ast.BinOp) and isinstance(sl.op, (ast.Add, ast.Sub)):
        l, r = sl.left, sl.right
        if (
            isinstance(l, ast.Name)
            and l.id == idx
            and isinstance(r, ast.Constant)
            and isinstance(r.value, int)
        ):
            return r.value if isinstance(sl.op, ast.Add) else -r.value
    return None


def _is_text(e):
    """Whether expression `e` is a str or bytes literal, or an f-string."""
    return isinstance(e, ast.JoinedStr) or (
        isinstance(e, ast.Constant) and isinstance(e.value, (str, bytes))
    )


class _Vec:
    """Translate a loop-body expression into a numpy expression, or raise _Opaque."""

    def __init__(self, scope, src, written):
        self.scope, self.src, self.written = scope, src, written
        self.offsets = set()
        self.stored = None  # array the loop stores into at the index, if any
        self.dep = False  # depends on an element or the index
        self.reads = set()  # names of the arrays the translation reads
        self._varying = set()

    def go(self, e, depth=0):
        """`e` translated; `varies` then tells whether the result is an array with an
        element per iteration."""
        before, self.dep = self.dep, False
        out = self.walk(e, depth)
        if self.dep:
            self._varying.add(id(out))
        self.dep |= before
        return out

    def varies(self, node):
        return id(node) in self._varying

    def mask(self, test):
        """`test` as a boolean array with an element per iteration."""
        m = self.go(test)
        if not self.varies(m):
            raise _Opaque("test does not depend on an element")
        if self.boolean(test):
            return m
        return ast.Compare(m, [ast.NotEq()], [ast.Constant(0)])

    def boolean(self, e):
        """Whether `e` evaluates to a bool, so that ``&``, ``|`` and a mask of its
        translation mean what ``and``, ``or`` and its truth do."""
        if isinstance(e, ast.BoolOp):
            return all(self.boolean(v) for v in e.values)
        if isinstance(e, ast.Constant):
            return isinstance(e.value, bool)
        if isinstance(e, ast.Call):
            return self.scope.res(e.func) == "bool"
        return isinstance(e, ast.Compare) or (
            isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not)
        )

    def element(self, var):
        """The array of the values element variable `var` takes."""
        src = self.src
        array = _array(src.elems[var])
        self.reads |= _names(array)
        if src.starts and var in src.starts:
            array, k = src.starts[var]
            return _sliced(self.asarray(array), self.window(array, k))
        return self.asarray(array)

    def asarray(self, node):
        if self.scope.kind(node) == ARRAY:
            return node
        return _call("asarray", node)

    def walk(self, e, depth):
        sc, src = self.scope, self.src
        if isinstance(e, ast.Constant):
            return e
        if isinstance(e, ast.Name):
            if e.id in src.elems:
                self.dep = True
                return self.element(e.id)
            if e.id == src.idx:
                if src.base is None:
                    raise _Opaque("index as value without an array")
                self.dep = True
                stop = _shifted(_len(src.base), -src.hi)
                if src.lo == 0:
                    return _call("arange", stop)
                return _call("arange", ast.Constant(src.lo), stop)
            if e.id in self.written or sc.kind(e) in (ARRAY, LISTED):
                raise _Opaque(f"{e.id} is not loop-invariant")
            return e
        if isinstance(e, ast.Subscript):
            return self.subscript(e)
        if isinstance(e, ast.BinOp) and type(e.op) in OPS:
            if any(_is_text(side) for side in (e.left, e.right)):
                raise _Opaque("an operator on text is not arithmetic")
            return ast.BinOp(self.go(e.left, depth), e.op, self.go(e.right, depth))
        if isinstance(e, ast.UnaryOp) and type(e.op) in OPS:
            inner = self.go(e.operand, depth)
            if isinstance(e.op, ast.Not):
                return _call("logical_not", inner)
            return ast.UnaryOp(e.op, inner)
        if isinstance(e, ast.Compare) and len(e.ops) == 1 and type(e.ops[0]) in OPS:
            return ast.Compare(
                self.go(e.left, depth),
                e.ops,
                [self.go(c, depth) for c in e.comparators],
            )
        if isinstance(e, ast.BoolOp):
            if not self.boolean(e):
                raise _Opaque("and/or of values that are not bools")
            op = ast.BitAnd() if isinstance(e.op, ast.And) else ast.BitOr()
            out = self.go(e.values[0], depth)
            for v in e.values[1:]:
                out = ast.BinOp(out, op, self.go(v, depth))
            return out
        if isinstance(e, ast.IfExp):
            return _call(
                "where",
                self.go(e.test, depth),
                self.go(e.body, depth),
                self.go(e.orelse, depth),
            )
        if isinstance(e, ast.Attribute):
            return self.attribute(e)
        if isinstance(e, ast.Call):
            return self.call(e, depth)
        raise _Opaque(type(e).__name__)

    def attribute(self, e):
        full = self.scope.res(e)
        if (
            full
            and full.split(".")[0] in ("math", "numpy", "cmath")
            and e.attr in CONSTANTS
        ):
            return _np(e.attr)
        if e.attr in ("real", "imag"):
            inner = self.go(e.value)
            if self.dep:
                return ast.Attribute(inner, e.attr, ast.Load())
        raise _Opaque("attribute")

    def subscript(self, e):
        sc = self.scope
        if not isinstance(e.value, ast.Name) or e.value.id in self.written:
            raise _Opaque("subscript base")
        base = e.value
        if sc.kind(base) != ARRAY:
            raise _Opaque("subscript of a non-array")
        off = self.index_offset(e.slice)
        if base.id == self.stored and (off is None or off < 0):
            raise _Opaque("reads an element an earlier iteration may have stored")
        self.reads.add(base.id)
        if off is None:
            # an index that does not involve the loop variable is a loop invariant
            if (
                self.mentions(e.slice)
                or isinstance(e.slice, ast.Slice)
                or sc.kind(e.slice) in ARRAYISH
            ):
                raise _Opaque("index")
            return e
        self.dep = True
        self.offsets.add(off)
        return _sliced(base, self.window(base, off))

    def window(self, array, off=0):
        """The slice of `array` the loop touches through position ``lo + off`` onward:
        it stops where the first bounding array does. A stop is counted from the end
        of `array` when `array` alone bounds the loop, else it is absolute."""
        src = self.src
        if not src.bounds:
            raise _Opaque("index without a bounding array")
        key, own, stops = ast.dump(array), 0, []
        for root, hi in src.bounds:
            if ast.dump(root) == key:
                own = off - hi
            else:
                stops.append(_stop(_len(root), off - hi))
        if own > 0:
            raise _Opaque("index past the end")
        if own:
            stops.append(_stop(_len(array), own) if stops else ast.Constant(own))
        stop = stops[0] if len(stops) == 1 else None
        if len(stops) > 1:
            stop = ast.Call(ast.Name("min", ast.Load()), stops, [])
        return _window(ast.Constant(src.lo + off), stop)

    def mentions(self, node):
        return bool(
            _names(node) & (self.written | set(self.src.elems) | {self.src.idx})
        )

    def index_offset(self, sl):
        return _offset(self.src.idx, sl)

    def call(self, e, depth):
        if e.keywords or any(isinstance(a, ast.Starred) for a in e.args):
            raise _Opaque("keywords")
        sc = self.scope
        full = sc.res(e.func) or ""
        head, _, last = full.rpartition(".")
        args = e.args
        if full in sc.helpers and depth < 3:
            fn = sc.helpers[full]
            names = [a.arg for a in fn.args.args]
            if len(names) != len(args):
                raise _Opaque("arity")
            sub = _Subst(dict(zip(names, args))).visit(
                ast.parse(ast.unparse(fn.body[-1].value), mode="eval").body
            )
            return self.go(sub, depth + 1)
        if head in ("math", "cmath") and last in MATH:
            return self.math(e, head, last, [self.go(a, depth) for a in args])
        if head.split(".")[0] == "numpy" and last in UFUNCS:
            return _call(last, *[self.go(a, depth) for a in args])
        if full == "abs" and len(args) == 1:
            return _call("abs", self.go(args[0], depth))
        if full in ("min", "max") and len(args) == 2:
            # the builtin keeps its first argument unless the second beats it, which
            # a NaN never does
            first, second = (self.go(a, depth) for a in args)
            beats = ast.Lt() if full == "min" else ast.Gt()
            return _call("where", ast.Compare(second, [beats], [first]), second, first)
        if full == "pow" and len(args) == 2:
            return _call("power", *[self.go(a, depth) for a in args])
        if full in CASTS and len(args) == 1:
            inner = self.go(args[0], depth)
            if self.varies(inner):
                return ast.Call(
                    ast.Attribute(inner, "astype", ast.Load()),
                    [ast.Name(full, ast.Load())],
                    [],
                )
            return ast.Call(e.func, [inner], [])
        scalar = any(
            isinstance(a, ast.Call)
            and sc.res(a.func) in CASTS
            and any(
                isinstance(n, ast.Name) and n.id in self.src.elems for n in ast.walk(a)
            )
            for a in args
        )
        raise _Opaque("call-scalar" if scalar else "call")

    def math(self, e, module, name, args):
        """The numpy call for ``module.name(*args)``, call `e`. `math` turns each
        argument into a float and `cmath` into a complex, whatever it is given, where
        a ufunc keeps a narrow dtype's precision and leaves the real line only for
        complex input, so the arguments are cast first. A ufunc's next positional
        argument is its output, so the count must be the function's own. `math`
        rounds to an int."""
        if len(args) != 1 + (name in BINARY):
            raise _Opaque("arity")
        if not any(self.varies(a) for a in args):
            return e
        kind = ast.Name("float" if module == "math" else "complex", ast.Load())
        cast = [
            (
                a
                if isinstance(a, ast.Constant)
                else _call("asarray", a, kind) if self.varies(a) else _cast(kind, a)
            )
            for a in args
        ]
        out = _call(MATH[name], *cast)
        if name in INTEGRAL:
            out = ast.Call(
                ast.Attribute(out, "astype", ast.Load()),
                [ast.Name("int", ast.Load())],
                [],
            )
        return out
