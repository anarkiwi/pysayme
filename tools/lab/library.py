"""Local call effects for resolved library symbols, excluding argument evaluation."""

import ast

from pysayme.vecexpr import ARRAY, CASTS, FLOATS, FRESH, INTEGRAL, MATH, OPS, UFUNCS

_BUILTINS = {
    **{name: (name, name) for name in (*CASTS, "str", "bytes")},
    **{name: ("sequence", "iter") for name in ("list", "tuple", "sorted")},
    **{name: ("bool", "iter") for name in ("all", "any")},
    **{name: ("iterator", "iter") for name in ("zip", "enumerate")},
    **{name: ("dynamic", "compare") for name in ("min", "max")},
    "sum": ("dynamic", "iter"),
    "round": ("dynamic", "round"),
    "abs": ("dynamic", "abs"),
    "dict": ("mapping", "iter"),
    "set": ("set", "iter"),
    "isinstance": ("bool", "instancecheck"),
    "len": ("int", "len"),
    "range": ("sequence", "index"),
}
_REAL = (int, float)
_MATH = {
    **dict.fromkeys(MATH.keys() - {"phase"}, "float"),
    **dict.fromkeys(INTEGRAL, "int"),
}
_MATH.update(dict.fromkeys(("isclose", "isfinite", "isinf", "isnan"), "bool"))
_ARRAYS = FRESH | {"asarray", "stack", "concatenate", "flatnonzero"}
_NUMPY = _ARRAYS | UFUNCS | set(OPS.values()) | {"sum", "mean", "median", "isfinite"}


def _constants(args, types):
    return all(isinstance(a, ast.Constant) and isinstance(a.value, types) for a in args)


def _shape(node):
    dims = node.elts if isinstance(node, (ast.Tuple, ast.List)) else (node,)
    return _constants(dims, int)


def _builtin(name, args):
    if (
        name == "len"
        and len(args) == 1
        and (
            isinstance(args[0], (ast.Tuple, ast.List, ast.Dict, ast.Set))
            or _constants(args, (bytes, str))
        )
    ):
        return "read"
    if name == "range" and 1 <= len(args) <= 3 and _constants(args, int):
        return "allocate"
    if name in {"list", "tuple", "dict", "set"} and not args:
        return "allocate"
    if (
        name in (*CASTS, "str", "bytes")
        and len(args) <= 1
        and all(isinstance(a, ast.Constant) for a in args)
    ):
        return "allocate" if name == "bytes" else "pure"
    return "unknown"


def _array_kind(symbol, call):
    if symbol not in _ARRAYS or any(kw.arg in {"like", None} for kw in call.keywords):
        return "dynamic"
    if symbol == "linspace":
        if any(isinstance(arg, ast.Starred) for arg in call.args):
            return "dynamic"
        step = next((kw.value for kw in call.keywords if kw.arg == "retstep"), None)
        if len(call.args) > 4:
            step = call.args[4]
        if step is not None:
            if not isinstance(step, ast.Constant):
                return "dynamic"
            return "sequence" if step.value else ARRAY
    return ARRAY


def lookup(name: str, call: ast.Call) -> tuple[str, str, tuple[str, ...]] | None:
    """Keep protocol dispatch explicit unless argument syntax rules it out."""
    module, _, symbol = name.rpartition(".")
    args = call.args
    plain = not call.keywords and not any(isinstance(a, ast.Starred) for a in args)
    effect = "unknown"
    if module == "builtins" and symbol in _BUILTINS:
        kind, protocol = _BUILTINS[symbol]
        if plain:
            effect = _builtin(symbol, args)
    elif module == "math" and symbol in _MATH:
        kind, protocol = _MATH[symbol], "number"
        if plain and args and _constants(args, _REAL):
            effect = "pure"
    elif module == "numpy" and symbol in _NUMPY:
        kind, protocol = _array_kind(symbol, call), "array"
        if plain and symbol in FLOATS and len(args) == 1 and _shape(args[0]):
            effect = "allocate"
        if (
            plain
            and symbol == "arange"
            and 1 <= len(args) <= 3
            and _constants(args, _REAL)
        ):
            effect = "allocate"
    else:
        return None
    return kind, effect, (f"protocol.{protocol}",) if effect == "unknown" else ()
