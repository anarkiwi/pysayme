"""Local call effects for resolved library symbols, excluding argument evaluation."""

import ast

from .vecexpr import CASTS, INTEGRAL, MATH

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
_MATH = {
    **dict.fromkeys(MATH.keys() - {"phase"}, "float"),
    **dict.fromkeys(INTEGRAL, "int"),
}
_MATH.update(dict.fromkeys(("isclose", "isfinite", "isinf", "isnan"), "bool"))


def constants(args, types):
    return all(isinstance(a, ast.Constant) and isinstance(a.value, types) for a in args)


def positional(call):
    """All argument positions are statically known."""
    return not call.keywords and not any(isinstance(a, ast.Starred) for a in call.args)


def _builtin(name, args):
    if (
        name == "len"
        and len(args) == 1
        and (
            isinstance(args[0], (ast.Tuple, ast.List, ast.Dict, ast.Set))
            or constants(args, (bytes, str))
        )
    ):
        return "read"
    if name == "range" and 1 <= len(args) <= 3 and constants(args, int):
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


def lookup(name: str, call: ast.Call) -> tuple[str, str, tuple[str, ...]] | None:
    """Keep protocol dispatch explicit unless argument syntax rules it out."""
    module, _, symbol = name.rpartition(".")
    args = call.args
    effect = "unknown"
    if module == "builtins" and symbol in _BUILTINS:
        kind, protocol = _BUILTINS[symbol]
        if positional(call):
            effect = _builtin(symbol, args)
    elif module == "math" and symbol in _MATH:
        kind, protocol = _MATH[symbol], "number"
        if positional(call) and args and constants(args, (int, float)):
            effect = "pure"
    else:
        return None
    return kind, effect, (f"protocol.{protocol}",) if effect == "unknown" else ()
