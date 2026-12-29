"""Experimental NumPy effects alongside the core library rules."""

import ast

from pysayme import library
from pysayme.vecexpr import ARRAY, FLOATS, FRESH, OPS, UFUNCS

_ARRAYS = FRESH | {"asarray", "stack", "concatenate", "flatnonzero"}
_NUMPY = _ARRAYS | UFUNCS | set(OPS.values()) | {"sum", "mean", "median", "isfinite"}


def _shape(node):
    dims = node.elts if isinstance(node, (ast.Tuple, ast.List)) else (node,)
    return library.constants(dims, int)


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
    if module != "numpy" or symbol not in _NUMPY:
        return library.lookup(name, call)
    kind = _array_kind(symbol, call)
    args = call.args
    if library.positional(call):
        if symbol in FLOATS and len(args) == 1 and _shape(args[0]):
            return kind, "allocate", ()
        if (
            symbol == "arange"
            and 1 <= len(args) <= 3
            and library.constants(args, (int, float))
        ):
            return kind, "allocate", ()
    return kind, "unknown", ("protocol.array",)
