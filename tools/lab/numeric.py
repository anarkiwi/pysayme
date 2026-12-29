"""Builtin numeric dispatch under the lab's static binding assumptions."""

import ast

from pysayme.numeric import operands, result_kind
from pysayme.vecexpr import CASTS

_CONVERSIONS = {"builtins.int", "builtins.float", "builtins.bool", "builtins.len"}


def seeds(results, modeled):
    """Exact on normal return, irrespective of conversion hooks or exceptions."""
    literals = {
        n
        for n, (kind, _) in results.items()
        if isinstance(n, ast.Constant) and kind in CASTS
    }
    return literals | {
        call for call, (name, *_) in modeled.items() if name in _CONVERSIONS
    }


def evaluate(node, results, exact):
    args = operands(node)
    kind = result_kind(node.op, {results[n][0] for n in args})
    if not kind:
        return "dynamic", "unknown"
    return kind, "pure" if all(n in exact for n in args) else "unknown"
