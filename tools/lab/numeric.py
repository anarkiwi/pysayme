"""Builtin numeric dispatch under the lab's static binding assumptions."""

import ast

from pysayme.vecexpr import CASTS

_INTEGERS = {"bool", "int"}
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


def operands(node):
    if isinstance(node, ast.BinOp):
        return node.left, node.right
    if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, (ast.UAdd, ast.USub, ast.Invert)
    ):
        return (node.operand,)
    return ()


def _kind(op, kinds):
    if not kinds.issubset(CASTS):
        return None
    if isinstance(op, (ast.BitAnd, ast.BitOr, ast.BitXor)) and kinds == {"bool"}:
        return "bool"
    if isinstance(
        op, (ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift, ast.Invert)
    ):
        return "int" if kinds <= _INTEGERS else None
    if isinstance(op, (ast.FloorDiv, ast.Mod)):
        if "complex" in kinds:
            return None
    elif not isinstance(op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.UAdd, ast.USub)):
        return None
    real = "float" if "float" in kinds or isinstance(op, ast.Div) else "int"
    return "complex" if "complex" in kinds else real


def evaluate(node, results, exact):
    args = operands(node)
    kind = _kind(node.op, {results[n][0] for n in args})
    if not kind:
        return "dynamic", "unknown"
    return kind, "pure" if all(n in exact for n in args) else "unknown"
