"""Operand dependencies and result kinds for builtin numeric operators."""

import ast

from .vecexpr import CASTS

_INTEGERS = {"bool", "int"}


def operands(node):
    if isinstance(node, ast.BinOp):
        return node.left, node.right
    if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, (ast.UAdd, ast.USub, ast.Invert)
    ):
        return (node.operand,)
    return ()


def result_kind(op, kinds):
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
