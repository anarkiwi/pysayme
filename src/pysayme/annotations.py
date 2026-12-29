"""Advisory scalar hints for reads reached only by agreeing parameter copies."""

import ast
from types import MappingProxyType

from .origins import propagate


def infer(scope):
    """Map loads to a syntactic parameter hint, never proof of runtime type."""
    hints = {
        p.arg: p.annotation.id
        for p in scope.params
        if isinstance(p.annotation, ast.Name)
        and p.annotation.id in ("int", "float", "bool")
        and p.annotation.id not in scope.al
        and p.annotation.id not in scope.module_bindings
    }
    if not hints or "*" in scope.al:
        return MappingProxyType({})
    return propagate(scope, hints)
