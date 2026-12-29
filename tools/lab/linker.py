"""Resolve static imports inside one corpus snapshot, without importing it."""

import ast
from collections import Counter
from pathlib import PurePosixPath

from pysayme.extract import _imported
from pysayme.vecexpr import _dotted

from . import library


def _module(path):
    if not path.endswith(".py"):
        return "", []
    parts = list(PurePosixPath(path.removeprefix("src/")).with_suffix("").parts)
    package = parts[-1] == "__init__"
    if package:
        parts.pop()
    return ".".join(parts), parts if package else parts[:-1]


def _bindings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.MatchAs, ast.MatchStar, ast.ExceptHandler)):
            yield node.name
        elif isinstance(node, ast.MatchMapping):
            yield node.rest
        elif isinstance(node, ast.alias):
            yield node.asname or node.name.partition(".")[0]


def _symbols(tree, parts, scopes):
    module = scopes[tree]
    blocked = Counter(_bindings(tree))
    if "*" in blocked:
        return {}, {}, blocked
    targets = {}
    imports = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            if isinstance(stmt, ast.ImportFrom) and stmt.level > len(parts):
                continue
            for name, target, _ in _imported(stmt, parts)[0]:
                if (
                    blocked[name] == 1
                    and name not in module.binds
                    and name not in module.shared
                ):
                    imports[name] = target
        elif isinstance(stmt, ast.FunctionDef) and (
            stmt in scopes
            and not stmt.decorator_list
            and module.single(stmt.name)
            and not blocked[stmt.name]
        ):
            if not any(
                isinstance(n, (ast.Yield, ast.YieldFrom)) for n in scopes[stmt].nodes()
            ):
                targets[stmt.name] = stmt
    return targets, imports, blocked


def _calls(tree, scopes):
    callers = {tree, *tree.body}
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef):
            callers.update(cls.body)
    for fn in callers.intersection(scopes):
        scope = scopes[fn]
        for call in scope.nodes():
            if not isinstance(call, ast.Call):
                continue
            name = _dotted(call.func)
            if not name:
                continue
            root, _, suffix = name.partition(".")
            if (
                root not in scope.binds
                and root not in scope.parameters
                and root not in scope.shared
            ):
                yield call, root, suffix


def _references(tree, scopes, symbols):
    targets, imports, blocked = symbols
    if "*" in blocked:
        return
    for call, root, suffix in _calls(tree, scopes):
        if root in imports:
            yield call, imports[root] + ("." + suffix if suffix else "")
        elif not suffix:
            if root in targets:
                yield call, targets[root]
            elif (
                not blocked[root]
                and root not in scopes[tree].binds
                and root not in scopes[tree].shared
            ):
                yield call, "builtins." + root


def _unpacked(call):
    return any(isinstance(a, ast.Starred) for a in call.args) or any(
        kw.arg is None for kw in call.keywords
    )


def resolve(files, scopes):
    """Separate unique function definitions from modeled library references."""
    modules = {}
    references = {}
    owners = {}
    for key, path, tree in files:
        module, parts = _module(path)
        symbols = _symbols(tree, parts, scopes)
        targets = symbols[0]
        if module:
            modules[module] = targets if module not in modules else {}
        owners.update(dict.fromkeys(targets.values(), key))
        references.update(_references(tree, scopes, symbols))
    roots = {m.partition(".")[0] for m in modules}
    edges = {}
    modeled = {}
    for call, ref in references.items():
        if isinstance(ref, ast.FunctionDef):
            if not _unpacked(call):
                edges[call] = ref
            continue
        module, _, name = ref.rpartition(".")
        if module in modules:
            if name in modules[module] and not _unpacked(call):
                edges[call] = modules[module][name]
        elif ref.partition(".")[0] not in roots:
            if summary := library.lookup(ref, call):
                modeled[call] = (ref, *summary)
    return edges, modeled, owners
