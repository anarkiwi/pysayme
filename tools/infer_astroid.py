"""Infer values from snapshot sources with Astroid's process-local module cache."""

from pathlib import PurePosixPath

import astroid
from tqdm import tqdm

_TYPES = {
    "builtins.int": "int",
    "builtins.float": "float",
    "builtins.bool": "bool",
    "numpy.ndarray": "array",
    ".ndarray": "array",
}


def _kind(node):
    """Require agreement across every inferred value, including unknown branches."""
    types = set()
    try:
        for value in node.infer():
            if value is astroid.Uninferable or not hasattr(value, "pytype"):
                return "unknown"
            types.add(value.pytype())
    except astroid.AstroidError:
        return "unknown"
    if not types or "Unknown" in types:
        return "unknown"
    if len(types) > 1:
        return "ambiguous"
    return _TYPES.get(types.pop(), "other")


def _module(path):
    stem = PurePosixPath(path.removeprefix("src/")).with_suffix("")
    if stem.name == "__init__":
        stem = stem.parent
    return ".".join(stem.parts)


def infer(root, queries):
    """Read snapshot packages as source without adding them to Python's import path."""
    manager = astroid.MANAGER
    manager.clear_cache()
    result = {(path, *pos): "unknown" for path, locs in queries.items() for pos in locs}
    try:
        for path in tqdm(queries, desc="Astroid build", unit="file"):
            name = _module(path)
            manager.astroid_cache[name] = manager.ast_from_file(
                str(root / path), name, fallback=False
            )
        for path, positions in tqdm(queries.items(), desc="Astroid infer", unit="file"):
            if not positions:
                continue
            tree = manager.astroid_cache[_module(path)]
            for node in tree.nodes_of_class(astroid.nodes.Name):
                pos = node.lineno, node.col_offset
                if pos in positions:
                    result[path, *pos] = _kind(node)
        return result
    finally:
        manager.clear_cache()
