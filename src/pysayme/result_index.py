"""Resolve one direct call to a project crop or reduction helper."""

import ast

from . import grouping, hotspots, vectorize
from .extract import parse_source


class ResultIndex:
    """Share direct-use summaries across callers without transitively inlining."""

    def __init__(self, parsed, cfg):
        self.cfg = cfg
        self.sources = {path: text for text, path in parsed}
        self.resolve = grouping._module_index(  # pylint: disable=protected-access
            self.sources, grouping._projects(cfg.base)
        )
        self.summaries = {}

    def helpers(self, path, tree, scopes):
        """Index local summaries and resolve imported uses on demand."""
        return Helpers(self, path, tree, scopes)

    def local(self, path, scopes=None):
        """Summarize each scanned module once, including forward imports."""
        if path not in self.summaries:
            if scopes is None:
                try:
                    tree = parse_source(self.sources[path], path)
                except SyntaxError:
                    return {}
                scopes = tuple(vectorize.scopes(tree, self.cfg))
            self.summaries[path] = hotspots.result_helpers(scopes)
        return self.summaries[path]


class Helpers(dict):
    """Resolve only calls that consume a profiled result."""

    def __init__(self, index, path, tree, scopes):
        super().__init__(index.local(path, scopes))
        self.index, self.path = index, path
        self.imports, self.sources = {}, {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    target = ".".join(filter(None, (node.module, alias.name)))
                    self.imports[alias.asname or alias.name] = node.level, target
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.imports[alias.asname or root] = 0, (
                        alias.name if alias.asname else root
                    )

    def __missing__(self, key):
        head, dot, tail = key.partition(".")
        if head in self.imports:
            level, target = self.imports[head]
            module, _, name = (target + dot + tail).rpartition(".")
            paths = next(self.index.resolve(self.path, level, module, ""), ())
            if len(paths) == 1:
                source = next(iter(paths))
                if summary := self.index.local(source).get(name):
                    self.sources.update(dict.fromkeys(summary.values(), source))
                    self[key] = summary
                    return summary
        self[key] = {}
        return self[key]
