"""Connected copy groups and module import evidence from the project index."""

import ast
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import PurePosixPath

from . import sources, trace


def metadata(tree):
    """Function spans and static import targets, including imports inside functions."""
    spans, imports = {}, set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            spans[node.lineno] = node.end_lineno - node.lineno + 1
        elif isinstance(node, ast.Import):
            imports.update((0, a.name) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            prefix = node.module or ""
            if prefix:
                imports.add((node.level, prefix))
            imports.update(
                (node.level, f"{prefix}.{a.name}" if prefix else a.name)
                for a in node.names
                if a.name != "*"
            )
    return spans, imports


def _importers(files):
    modules = defaultdict(set)
    for path in files:
        parts = PurePosixPath(path).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        for start in range(len(parts)):
            modules[".".join(parts[start:])].add(path)
    importers = defaultdict(set)
    for path, (_, imports) in files.items():
        for level, name in imports:
            if level:
                parents = PurePosixPath(path).parents
                if level > len(parents):
                    continue
                name = ".".join((*parents[level - 1].parts, name))
            while name:
                for target in modules.get(name, ()):
                    if target != path:
                        importers[target].add(path)
                name = name.rpartition(".")[0]
    return importers


def _projects(base):
    @lru_cache(maxsize=None)
    def project(directory):
        if directory == PurePosixPath("."):
            return "."
        if (base / directory / "pyproject.toml").is_file():
            return str(directory)
        if len(directory.parts) == 1:
            return str(directory)
        return project(directory.parent)

    return project


class Groups:
    """Collect copy edges before the gate selects visible allowlist keys."""

    def __init__(self, base):
        self.project = _projects(base)
        self.files = {}
        self.copies = {}

    def index(self, entries, **kw):
        """Gather import evidence in the same parse that builds the shingle index."""
        funcs, consts, facts = sources.index_project(
            entries, inspect_tree=metadata, **kw
        )
        basic = []
        for (_, path, _), info in zip(entries, facts):
            basic.append(info[0] if info else None)
            if info:
                self.files[path] = info[1]
        return funcs, consts, basic

    def _location(self, func, library):
        if library:
            return (
                func.where(),
                func.qualname,
                "dependency " + func.path.split("/")[0],
                0,
                "",
            )
        project = self.project(PurePosixPath(func.path).parent)
        return (
            func.where(),
            func.qualname,
            project,
            self.files[func.path][0][func.line],
            func.path,
        )

    def _components(self, keys):
        # pylint: disable-next=import-outside-toplevel
        from scipy.cluster.hierarchy import DisjointSet

        sets = DisjointSet()
        for key in sorted(keys):
            match = self.copies[key]
            a = self._location(match.project, False)
            b = self._location(match.library, not match.local)
            sets.add(a)
            sets.add(b)
            sets.merge(a, b)
        for members in sets.subsets():
            sizes = [m[3] for m in members]
            repeated = sum(sizes) - (max(sizes) if all(sizes) else 0)
            yield repeated, sorted(members)

    def report(self, visible):
        """Print copy groups and return findings that still need individual lines."""
        keys = self.copies.keys() & visible.keys()
        if not keys:
            return visible
        incoming = _importers(self.files)
        totals = Counter()
        groups = sorted(self._components(keys), key=lambda pair: (-pair[0], pair[1]))
        print(
            f"{trace.plural(len(groups), 'copy group')} from {trace.plural(len(keys), 'pair')}"
        )
        for repeated, members in groups:
            print(f"  {repeated} repeated lines (estimated), {len(members)} locations")
            spans = defaultdict(list)
            for where, name, project, size, path in members:
                spans[project].append(size)
                hint = ""
                if path:
                    count = len(incoming[path])
                    hint = (
                        f" ({trace.plural(count, 'importing file')})"
                        if count
                        else " (no static importers found)"
                    )
                print(f"    {where} {name}{hint}")
            for project, sizes in spans.items():
                if len(sizes) > 1:
                    totals[project, project] += sum(sizes) - max(sizes)
            for left, right in combinations(sorted(spans), 2):
                a, b = max(spans[left]), max(spans[right])
                totals[left, right] += min(a, b) if a and b else max(a, b)
        print("Repeated lines by project pair (estimated)")
        for (left, right), lines in totals.most_common():
            print(f"  {left} <-> {right}: {lines}")
        return {k: v for k, v in visible.items() if k not in keys}
