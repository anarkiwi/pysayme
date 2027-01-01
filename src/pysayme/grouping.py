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
            imports.update((0, a.name, "") for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.update((node.level, node.module or "", a.name) for a in node.names)
    return spans, imports


def _resolve(indices, name, member):
    """A from-import can name a submodule or a binding in its parent."""
    child = (*name, member)
    for index in indices:
        if member and member != "*" and child in index:
            return child, index[child]
        if name in index:
            return name, index[name]
    while len(name) > 1:
        name = name[:-1]
        for index in indices:
            if name in index:
                return name, index[name]
    return (), ()


def _module_index(files, project):
    """Index canonical paths for relative imports and dotted suffixes by project."""
    exact, global_names = defaultdict(set), defaultdict(set)
    local = defaultdict(lambda: defaultdict(set))
    parts = {}
    for path in files:
        source = PurePosixPath(path)
        own = local[project(source.parent)]
        names = source.with_suffix("").parts
        if names[-1] == "__init__":
            names = names[:-1]
        parts[path] = names
        exact[names].add(path)
        for start in range(len(names)):
            own[names[start:]].add(path)
            global_names[names[start:]].add(path)

    def resolve(path, level, module, member):
        """Yield candidate files for a module and each package it imports."""
        source = PurePosixPath(path)
        name = tuple(module.split(".")) if module else ()
        if level:
            if level >= len(source.parents):
                return
            name = (*source.parents[level - 1].parts, *name)
            indices = (exact,)
        else:
            indices = (local[project(source.parent)], global_names)
        name, targets = _resolve(indices, name, member)
        yield targets
        for depth in range(1, len(name)):
            yield {
                "/".join((*parts[target][:-depth], "__init__.py")) for target in targets
            }

    return resolve


def _importers(files, project):
    """Count importing files once, separating unresolved module choices."""
    resolve = _module_index(files, project)
    incoming, ambiguous = defaultdict(set), defaultdict(set)
    for path, (_, imports) in files.items():
        for spec in imports:
            for targets in resolve(path, *spec):
                sink = ambiguous if len(targets) > 1 else incoming
                for target in targets:
                    if target != path and target in files:
                        sink[target].add(path)
    return incoming, ambiguous


def _hint(path, incoming, ambiguous):
    if not path:
        return ""
    definite = incoming[path]
    possible = ambiguous[path] - definite
    if not definite and not possible:
        return " (no static importers found)"
    count = trace.plural(len(definite), "importing file")
    if possible:
        count += ", " + trace.plural(len(possible), "ambiguous importing file")
    return f" ({count})"


def _projects(base):
    @lru_cache(maxsize=None)
    def project(directory):
        if directory == PurePosixPath("."):
            return "."
        if (base / directory / "pyproject.toml").is_file():
            return str(directory)
        if all(part == ".." for part in directory.parent.parts):
            return str(directory)
        return project(directory.parent)

    return project


class Groups:
    """Collect copy edges before the gate selects visible allowlist keys."""

    def __init__(self, base, threshold=1):
        self.threshold = threshold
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
        strong = {key for key in keys if self.copies[key].score >= self.threshold}
        evidence = _importers(self.files, self.project)
        if strong:
            self._report_groups(strong, evidence)
        if weak := keys - strong:
            print(f"{trace.plural(len(weak), 'weak link')} outside copy groups")
            for key in sorted(weak):
                match = self.copies[key]
                print(f"  {visible[key]}")
                print(f"    {match.project.path}{_hint(match.project.path, *evidence)}")
                if match.local and match.project.path != match.library.path:
                    print(
                        f"    {match.library.path}{_hint(match.library.path, *evidence)}"
                    )
        return {k: v for k, v in visible.items() if k not in keys}

    def _report_groups(self, keys, evidence):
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
                print(f"    {where} {name}{_hint(path, *evidence)}")
            for project, sizes in spans.items():
                if len(sizes) > 1:
                    totals[project, project] += sum(sizes) - max(sizes)
            for left, right in combinations(sorted(spans), 2):
                a, b = max(spans[left]), max(spans[right])
                totals[left, right] += min(a, b) if a and b else max(a, b)
        print("Repeated lines by project pair (estimated)")
        for (left, right), lines in totals.most_common():
            print(f"  {left} <-> {right}: {lines}")
