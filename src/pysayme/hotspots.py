"""Direct cProfile edges and evidence for advice beyond loops."""

import ast
import math
import os
import pstats
import shlex
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

from . import churn
from .vecexpr import _assigned_name, _own, _text


class Advice(NamedTuple):
    """One place worth refactoring."""

    path: str
    line: int
    qualname: str
    kind: str
    score: float
    why: str
    action: str
    source: str

    def __str__(self):
        return (
            f"{self.score:5.1f}  {self.kind:<13} {self.path}:{self.line} {self.qualname}\n"
            f"          {self.why}\n          -> {self.action}\n          `{self.source}`"
        )


class Profile:
    """Index cProfile records by definition and outgoing caller edge."""

    def __init__(self, path):
        stats = pstats.Stats(str(path)).stats  # pylint: disable=no-member
        self.rows = []
        self._names = defaultdict(list)
        self._out = defaultdict(dict)
        self.volumes = {}
        self.sources = {}
        self.included = set()
        for key, (_, calls, own, total, callers) in stats.items():
            row = (*key, total, own, calls)
            self.rows.append(row)
            self._names[key[2]].append(row)
            for caller, detail in callers.items():
                if isinstance(detail, tuple):
                    self._out[caller][key] = (detail[0], detail[3])

    def _matches(self, rel, name, lo, hi):
        rows = self._names.get(name, ()) if hasattr(self, "_names") else self.rows
        for row in rows:
            path, line, label = row[:3]
            if (
                label == name
                and lo <= line <= hi
                and (path == rel or path.endswith("/" + rel))
            ):
                yield row

    def find(self, rel, name, lo, hi):
        """Cumulative seconds, own seconds and calls, or None for unseen code."""
        hits = [row[3:] for row in self._matches(rel, name, lo, hi)]
        return tuple(map(sum, zip(*hits))) if hits else None

    def edges(self, rel, name, lo, hi):
        """Calls and inclusive seconds charged to this caller by each direct callee."""
        result = {}
        for row in self._matches(rel, name, lo, hi):
            for key, (count, seconds) in (
                getattr(self, "_out", {}).get(row[:3], {}).items()
            ):
                n, t = result.get(key, (0, 0))
                result[key] = (n + count, t + seconds)
        return result

    def include(self, root, files, cfg):
        """Include only profiled Python files under an explicitly requested dependency."""
        root = Path(root).resolve()
        seen = {path.resolve() for path, _, _ in files}
        paths = {cfg.base / row[0] for row in self.rows if row[0].endswith(".py")}
        matched = False
        for path in sorted(paths):
            if not path.is_relative_to(root) or not path.resolve().is_relative_to(root):
                continue
            if path.is_file():
                matched = True
                if path not in seen:
                    files.append((path, os.path.relpath(path, cfg.base), ""))
        if not matched:
            raise ValueError(f"no profiled Python sources under {root}")
        self.included.add(root)

    def allocations(self, path):
        """Join inclusive heap volume by the project's qualified function key."""
        totals = Counter()
        within = defaultdict(Counter)
        for row in churn.read_records(path):
            if row.get("kind") == "volume":
                totals[row["func"]] += row["inclusive"]
            elif row.get("kind") == "site" and row.get("func") and row.get("within"):
                source = row["within"].rpartition(":")[0]
                within[row["func"]][source] += row["volume"]
        if not totals:
            raise ValueError("no Memray volume records")
        self.volumes = {}
        self.sources = {}
        for func, size in totals.items():
            key = func.replace(".<locals>.", ".")
            self.volumes[key] = size
            for source, amount in within[func].most_common(1):
                if source and 2 * amount > size:
                    self.sources[key] = (source, amount)


def _edge_counts(scope, edges):
    """Map the root read of an unambiguous direct call to its observed call count."""
    counts, sites = defaultdict(list), defaultdict(list)
    for (_, _, name), (calls, _) in edges.items():
        if name.startswith("<method '"):
            name = name.split("'")[1]
        elif name.startswith("<built-in "):
            name = name.rstrip(">").split()[-1].split(".")[-1]
        counts[name].append(calls)
    direct = {n.func for n in scope.nodes() if isinstance(n, ast.Call)}
    for node in scope.nodes():
        if not isinstance(node, (ast.Name, ast.Attribute)) or not isinstance(
            node.ctx, ast.Load
        ):
            continue
        name = (
            node.attr
            if isinstance(node, ast.Attribute)
            else scope.res(node).split(".")[-1]
        )
        if name in counts:
            root = node
            while isinstance(root, ast.Attribute):
                root = root.value
            sites[name].append(
                root if node in direct and isinstance(root, ast.Name) else None
            )
    return {
        roots[0]: counts[name][0]
        for name, roots in sites.items()
        if len(roots) == len(counts[name]) == 1 and roots[0] is not None
    }


def profile_trips(scope, edges, calls):
    """Mean iterations per invocation from calls dominating every loop backedge."""
    if not edges or not calls or not scope.iterations():
        return {}
    graph = scope.graph()
    if not graph.complete:
        return {}
    counts = _edge_counts(scope, edges)
    if not counts:
        return {}
    nested = {
        b
        for loop in graph.loops.values()
        if loop.parent and not graph.loops[loop.parent].parent
        for b in loop.blocks
    }
    flow = scope.flow()
    trips = {}
    for node, loop in graph.loops.items():
        if loop.parent or (calls > 1 and not flow.dominates(loop.header, graph.exit)):
            continue
        body = graph.starts[node.body[0]]
        ends = [*loop.backedges, *(b for b, _ in loop.exits if flow.dominates(body, b))]
        observed = {
            counts[graph.blocks[b].node]
            for b in loop.blocks
            if b not in nested
            and graph.blocks[b].node in counts
            and flow.dominates(body, b)
            and all(flow.dominates(b, end) for end in ends)
        }
        if len(observed) == 1:
            total = observed.pop()
            trips[node] = total / calls if total % calls else total // calls
    return trips


def _dependency(source, roots):
    """Group installed packages by import root and other sources by file."""
    for directory in ("site-packages", "dist-packages"):
        if directory in source.parts:
            package = Path(*source.parts[: source.parts.index(directory) + 2])
            if any(
                directory in root.parts and source.is_relative_to(root)
                for root in roots
            ):
                return None
            return package
    return None if any(source.is_relative_to(root) for root in roots) else source


def _limited(index):
    """An axis selected by index, finite window or subsampling."""
    if isinstance(index, ast.Tuple):
        return any(_limited(i) for i in index.elts)
    if isinstance(index, ast.Constant):
        return isinstance(index.value, int) and not isinstance(index.value, bool)
    if not isinstance(index, ast.Slice):
        return False
    if isinstance(index.step, ast.Constant) and isinstance(index.step.value, int):
        if index.step.value > 1:
            return True
    if isinstance(index.upper, ast.Subscript) and _metadata(index.upper.value):
        return False
    return isinstance(index.upper, ast.Constant) or (
        index.lower is not None
        and index.upper is not None
        and not isinstance(index.upper, ast.UnaryOp)
    )


def _metadata(parent):
    return (
        isinstance(parent, ast.Attribute)
        and isinstance(parent.ctx, ast.Load)
        and parent.attr in {"shape", "ndim", "size", "dtype", "strides", "nbytes"}
    )


def _windows(fn, scope):
    """Match one call site to a sole sliced use, directly or via a local."""
    parents = {
        child: node for node in ast.walk(fn) for child in ast.iter_child_nodes(node)
    }
    names = defaultdict(list)
    for node, parent in parents.items():
        if isinstance(node, ast.Name) and not _metadata(parent):
            names[node.id].append(node)
    calls = defaultdict(list)
    for node in _own(fn.body):
        if isinstance(node, ast.Call):
            full = scope.res(node.func) or ast.unparse(node.func)
            calls[full.split(".")[-1]].append(node)
    for name, sites in calls.items():
        if len(sites) != 1:
            continue
        call = sites[0]
        parent = parents[call]
        value = call
        if local := _assigned_name(parent):
            uses = names[local]
            if len(uses) != 2 or not scope.single(local):
                continue
            value = uses[1] if uses[0] is parent.targets[0] else uses[0]
            if value.lineno < parent.lineno:
                continue
            parent = parents[value]
        if (
            isinstance(parent, ast.Subscript)
            and parent.value is value
            and isinstance(parent.ctx, ast.Load)
            and _limited(parent.slice)
        ):
            yield name, call, parent


class Evidence:  # pylint: disable=too-few-public-methods
    """Profile time attributable to direct dependencies of one project function."""

    def __init__(self, rel, qual, measured, edges, cfg):
        self.rel, self.qual = rel, qual
        self.total, _, self.calls = measured
        self.external = defaultdict(list)
        self.deps = Counter()
        self.masked = 0.0
        roots = [cfg.base / root for root in cfg.roots]
        for (path, _, name), (_, seconds) in edges.items():
            dep = _dependency(cfg.base / path, roots) if path.endswith(".py") else None
            if dep and seconds:
                self.external[name].append((dep, seconds))
                self.deps[dep] += seconds
                if "/numpy/ma/" in "/" + path or (
                    "numpy" in Path(path).parts and name.startswith("nan")
                ):
                    self.masked += seconds

    def _item(self, node, kind, seconds, why, action):
        score = round(10 * math.log10(1 + seconds * 1000), 1)
        why = (
            f"measured {seconds:.3g}s in {why} of {self.total:.3g}s cumulative "
            f"over {self.calls} calls"
        )
        return Advice(
            self.rel,
            node.lineno,
            self.qual,
            kind,
            score,
            why,
            action,
            (
                f"def {node.name}(...)"
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                else _text(node)
            ),
        )

    def extend(self, items, fn, scope, profile):
        """Add non-loop findings and annotate all measured advice with heap traffic."""
        for dep, seconds in self.deps.most_common(1):
            if seconds > self.total / 2 and not any(
                dep.is_relative_to(root) for root in getattr(profile, "included", ())
            ):
                items.append(
                    self._item(
                        fn,
                        "DEPENDENCY",
                        seconds,
                        dep.name,
                        f"rerun with --include-dependency {shlex.quote(str(dep))}",
                    )
                )
        if self.masked > self.total / 2:
            items.append(
                self._item(
                    fn,
                    "MASKED_ARRAY",
                    self.masked,
                    "NumPy masked-array or nan* calls",
                    "try plain arrays with one reusable validity mask and check missing values",
                )
            )
        if self.external:
            for name, call, window in _windows(fn, scope):
                if len(matches := self.external.get(name, ())) == 1:
                    dep, seconds = matches[0]
                    items.append(
                        self._item(
                            call,
                            "SLICED_RESULT",
                            seconds,
                            f"{dep.name}.{name}, only used through {_text(window)}",
                            "if equivalent, compute only the requested region for small slices",
                        )
                    )
        key = f"{self.rel}:{self.qual}"
        volume = getattr(profile, "volumes", {}).get(key)
        if volume is not None:
            if not items:
                items.append(
                    self._item(
                        fn,
                        "ALLOCATION",
                        self.total,
                        self.qual,
                        "inspect allocation sites in the Memray churn report",
                    )
                )
            detail = f"{churn.mb(volume)} allocated (inclusive)"
            if key in profile.sources:
                source, amount = profile.sources[key]
                detail += f", including {churn.mb(amount)} in {source}"
            for i, item in enumerate(items):
                items[i] = item._replace(why=f"{item.why}, {detail}")
