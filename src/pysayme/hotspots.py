"""Direct cProfile edges and evidence for advice beyond loops."""

import ast
import heapq
import math
import os
import pstats
import shlex
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

from . import churn, dataflow
from .passes import analysis
from .vecexpr import SCALARS, _assigned_name, _dotted, _text

DEFAULT_MIN_SCORE = 10.0
MIN_SLICE_SECONDS = (10 ** (DEFAULT_MIN_SCORE / 10) - 1) / 1000
_TUPLE_RESULTS = frozenset(
    "shape broadcast_shapes nonzero unravel_index histogram histogram2d histogramdd "
    "tril_indices triu_indices modf frexp lstsq eig eigh slogdet svd qr".split()
)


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

    def __init__(self, path, *others):
        profile = pstats.Stats(str(path), *map(str, others))
        self.duration = profile.total_tt
        stats = profile.stats  # pylint: disable=no-member
        self.rows = []
        self._names = defaultdict(list)
        self._out = defaultdict(dict)
        self._outside = set()
        self.volumes = {}
        self.sources = {}
        self.sites = {}
        self.included = set()
        self._included_files = set()
        self.locations = {}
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

    def bind(self, key, location):
        """Associate the pstats definition with its project path and qualified name."""
        for row in self._matches(*key):
            self.locations[row[:3]] = location

    def mark_paths(self, items, entry_points):
        """Mark missing paths in the observed graph, traversing external callees too."""
        roots = defaultdict(set)
        for location in self.locations.values():
            path, name = location
            roots[name].add(location)
            roots[f"{path}:{name}"].add(location)
        selected = set()
        for entry in entry_points:
            if not roots[entry]:
                raise ValueError(f"no profiled entry point {entry}")
            if len(roots[entry]) > 1:
                raise ValueError(
                    f"ambiguous entry point {entry}, specify PATH:QUALNAME"
                )
            selected.update(roots[entry])
        seen = {key for key, loc in self.locations.items() if loc in selected}
        pending = list(seen)
        while pending:
            for child in self._out.get(pending.pop(), ()):
                if child not in seen:
                    seen.add(child)
                    pending.append(child)
        reached = {self.locations[key] for key in seen if key in self.locations}
        self._outside = set(self.locations.values()) - reached
        return [
            (
                item
                if (item.path, item.qualname) in reached
                else item._replace(
                    why=f"no profiled path from selected entry points. {item.why}"
                )
            )
            for item in items
        ]

    def time_report(self, top, cfg):
        """Rank direct costs independently of the availability of refactoring advice."""
        costs = defaultdict(Counter)
        boundary = Counter()
        for path, line, name, _, own, _ in self.rows:
            key = path, line, name
            location = self.locations.get(key)
            if not location or name == "<module>" or not cfg.includes(*location):
                continue
            parts = costs[location]
            parts["self"] += own
            for callee, (_, seconds) in self._out.get(key, {}).items():
                if target := self.locations.get(callee):
                    if (
                        target[0] in self._included_files
                        and location[0] not in self._included_files
                    ):
                        boundary[location, target] += seconds
                    continue
                if callee[0] == "~":
                    parts[callee[2]] += seconds
                else:
                    parts[f"{Path(callee[0]).name}:{callee[2]}"] += seconds
        rows = ((parts.total(), loc) for loc, parts in costs.items())
        for rank, (seconds, loc) in enumerate(heapq.nlargest(min(top or 5, 5), rows)):
            if not rank:
                yield "Where the time goes (self + direct built-ins and unscanned calls)"
            label, amount = max(costs[loc].items(), key=lambda pair: pair[1])
            note = (
                " (no profiled path from selected entry points)"
                if loc in self._outside
                else ""
            )
            yield f"  {seconds:.3g}s  {loc[0]} {loc[1]}  (largest: {amount:.3g}s {label}){note}"

        for (caller, target), seconds in boundary.most_common(1):
            yield (
                f"  Largest included call (inclusive): {seconds:.3g}s  "
                f"{caller[0]} {caller[1]} -> {target[0]} {target[1]}"
            )

    def collapse(self, items):
        """Hide inclusive wrapper allocations only when a deeper finding is visible."""
        allocations = {(i.path, i.qualname) for i in items if i.kind == "ALLOCATION"}
        if not allocations:
            return items
        dominant = defaultdict(set)
        for row in self.rows:
            caller = self.locations.get(row[:3])
            if caller is None:
                continue
            for key, (_, time) in self._out.get(row[:3], {}).items():
                child = self.locations.get(key)
                if child and child != caller and time > row[3] / 2:
                    dominant[caller].add(child)
        parents = defaultdict(list)
        for caller, children in dominant.items():
            if len(children) == 1:
                parents[next(iter(children))].append(caller)
        visible = {(i.path, i.qualname) for i in items}
        pending = list(parents.keys() - dominant.keys())
        hidden = set()
        while pending:
            child = pending.pop()
            for caller in parents.get(child, ()):
                if child in visible or child in hidden:
                    hidden.add(caller)
                pending.append(caller)
        return [
            i
            for i in items
            if i.kind != "ALLOCATION" or (i.path, i.qualname) not in hidden
        ]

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
                    rel = os.path.relpath(path, cfg.base)
                    self._included_files.add(rel)
                    files.append((path, rel, ""))
        if not matched:
            raise ValueError(f"no profiled Python sources under {root}")
        self.included.add(root)

    def allocations(self, path):
        """Join inclusive heap volume by the project's qualified function key."""
        totals = Counter()
        within = defaultdict(Counter)
        sites = defaultdict(Counter)
        for row in churn.read_records(path):
            if row.get("kind") == "volume":
                totals[row["func"]] += row["inclusive"]
            elif row.get("kind") == "site" and row.get("func"):
                func = row["func"]
                line, dependency = row.get("line"), row.get("within")
                if line or dependency:
                    sites[func][line, dependency] += row["volume"]
                if dependency:
                    source = dependency.rpartition(":")[0]
                    within[func][source] += row["volume"]
        if not totals:
            raise ValueError("no Memray volume records")
        self.volumes = {}
        self.sources = {}
        self.sites = {}
        for func, size in totals.items():
            key = func.replace(".<locals>.", ".")
            self.volumes[key] = size
            for (line, dependency), amount in sites[func].most_common(1):
                location = " via ".join(filter(None, (line, dependency)))
                self.sites[key] = location, amount
            for source, amount in within[func].most_common(1):
                if source and 2 * amount > size:
                    self.sources[key] = (source, amount)


class _Edge(NamedTuple):
    name: str
    calls: int
    seconds: float


def _call_name(name):
    if name.startswith("<method '"):
        return name.split("'")[1]
    if name.startswith("<built-in "):
        return name.rstrip(">").split()[-1].split(".")[-1]
    return name


def _edge_counts(scope, edges):
    """Map the root read of an unambiguous direct call to its measured edge."""
    counts, sites = defaultdict(list), defaultdict(list)
    for (_, _, name), (calls, seconds) in edges.items():
        name = _call_name(name)
        counts[name].append(_Edge(name, calls, seconds))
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


def profile_loops(scope, edges, calls):
    """Mean trip counts and the costliest direct call dominating every backedge."""
    if not edges or not calls or not scope.iterations():
        return {}, {}
    counts = _edge_counts(scope, edges)
    if not counts:
        return {}, {}
    graph = scope.graph()
    if graph.complete:
        flow = scope.flow()
    else:
        if graph.unsupported - {"FunctionDef", "AsyncFunctionDef", "With"}:
            return {}, {}
        graph = scope.graph(True)
        if not graph.complete:
            return {}, {}
        flow = dataflow.analyze(graph)
    return _loop_means(graph, flow, counts, calls)


def _loop_means(graph, flow, counts, calls):
    """Divide each loop's observed total by its measured number of entries."""
    totals = {None: calls}
    ends = {None: [graph.exit]}
    claimed = set()
    timings = {}
    # Regions are registered inside out. Each call belongs to its innermost loop.
    for node, loop in graph.loops.items():
        body = graph.starts[node.body[0]]
        ends[node] = [
            *loop.backedges,
            *(b for b, _ in loop.exits if flow.dominates(body, b)),
        ]
        observed = {
            counts[graph.blocks[b].node]
            for b in loop.blocks
            if b not in claimed
            and graph.blocks[b].node in counts
            and flow.dominates(body, b)
            and all(flow.dominates(b, end) for end in ends[node])
        }
        claimed.update(loop.blocks)
        if len({edge.calls for edge in observed}) == 1:
            edge = max(observed, key=lambda e: (e.seconds, e.name))
            totals[node] = edge.calls
            if edge.calls and edge.seconds:
                timings[node] = (edge.name, edge.seconds / edge.calls)

    trips = {}
    for node, loop in graph.loops.items():
        entries = totals.get(loop.parent)
        if node not in totals or not entries:
            continue
        if entries > 1 and not all(
            flow.dominates(loop.header, end) for end in ends[loop.parent]
        ):
            continue
        total = totals[node]
        trips[node] = total / entries if total % entries else total // entries
    return trips, timings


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


def _limited(index, scope, axis=False):
    """An axis selected by index, finite window or subsampling."""
    if isinstance(index, ast.Tuple):
        return any(_limited(i, scope, True) for i in index.elts)
    if isinstance(index, ast.Constant):
        return (
            axis and isinstance(index.value, int) and not isinstance(index.value, bool)
        )
    if not isinstance(index, ast.Slice):
        return False
    if isinstance(index.step, ast.Constant) and isinstance(index.step.value, int):
        if index.step.value > 1:
            return True
    upper = index.upper
    if (
        isinstance(upper, ast.Name)
        and scope.single(upper.id)
        and scope.values.get(upper.id)
    ):
        bound = scope.values[upper.id][0]
        if not isinstance(bound, ast.Call):
            upper = bound
    match upper:
        case ast.Subscript(value=value) if _metadata(value):
            return False
        case ast.BinOp(op=ast.FloorDiv(), right=ast.Constant(value=int() as divisor)):
            fraction = divisor > 1
        case _:
            fraction = False
    return (
        fraction
        or isinstance(upper, (ast.Constant, ast.Name))
        or (
            index.lower is not None
            and upper is not None
            and not isinstance(upper, ast.UnaryOp)
        )
    )


def _metadata(parent):
    return (
        isinstance(parent, ast.Attribute)
        and isinstance(parent.ctx, ast.Load)
        and parent.attr in {"shape", "ndim", "size", "dtype", "strides", "nbytes"}
    )


def _uses(fn, scope):
    """Reads of unambiguous local bindings, excluding metadata and captured names."""
    parents = {
        child: node for node in ast.walk(fn) for child in ast.iter_child_nodes(node)
    }
    uses = defaultdict(list)
    own = set(scope.nodes())
    captured = set()
    for node, parent in parents.items():
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and not _metadata(parent)
            and scope.single(node.id)
        ):
            if node in own:
                uses[node.id].append(node)
            else:
                captured.add(node.id)
    for name in captured:
        uses.pop(name, None)
    return parents, uses


def _single(uses, name):
    reads = uses.get(name, ())
    return reads[0] if len(reads) == 1 else None


_REDUCTIONS = frozenset(
    "min max amin amax argmin argmax ptp sum prod mean median std var any all "
    "count_nonzero nanmin nanmax nansum nanmean nanargmin nanargmax".split()
)


def _consumer(value, parents, scope):
    """One array method or NumPy call whose first argument is the value."""
    parent = parents[value]
    if isinstance(parent, ast.Attribute):
        call = parents[parent]
        if isinstance(call, ast.Call) and call.func is parent:
            return call, parent.attr, call.args
    elif isinstance(parent, ast.Call) and parent.args and parent.args[0] is value:
        full = scope.res(parent.func) or ""
        if full.startswith("numpy."):
            return parent, full.removeprefix("numpy."), parent.args[1:]
    return None, None, ()


def _scalar_reduction(call, args, coordinates):
    if len(args) > 1 or any(k.arg is None for k in call.keywords):
        return False
    axis = next((k.value for k in call.keywords if k.arg == "axis"), None)
    if args:
        axis = args[0]
    return (
        axis is None
        or isinstance(axis, ast.Constant)
        and (axis.value is None or coordinates and axis.value == 0)
    )


def _reduction(values, parents, uses, scope):
    """Require every data use to end in a scalar or coordinate reduction."""
    pending = [(value, False) for value in values]
    terminal = None
    visited = set()
    while pending:
        value, coordinates = pending.pop()
        if value in visited:
            return None
        visited.add(value)
        value = _transformed(value, parents, scope)
        parent = parents[value]
        if isinstance(parent, ast.Assign) and len(parent.targets) == 1:
            target = parent.targets[0]
            names = target.elts if isinstance(target, ast.Tuple) else [target]
            for name in names:
                if not isinstance(name, ast.Name) or not uses.get(name.id):
                    return None
                pending.extend((read, coordinates) for read in uses[name.id])
        elif isinstance(parent, ast.Compare):
            pending.append((parent, False))
        else:
            call, op, args = _consumer(value, parents, scope)
            if (
                op in {"nonzero", "argwhere", "where", "flatnonzero"}
                and not args
                and not call.keywords
            ):
                pending.append((call, op == "argwhere"))
            elif op in _REDUCTIONS and _scalar_reduction(call, args, coordinates):
                terminal = call
            else:
                return None
    return terminal


def _crop(value, parent, scope):
    return (
        isinstance(parent, ast.Subscript)
        and parent.value is value
        and isinstance(parent.ctx, ast.Load)
        and _limited(parent.slice, scope)
    )


def _transformed(value, parents, scope):
    """Follow array views and arithmetic with a scalar literal."""
    while True:
        parent = parents[value]
        if isinstance(parent, ast.Call) and parent.args and parent.args[0] is value:
            if scope.res(parent.func) in {
                "numpy.asarray",
                "numpy.asanyarray",
                "numpy.rot90",
            }:
                value = parent
                continue
        if isinstance(parent, ast.BinOp) and isinstance(
            parent.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
        ):
            other = parent.right if parent.left is value else parent.left
            if isinstance(other, ast.Constant) and isinstance(
                other.value, (int, float, complex)
            ):
                value = parent
                continue
        return value


@analysis
def _write_sites(scope):
    return {
        block.node: i for i, block in enumerate(scope.graph().blocks) if block.writes
    }


def _rebound_crop(name, scope, parents, start=None):
    """Follow the incoming argument through unambiguous local view assignments."""
    graph = scope.graph()
    if not graph.complete or name in scope.shared:
        return None
    flow = scope.flow()
    writes = _write_sites(scope)
    definition = graph.entry if start is None else writes.get(start)
    visited = set()
    while definition is not None and definition not in visited:
        visited.add(definition)
        uses = [
            i
            for i in flow.uses(definition, name)
            if not _metadata(parents.get(graph.blocks[i].node))
        ]
        if len(uses) != 1 or flow.reaching(uses[0], name) != {definition}:
            break
        read = _transformed(graph.blocks[uses[0]].node, parents, scope)
        parent = parents[read]
        if _crop(read, parent, scope):
            return parent
        if not (target := _assigned_name(parent)) or target in scope.shared:
            break
        definition = writes.get(parent.targets[0])
        name = target
    return None


def result_helpers(scopes):
    """Cropped or reduced arguments of same-file helpers by position and name."""
    helpers = defaultdict(dict)
    definitions = Counter(qual for qual, _, _ in scopes)
    for qual, fn, scope in scopes:
        if (
            definitions[qual] != 1
            or not isinstance(fn, ast.FunctionDef)
            or fn.decorator_list
        ):
            continue
        if not any(
            isinstance(n, ast.Subscript)
            or isinstance(n, ast.Attribute)
            and n.attr in _REDUCTIONS
            or isinstance(n, ast.Name)
            and scope.res(n).split(".")[-1] in _REDUCTIONS
            for n in scope.nodes()
        ):
            continue
        parents, uses = _uses(fn, scope)
        args = fn.args
        positions = args.posonlyargs + args.args
        cropped = {}
        for i, param in enumerate(positions + args.kwonlyargs):
            read = _single(uses, param.arg)
            if read:
                read = _transformed(read, parents, scope)
            window = (
                parents[read] if read and _crop(read, parents[read], scope) else None
            )
            if window is None and (
                scope.binds[param.arg] > 1
                or read
                and isinstance(parents[read], ast.Assign)
            ):
                window = _rebound_crop(param.arg, scope, parents)
            if window is None:
                window = _reduction(uses.get(param.arg, ()), parents, uses, scope)
            if window:
                if i < len(positions):
                    cropped[i] = window
                if i >= len(args.posonlyargs):
                    cropped[param.arg] = window
        if cropped:
            helpers[qual] = cropped
    return helpers


def _helper_result(value, parents, helpers, scope, qual):
    """Resolve a direct argument to one helper, without following arbitrary dispatch."""
    arg = parents[value]
    call = parents[arg] if isinstance(arg, ast.keyword) else arg
    if not isinstance(call, ast.Call) or any(
        isinstance(a, ast.Starred) for a in call.args
    ):
        return None
    func = call.func
    if isinstance(func, ast.Name):
        if scope.binds[func.id] and not scope.single(func.id):
            return None
        name = f"{qual}.{func.id}" if scope.binds[func.id] else func.id
        offset = 0
    elif (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "self"
    ):
        name = f"{qual.rpartition('.')[0]}.{func.attr}"
        offset = 1
    elif (name := _dotted(func)) and not scope.binds[name.partition(".")[0]]:
        offset = 0
    else:
        return None
    if isinstance(arg, ast.keyword):
        key = arg.arg
    elif value in call.args:
        key = call.args.index(value) + offset
    else:
        return None
    return helpers[name].get(key)


def _window(call, parents, uses, helpers, scope, qual):
    value = _transformed(call, parents, scope)
    while local := _assigned_name(parents[value]):
        read = _single(uses, local)
        if read is None:
            if scope.binds[local] > 1:
                return _rebound_crop(local, scope, parents, parents[value].targets[0])
            return None
        assignment = parents[value]
        if (read.lineno, read.col_offset) < (
            assignment.end_lineno,
            assignment.end_col_offset,
        ):
            return None
        value = _transformed(read, parents, scope)
    parent = parents[value]
    if _crop(value, parent, scope):
        return parent
    return _helper_result(value, parents, helpers, scope, qual)


_PARTIAL_RESULTS = {
    "cropped": (
        "SLICED_RESULT",
        "window",
        "if equivalent, compute only the requested region for small slices",
    ),
    "reduced": (
        "REDUCED_RESULT",
        "reduction",
        "if the result is large, compute the summary or bounds directly",
    ),
}


def _results(fn, scope, helpers, qual, external):
    """Group partial uses by callee since cProfile times the entire edge."""
    parents, uses = _uses(fn, scope)
    calls = defaultdict(list)
    for node in scope.nodes():
        if isinstance(node, ast.Call):
            full = scope.res(node.func) or ast.unparse(node.func)
            calls[full.split(".")[-1]].append(node)
    for name, sites in calls.items():
        matches = external.get(name, ())
        if len(matches) != 1:
            continue
        dep, seconds, count = matches[0]
        if seconds < MIN_SLICE_SECONDS or (
            dep.name in {"numpy", "scipy"} and name in _TUPLE_RESULTS
        ):
            continue
        groups = defaultdict(list)
        for call in sites:
            result = _window(call, parents, uses, helpers, scope, qual)
            if result is None:
                result = _reduction([call], parents, uses, scope)
            if isinstance(result, ast.Subscript):
                groups["cropped"].append((call, result))
            elif result and name not in SCALARS and name not in _REDUCTIONS:
                groups["reduced"].append((call, result))
        for use, group in groups.items():
            call, result = group[0]
            unit = "call" if count == 1 else "calls"
            detail = f"{dep.name}.{name} ({count} {unit})"
            if len(sites) > 1:
                detail += f" across {len(sites)} call sites ({len(group)} {use})"
            kind, label, action = _PARTIAL_RESULTS[use]
            path = getattr(helpers, "sources", {}).get(result)
            where = f"{path}:{result.lineno}" if path else f"line {result.lineno}"
            detail += f", {label} {_text(result)} at {where}"
            yield call, kind, seconds, detail, action


def _allocation_action(profile, key):
    if key in profile.sites:
        location, amount = profile.sites[key]
        return f"inspect top allocation site {location} ({churn.mb(amount)})"
    return "inspect callees in the Memray churn report (no direct site recorded)"


class Evidence:  # pylint: disable=too-few-public-methods
    """Profile time attributable to direct dependencies of one project function."""

    def __init__(self, rel, qual, measured, edges, cfg):
        self.rel, self.qual = rel, qual
        self.total, _, self.calls = measured
        self.external = defaultdict(list)
        self.deps = Counter()
        self.masked = 0.0
        self.calls_cost = Counter()
        roots = [Path(os.path.abspath(cfg.base / root)) for root in cfg.roots]
        for (path, _, name), (count, seconds) in edges.items():
            dep = (
                _dependency(Path(os.path.abspath(cfg.base / path)), roots)
                if path.endswith(".py")
                else None
            )
            if seconds and (path == "~" or path.endswith(".py")):
                origin = dep or Path("native" if path == "~" else "project")
                self.external[_call_name(name)].append((origin, seconds, count))
            if path == "~" or (dep and dep.name == "numpy"):
                self.calls_cost[name] += seconds
            if dep and seconds:
                self.deps[dep] += seconds
                if "/numpy/ma/" in "/" + path or (
                    "numpy" in Path(path).parts and name.startswith("nan")
                ):
                    self.masked += seconds

    def _item(self, node, kind, seconds, why, action, duration=0):
        score = round(10 * math.log10(1 + seconds * 1000), 1)
        if duration:
            why += f" ({seconds / duration:.2%} of profile)"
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

    def extend(self, items, fn, scope, profile, helpers):
        """Add non-loop findings and annotate all measured advice with heap traffic."""
        for dep, seconds in self.deps.most_common(1):
            if (
                dep.name not in {"numpy", "numba"}
                and seconds > self.total / 2
                and not any(
                    dep.is_relative_to(root)
                    for root in getattr(profile, "included", ())
                )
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
        elif self.calls_cost.total() > self.total / 2:
            ((label, amount),) = self.calls_cost.most_common(1)
            items.append(
                self._item(
                    fn,
                    "CALL_COST",
                    self.calls_cost.total(),
                    f"built-ins, extensions and NumPy (largest: {label}, {amount:.3g}s)",
                    "check for repeated inputs or opportunities to batch calls",
                )
            )
        if any(
            len(matches) == 1 and matches[0][1] >= MIN_SLICE_SECONDS
            for matches in self.external.values()
        ):
            for result in _results(fn, scope, helpers, self.qual, self.external):
                items.append(
                    self._item(*result, duration=getattr(profile, "duration", 0))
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
                        _allocation_action(profile, key),
                    )
                )
            detail = f"{churn.mb(volume)} allocated (inclusive)"
            if key in profile.sources:
                source, amount = profile.sources[key]
                detail += f", including {churn.mb(amount)} in {source}"
            for i, item in enumerate(items):
                items[i] = item._replace(why=f"{item.why}, {detail}")
