"""Advise mode: rank the loops of a project by how much a refactor could win.

``pysayme advise`` never fails. It lists, most valuable first, the loops where a manual
change is worth the effort, and says which change:

VECTORIZE   a numpy call replaces the loop (the `vectorize` detector's proved findings)
PARALLEL    independent iterations with a heavy body: spread them over cores
CONCURRENT  independent iterations that wait on I/O: threads or asyncio
JIT         a scalar recurrence numpy cannot express: numba, or scipy.signal.lfilter
SERIAL      a heavy loop held serial by a carried dependence: name the dependence
MEMBERSHIP  ``x in a_list`` / ``.index`` / ``.count`` inside a loop: O(n*m), use a set
PAIRWISE    all-pairs loops over one collection: O(n^2)
LIST_HEAD   ``pop(0)`` / ``insert(0, ...)`` in a loop: use a deque
STRCAT      ``s += ...`` on a string in a loop: use ``"".join``
REPEATED    a scan or sort of a loop-invariant collection on every iteration
ARRAY_RESCAN repeated whole-array reductions, including rectangular updates
MORPHOLOGY  dilation or erosion with a large nonrectangular kernel
GIL_THREADS a thread pool runs pure-Python loops, which the GIL runs one at a time
NOGIL_MISSING  a numba function without ``nogil=True`` submitted to a thread pool

Loop weights use unambiguous callee counts when available. Static estimates
use UNKNOWN_TRIP for unknown lengths and ARRAY_TRIP for arrays.
Independence of iterations assumes the callees are pure; the advice says so.
Thread-pool advice assumes callees outside `NOGIL_ROOTS` / `NOGIL_CALLS` and I/O hold
the GIL.
"""

# pylint: disable=too-many-branches,too-many-return-statements,too-many-locals
# pylint: disable=protected-access,too-many-boolean-expressions,too-many-lines

from __future__ import annotations

import ast
import math
from collections import Counter, defaultdict

from . import array_work, callfacts, hotspots, result_index, vectorize
from .controlflow import FlowScope
from .extract import COMMUTATIVE, DEFS, SCOPES, parse_source
from .hotspots import Advice, Profile
from .passes import LOOPS, PassManager, analysis, function_index
from .vecexpr import (
    ARRAY,
    ARRAYISH,
    _array,
    _assigned_name,
    _dotted,
    _names,
    _stores,
    _text,
)

ARRAY_TRIP, UNKNOWN_TRIP = 1000, 100
PER_ITER, MIN_COST = 60, 5000  # heavy enough to be worth the cores
CHEAP = frozenset(
    "len range int float abs min max bool str isinstance enumerate zip tuple list "
    "round divmod pow sum any all ord chr hash id type iter next reversed".split()
)
IO_CALLS = frozenset(
    "open print input time.sleep os.system os.walk os.listdir shutil".split()
)
IO_ROOTS = frozenset(
    ("requests", "urllib", "httpx", "socket", "subprocess", "http", "aiohttp")
)
IO_ATTRS = frozenset(
    """read write readline readlines read_text write_text read_bytes write_bytes send
    recv execute fetchall fetchone commit get post put urlopen connect""".split()
)
#: The `IO_ATTRS` methods that wait on I/O whatever object they are called on.
IO_METHODS = frozenset(
    """read_text write_text read_bytes write_bytes urlopen fetchall execute recv
    send""".split()
)
#: Module roots whose calls release the GIL while they run: C loops over arrays,
#: hashing, compression and process or socket I/O.
NOGIL_ROOTS = frozenset(
    "numpy scipy hashlib zlib bz2 lzma subprocess socket select ssl".split()
)
#: Single callables that release the GIL, beyond the I/O of `IO_CALLS` and `IO_ROOTS`.
NOGIL_CALLS = frozenset(("time.sleep", "os.read", "os.write"))
#: Constructors of pools whose workers are threads of this process.
THREAD_POOLS = frozenset(
    (
        "concurrent.futures.ThreadPoolExecutor",
        "concurrent.futures.thread.ThreadPoolExecutor",
        "multiprocessing.pool.ThreadPool",
        "multiprocessing.dummy.Pool",
    )
)
#: Pool methods that run their first argument once per item of their second.
POOL_MAPS = frozenset("map imap imap_unordered starmap map_async starmap_async".split())
#: Pool methods that run their first argument once.
POOL_CALLS = frozenset(("submit", "apply", "apply_async"))
JOBLIB_THREADS = "joblib.Parallel(threads)"
COLLECT = frozenset(("append", "extend", "add", "update"))
MUTATE = frozenset(("pop", "remove", "clear", "insert", "sort", "reverse", "discard"))
CONCURRENCY = (
    "concurrent.futures",
    "multiprocessing",
    "joblib",
    "numba",
    "ThreadPool",
    "asyncio",
)
MULT = {  # how much of a loop's cost a refactor of this kind could remove
    "VECTORIZE": 3.0, "PARALLEL": 1.0, "CONCURRENT": 1.0, "JIT": 2.0, "SERIAL": 0.3,
    "MEMBERSHIP": 4.0, "PAIRWISE": 4.0, "LIST_HEAD": 2.0, "STRCAT": 1.0, "REPEATED": 2.0,
    "GIL_THREADS": 1.0, "NOGIL_MISSING": 1.0,
    "ARRAY_RESCAN": 1.0, "MORPHOLOGY": 1.0,
}  # fmt: skip
#: Kinds whose refactor also saves the callees' time, so they score on cumulative time.
CUMULATIVE_KINDS = frozenset(
    {"PARALLEL", "CONCURRENT", "SERIAL", "GIL_THREADS", "NOGIL_MISSING"}
)
ADVICE = {
    "PARALLEL": "consider a process pool only if calls are pure and iterations are independent",
    "CONCURRENT": "consider threads or asyncio only if I/O is independent and shared state is safe",
    "JIT": "scalar recurrence numpy cannot express: numba @njit, or "
    "scipy.signal.lfilter if it is a linear filter",
    "SERIAL": "heavy loop held serial by a carried dependence: restructure it (blocking, "
    "a tree reduction, or hoist the part that does not depend on it)",
    "MEMBERSHIP": "scans a list on every iteration, O(n*m): build a set or dict once, "
    "outside the loop",
    "PAIRWISE": "all-pairs over one collection, O(n^2): numpy broadcasting, sort and "
    "sweep, a hash join, or scipy.spatial for distances",
    "LIST_HEAD": "O(n) per operation: collections.deque",
    "STRCAT": "quadratic string building: collect the pieces and ''.join them",
    "REPEATED": "rescans or re-sorts a loop-invariant collection every iteration: "
    "compute it once, outside the loop",
    "GIL_THREADS": "the threads hold the GIL while running Python, so they run one at a "
    "time: use a process pool, or move the body into numpy or numba @njit(nogil=True); "
    "assumes callees not known to release the GIL hold it",
    "NOGIL_MISSING": "compiled without nogil=True, so the threads run it one at a time: "
    "add nogil=True to the decorator so they run it in parallel",
}


class _Flow(ast.NodeVisitor):
    """What a loop body reads and writes, in execution order."""

    def __init__(self, targets, written):
        self.first, self.loads, self.aug = {}, set(), defaultdict(list)
        self.targets, self.written = set(targets), set(written)
        self.shared, self.early, self.io, self.collect = [], False, False, 0

    def visit_Name(self, node):  # pylint: disable=invalid-name
        if isinstance(node.ctx, ast.Load):
            self.first.setdefault(node.id, "load")
            self.loads.add(node.id)
        else:
            self.first.setdefault(node.id, "store")

    def visit_Assign(self, node):  # pylint: disable=invalid-name
        self.visit(node.value)
        for t in node.targets:
            self.store(t)

    def visit_AugAssign(self, node):  # pylint: disable=invalid-name
        self.visit(node.value)
        if isinstance(node.target, ast.Name):
            self.first.setdefault(node.target.id, "aug")
            self.aug[node.target.id].append(node.op)
        else:
            self.store(node.target)

    def visit_For(self, node):  # pylint: disable=invalid-name
        self.visit(node.iter)
        self.visit(node.target)
        for s in node.body + node.orelse:
            self.visit(s)

    def visit_Call(self, node):  # pylint: disable=invalid-name
        f = node.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            if f.attr in COLLECT:
                self.collect += 1
            elif f.attr in MUTATE and f.value.id not in self.targets:
                self.shared.append(f"{f.value.id}.{f.attr}()")
        self.generic_visit(node)

    def visit_ListComp(self, node):  # pylint: disable=invalid-name
        """Generators bind before the element reads them."""
        for g in node.generators:
            self.visit(g.iter)
            self.visit(g.target)
            for cond in g.ifs:
                self.visit(cond)
        for part in (node.elt,) if hasattr(node, "elt") else (node.key, node.value):
            self.visit(part)

    visit_SetComp = visit_GeneratorExp = visit_DictComp = visit_ListComp  # type: ignore

    def visit_Break(self, node):  # pylint: disable=invalid-name,unused-argument
        self.early = True

    visit_Return = visit_Yield = visit_Await = visit_Break  # type: ignore

    def visit_FunctionDef(self, node):  # pylint: disable=invalid-name,unused-argument
        return None

    visit_AsyncFunctionDef = visit_ClassDef = visit_Lambda = visit_FunctionDef

    def store(self, target):
        if isinstance(target, ast.Attribute):
            self.shared.append(_text(target))
        elif isinstance(target, ast.Subscript):
            if not _names(target.slice) & self.targets:
                self.shared.append(_text(target))
            self.visit(target.value)
            self.visit(target.slice)
        else:
            self.visit(target)

    def carried(self):
        out = []
        for name, first in self.first.items():
            if first == "load" and name in self.written:
                out.append(name)
            elif first == "aug" and (
                name in self.loads
                or not all(isinstance(o, COMMUTATIVE) for o in self.aug[name])
            ):
                out.append(name)
        return sorted(out)


def _children(s):
    """The statements directly under `s`, its except handlers' bodies included."""
    subs = [c for c in ast.iter_child_nodes(s) if isinstance(c, ast.stmt)]
    return subs + [
        h
        for c in ast.iter_child_nodes(s)
        if isinstance(c, ast.ExceptHandler)
        for h in c.body
    ]


def _flow(loop, targets):
    fl = _Flow(targets, _stores(loop.body))
    for s in loop.body:
        fl.visit(s)
    return fl


def _parallel_blocker(scope, node, effects):
    if effects.carried:
        return "loop-carried dependence"
    sites = effects.containers
    if sites.reused_outputs:
        return "reused collection output"
    if sites.shared_writes:
        origins = scope.origins()
        outputs = {origins[call.func.value] for call in sites.appends}
        if not sites.shared_writes <= outputs:
            return "shared write"
        if isinstance(node, ast.For) and any(
            origins.get(part) in outputs for part in ast.walk(node.iter)
        ):
            return "reused collection output"
    return None


def _sequence_annotation(annotation):
    if isinstance(annotation, ast.Subscript):
        annotation = annotation.value
    return (_dotted(annotation) or "").rsplit(".", 1)[-1] in {
        "list",
        "List",
        "Sequence",
        "tuple",
        "Tuple",
    }


def _sequence_value(scope, node):
    """Whether a stored value is a sequence by annotation or allocation site."""
    if isinstance(node, ast.AnnAssign) and _sequence_annotation(node.annotation):
        return True
    value = node.value
    if isinstance(value, ast.Name):
        if scope.single(value.id) and any(
            p.arg == value.id and _sequence_annotation(p.annotation)
            for p in scope.params
        ):
            return True
        if scope.once(value.id) and scope.values.get(value.id):
            value = scope.values[value.id][0]
        else:
            value = scope.origins().get(value)
    return (
        isinstance(value, ast.Tuple)
        or callfacts.allocation(value, scope.library_calls()) is ast.List
    )


def _sequence_fields(tree, scopes):
    """Map each instance method to the class's consistently sequence-valued fields."""
    by_def = {fn: scope for _, fn, scope in scopes}
    result = {}
    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef):
            continue
        methods = [
            fn
            for fn in cls.body
            if fn in by_def and by_def[fn].parameters[:1] == ("self",)
        ]
        if not methods:
            continue
        first = by_def[methods[0]]
        body = FlowScope(first.al, (), cls.body)
        body.call_environment = first.call_environment
        lists, other = set(), set()
        for scope in [body, *(by_def[fn] for fn in methods)]:
            for node in scope.nodes():
                if isinstance(node, ast.Assign) and len(node.targets) == 1:
                    target = node.targets[0]
                elif isinstance(node, ast.AnnAssign):
                    target = node.target
                else:
                    continue
                if scope is body and isinstance(target, ast.Name):
                    name = target.id
                elif (
                    scope is not body and _method(target) and target.value.id == "self"
                ):
                    name = target.attr
                else:
                    continue
                (lists if _sequence_value(scope, node) else other).add(name)
        result.update(dict.fromkeys(methods, lists - other))
    return result


class _Advisor:
    """Advice for one function."""

    def __init__(self, scope, rel, qual, ctx, measured=None, fields=()):
        self.sc, self.rel, self.qual, self.ctx = scope, rel, qual, ctx
        self.passes = PassManager()
        self.fields = fields
        self.measured = measured
        self.out, self.marked = [], {}
        self.submissions = set()
        self.covered_edges = set()
        self.iterations = scope.iterations()
        self.trips, self.timings = hotspots.profile_loops(
            scope, ctx.get("edges"), measured and measured[2]
        )
        self.trace = ctx.get("trace")
        if self.trace is not None:
            for node in self.iterations:
                self.trace[node] = {"reason": "not visited", "findings": []}
        self.dict_literals = {}
        self.listish, self.strs = self.containers()

    @analysis
    def _proved(self):
        """Index proved rewrites by the loop that produced each finding."""
        proved = {}
        vectorize._Finder(self.sc, self.rel, self.qual).run(proved=proved)
        return proved

    # -- names --------------------------------------------------------------------
    def containers(self):
        """Names holding lists/tuples (membership is linear) and strings."""
        lists, other, strs = set(), set(), set()
        for p in self.sc.params:
            if _sequence_annotation(p.annotation):
                lists.add(p.arg)
        for n in self.sc.nodes():
            name = _assigned_name(n)
            if name is not None:
                v = n.value
                if isinstance(v, ast.Dict):
                    self.dict_literals[n.targets[0]] = v
                call = self.sc.res(v.func) if isinstance(v, ast.Call) else None
                if isinstance(v, (ast.List, ast.ListComp, ast.Tuple)) or call in (
                    "list",
                    "sorted",
                    "tuple",
                ):
                    lists.add(name)
                elif isinstance(
                    v, (ast.Set, ast.SetComp, ast.Dict, ast.DictComp)
                ) or call in ("set", "frozenset", "dict"):
                    other.add(name)
                elif isinstance(v, ast.Constant) and isinstance(v.value, str):
                    strs.add(name)
                elif self.sc.kind(v) == ARRAY:
                    other.add(name)
        return lists - other, strs

    # -- cost ---------------------------------------------------------------------
    def trip(self, node):
        if node in self.trips:
            return self.trips[node]
        if isinstance(node, ast.While):
            return UNKNOWN_TRIP
        it = node.iter
        if (
            isinstance(it, ast.Call)
            and isinstance(it.func, ast.Attribute)
            and it.func.attr in ("items", "values", "keys")
            and not it.args
            and not it.keywords
        ):
            it = it.func.value
        if isinstance(it, ast.Name) and self.dict_literals:
            graph = self.sc.graph()
            start = graph.starts.get(node)
            if start is not None and len(graph.pred[start]) == 1:
                previous = graph.blocks[graph.pred[start][0]]
                if it.id in previous.writes:
                    it = self.dict_literals.get(previous.node, it)
        if isinstance(it, ast.Dict) and None not in it.keys:
            return len(it.keys)
        return self.iter_trip(node.iter)

    def iter_trip(self, it):
        if isinstance(it, (ast.List, ast.Tuple, ast.Set)):
            return len(it.elts)
        if isinstance(it, ast.Call) and self.sc.res(it.func) == "range":
            last = it.args[-1] if it.args else None
            if (
                isinstance(last, ast.Constant)
                and isinstance(last.value, int)
                and len(it.args) <= 2
            ):
                lo = (
                    it.args[0].value
                    if len(it.args) == 2 and isinstance(it.args[0], ast.Constant)
                    else 0
                )
                return max(last.value - lo, 0)
        if self.sc.kind(_array(it)) in ARRAYISH:
            return ARRAY_TRIP
        return UNKNOWN_TRIP

    def call_weight(self, n):
        sc = self.sc
        full = sc.res(n.func) or ""
        head = full.split(".")[0]
        if full in self.ctx["defs"]:
            return 150 if self.ctx["defs"][full] else 40
        if full in IO_CALLS or head in IO_ROOTS:
            return 200
        if full in CHEAP or head in ("math", "cmath"):
            return 3
        if head in sc.roots:
            return 30
        if isinstance(n.func, ast.Attribute):
            return 25 if n.func.attr in IO_ATTRS else 15
        return 40

    def node_weight(self, n):
        if isinstance(n, ast.Call):
            return self.call_weight(n)
        return (
            1
            if isinstance(
                n, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.Subscript, ast.Attribute)
            )
            else 0
        )

    def expr_cost(self, node):
        total, todo = 0.0, [node]
        while todo:
            n = todo.pop()
            if isinstance(
                n, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)
            ):
                inner = self.expr_cost(n.elt if hasattr(n, "elt") else n.value)
                for g in n.generators:
                    inner = (
                        inner + sum(self.expr_cost(c) for c in g.ifs)
                    ) * self.iter_trip(g.iter)
                total += inner
                continue
            if isinstance(n, SCOPES):
                continue
            total += self.node_weight(n)
            todo.extend(ast.iter_child_nodes(n))
        return total

    def block_cost(self, stmts):
        return sum(self.stmt_cost(s) for s in stmts)

    @analysis
    def stmt_cost(self, s):
        if isinstance(s, (ast.For, ast.While)):
            head = self.expr_cost(s.iter if isinstance(s, ast.For) else s.test)
            return self.trip(s) * (head + self.block_cost(s.body)) + self.block_cost(
                s.orelse
            )
        if isinstance(s, DEFS):
            return 0.0
        rest = [
            c
            for c in ast.iter_child_nodes(s)
            if not isinstance(c, (ast.stmt, ast.ExceptHandler))
        ]
        return sum(self.expr_cost(c) for c in rest) + self.block_cost(_children(s))

    # -- walking ------------------------------------------------------------------
    def run(self):
        self.walk(self.sc.body, [], _Gil(self))
        pairs = {a.line for a in self.out if a.kind == "PAIRWISE"}
        if self.trace is not None:
            for node in self.iterations:
                record = self.trace[node]
                if node.lineno in pairs:
                    record["findings"] = [
                        f for f in record["findings"] if f["kind"] == "PAIRWISE"
                    ]
                    record["reason"] = "pairwise override"
                elif record["findings"]:
                    record["reason"] = "reported"
                elif record["reason"] == "reported":
                    record["reason"] = "unprofiled"
        return [a for a in self.out if a.kind == "PAIRWISE" or a.line not in pairs]

    def walk(self, stmts, chain, gil):
        for s in stmts:
            if isinstance(s, DEFS):
                continue
            self.algorithmic(s, chain)
            gil.threads(s, chain)
            if s in self.iterations:
                reason = self.loop(s, chain)
                if self.trace is not None:
                    self.trace[s]["reason"] = reason
                self.walk(s.body + s.orelse, chain + [s], gil)
            else:
                self.walk(_children(s), chain, gil)

    @analysis
    def _function_cost(self):
        return max(self.block_cost(self.sc.body), 1.0)

    def add(self, node, kind, cost, why, action=None, source=None, edge=None):
        score = 10 * math.log10(1 + cost * MULT[kind] / 1000)
        if self.ctx["profile"] is not None:
            if self.measured is None:
                if not self.ctx["keep_unprofiled"]:
                    return
                score = 0.0  # no measurement: below everything measured
                why += "; not seen running in the profile"
            elif edge:
                score = 10 * math.log10(1 + edge.seconds * 1000)
                why += f"; measured {edge.seconds:.3g}s over {edge.calls} calls to {edge.name}"
                if edge.lines:
                    if edge.name in self.covered_edges:
                        return
                    lines = ", ".join(map(str, edge.lines))
                    why += (
                        f", shared across {len(edge.lines)} call sites on lines {lines}"
                    )
                self.covered_edges.add(edge.name)
            else:
                total, own, calls = self.measured
                seconds = total if kind in CUMULATIVE_KINDS else own
                share = min(1.0, cost / self._function_cost())
                score = 10 * math.log10(1 + seconds * share * 1e6 * MULT[kind] / 1000)
                basis = (
                    "cumulative"
                    if kind in CUMULATIVE_KINDS
                    else "own (callees excluded)"
                )
                why += f"; measured {seconds:.3g}s {basis} over {calls} calls in this function"
        self.out.append(
            Advice(
                self.rel, node.lineno, self.qual, kind, round(score, 1),
                why, action or ADVICE[kind], source or _text(node),
            )
        )  # fmt: skip

        if self.trace is not None and node in self.iterations:
            self.trace[node]["findings"].append(
                {"kind": kind, "line": node.lineno, "score": self.out[-1].score}
            )

    # -- loops --------------------------------------------------------------------
    def loop(self, node, chain):
        trip = self.trip(node)
        if self.trace is not None:
            self.trace[node]["trip"] = trip
        if trip < self.ctx["min_trip"]:
            return "below minimum trip count"
        cost = self.stmt_cost(node)
        if self.trace is not None:
            self.trace[node]["cost"] = cost
        if any(self.marked.get(id(c)) for c in chain):
            return "outer loop advised"
        found, growth = self._proved().get(node, (None, None))
        if found:
            self.marked[id(node)] = "VECTORIZE"
            self.add(
                node,
                "VECTORIZE",
                cost,
                f"{found.idiom}, ~{trip} array elements",
                f"{found.after}  ({found.qualified_target})",
                edge=self._call_edge(growth) if growth else None,
            )
            return "reported"
        targets = _names(node.target) if isinstance(node, ast.For) else set()
        fl = _flow(node, targets)
        carried = fl.carried()
        per_iter = self.block_cost(node.body)
        if self.trace is not None:
            self.trace[node].update(
                per_iteration=per_iter,
                carried=len(carried),
                shared=len(fl.shared),
                early=fl.early,
            )
        unit = "outer iteration" if chain else "call"
        count = (
            f"measured {trip:g} iterations per {unit}"
            if node in self.trips
            else f"~{trip} iterations"
        )
        base = f"{count}, per-iteration weight {per_iter:.0f}"
        if carried:
            if self.numeric(node):
                self.marked[id(node)] = "JIT"
                self.add(node, "JIT", cost, f"{base}; carried: {', '.join(carried)}")
            elif cost >= self.ctx["serial_cost"]:
                self.add(node, "SERIAL", cost, f"{base}; carried: {', '.join(carried)}")
            else:
                return "carried below serial cost"
            return "reported"
        if fl.shared:
            return "shared write"
        if fl.early:
            return "early exit or suspension"
        if per_iter < PER_ITER:
            return "below iteration cost"
        if cost < MIN_COST:
            return "below total cost"
        effects = self.sc.effects(node)
        blocker = _parallel_blocker(self.sc, node, effects)
        collect = bool(fl.collect or effects.containers.shared_writes)
        if self.trace is not None:
            self.trace[node]["parallel_check"] = blocker or (
                "ordered collection" if collect else "conditional"
            )
        if blocker:
            return blocker
        kind = "CONCURRENT" if self.has_io(node) else "PARALLEL"
        self.marked[id(node)] = kind
        extra = (
            f"; project already uses {', '.join(self.ctx['libs'])}"
            if self.ctx["libs"]
            else ""
        )
        action = ADVICE[kind]
        if kind == "PARALLEL" and node in self.timings:
            name, seconds = self.timings[node]
            base += f", measured {seconds * 1000:.3g} ms per {name} call"
            action = (
                "benchmark serial execution against batched independent calls, "
                "including process startup and data transfer costs"
            )
        if collect:
            action += ". Keep private results per iteration and merge in input order on the caller"
        self.add(
            node,
            kind,
            cost,
            f"{base}; verify independence and call effects{extra}",
            action,
        )
        return "reported"

    def has_io(self, node):
        return any(
            isinstance(n, ast.Call) and self.waits(n)
            for s in node.body
            for n in ast.walk(s)
        )

    def waits(self, call):
        """Whether `call` waits on I/O."""
        full = self.sc.res(call.func) or ""
        if full in IO_CALLS or full.split(".")[0] in IO_ROOTS:
            return True
        return (
            isinstance(call.func, ast.Attribute)
            and call.func.attr in IO_METHODS
            and self.sc.kind(call.func.value) != ARRAY
        )

    def numeric(self, node):
        """Only arithmetic, subscripts, math calls: something a JIT compiles well."""
        for n in ast.walk(node):
            if isinstance(
                n, (ast.JoinedStr, ast.Dict, ast.Set, ast.Lambda, ast.Try, ast.With)
            ):
                return False
            if isinstance(n, ast.Constant) and isinstance(n.value, (str, bytes)):
                return False
            if isinstance(n, ast.Call):
                if isinstance(n.func, ast.Attribute) and n.func.attr in (
                    "append",
                    "real",
                    "imag",
                ):
                    continue
                full = self.sc.res(n.func) or ""
                head = full.split(".")[0]
                if not (full in CHEAP or head in ("math", "cmath", "numpy")):
                    return False
        return True

    # -- algorithmic patterns -----------------------------------------------------
    @analysis
    def _direct_edges(self):
        return hotspots._edge_counts(self.sc, self.ctx["edges"], shared=True)

    def _call_edge(self, node):
        root = node.func
        while isinstance(root, ast.Attribute):
            root = root.value
        return self._direct_edges().get(root) if self.measured else None

    def _array_work(self, node, chain, stored, trip):
        edge = self._call_edge(node)
        if self.sc.res(node.func) in {"cv2.dilate", "cv2.erode"}:
            if result := array_work.morphology(
                self.sc, node, self.ctx["min_trip"], edge
            ):
                area, why, action = result
                self.add(
                    node, "MORPHOLOGY", trip * area * ARRAY_TRIP, why, action, edge=edge
                )
        elif chain and trip >= self.ctx["min_trip"]:
            if result := array_work.rescan(self.sc, node, chain[-1], stored):
                why, action = result
                self.add(
                    node,
                    "ARRAY_RESCAN",
                    trip * ARRAY_TRIP,
                    f"{why}, ~{trip:g} iterations",
                    action,
                    edge=edge,
                )

    def algorithmic(self, s, chain):
        chain_trip = math.prod(self.trip(c) for c in chain)
        seen = set()
        stored = _stores(chain)
        if (
            isinstance(s, ast.AugAssign)
            and chain
            and chain_trip >= self.ctx["min_trip"]
        ):
            self.pattern(s, s, stored, chain_trip, seen)
        for part in ast.iter_child_nodes(s):
            if isinstance(part, (ast.stmt, ast.ExceptHandler)):
                continue
            for node, trip, bound in self._expressions(part, chain_trip):
                if isinstance(node, ast.Call) and bound is None:
                    self._array_work(node, chain, stored, trip)
                if trip < self.ctx["min_trip"] or (not chain and bound is None):
                    continue
                self.pattern(node, s, stored, trip, seen, bound or ())
        if isinstance(s, ast.For):
            self.pairwise(s, chain)

    def _linear(self, node):
        if isinstance(node, ast.Attribute):
            return (
                _method(node) in self.fields
                and node.value.id == "self"
                and self.sc.single("self")
            )
        site = self.sc.origins().get(node)
        return (
            callfacts.allocation(site, self.sc.library_calls()) is ast.List
            if site is not None
            else node.id in self.listish
        )

    def _membership(self, stmt, sequence, trip, why, source=None):
        """Charge one comparison per lookup unless a literal supplies a length."""
        site = self.sc.origins().get(sequence)
        if isinstance(site, ast.List) and not any(
            isinstance(item, ast.Starred) for item in site.elts
        ):
            length = len(site.elts)
        else:
            length = 0
        if length:
            why += f"; initial length {length}"
        else:
            why += "; unknown length, scored as one comparison per lookup"
        self.add(stmt, "MEMBERSHIP", trip * (length or 1), why, source=source)

    def pattern(self, n, s, stored, chain_trip, seen, bound=()):
        """Advice on node `n` of statement `s`, inside loops that store `stored`."""
        if isinstance(n, ast.Compare):
            for op, right in zip(n.ops, n.comparators):
                if not isinstance(op, (ast.In, ast.NotIn)):
                    continue
                name = _dotted(right)
                if (
                    not name
                    or name.partition(".")[0] in bound
                    or ("m", name) in seen
                    or not self._linear(right)
                ):
                    continue
                seen.add(("m", name))
                self._membership(
                    s,
                    right,
                    chain_trip,
                    f"`{_text(n, 60)}` scans list `{name}` on each of ~{chain_trip} iterations",
                    source=_text(n),
                )
        elif (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
        ):
            name, attr = n.func.value.id, n.func.attr
            if name in bound:
                return
            if (
                attr in ("index", "count", "remove")
                and self._linear(n.func.value)
                and ("m", name) not in seen
            ):
                seen.add(("m", name))
                self._membership(
                    s,
                    n.func.value,
                    chain_trip,
                    f"`{name}.{attr}(...)` is linear, on each of ~{chain_trip} iterations",
                )
            elif (
                attr in ("pop", "insert")
                and n.args
                and isinstance(n.args[0], ast.Constant)
                and n.args[0].value == 0
            ):
                self.add(
                    s,
                    "LIST_HEAD",
                    chain_trip * UNKNOWN_TRIP,
                    f"`{name}.{attr}(0 ...)` shifts the whole list, ~{chain_trip} times",
                )
            elif attr == "sort" and name not in stored and name in self.listish:
                self.add(
                    s,
                    "REPEATED",
                    chain_trip * UNKNOWN_TRIP,
                    f"`{name}.sort()` on every iteration",
                    source=_text(n),
                )
        elif (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in ("sorted", "max", "min", "sum")
            and len(n.args) == 1
        ):
            a = n.args[0]
            if (
                isinstance(a, ast.Name)
                and a.id not in stored
                and a.id not in bound
                and a.id not in self.strs
            ):
                if ("r", a.id, n.func.id) not in seen:
                    seen.add(("r", a.id, n.func.id))
                    self.add(
                        s,
                        "REPEATED",
                        chain_trip * UNKNOWN_TRIP,
                        f"`{n.func.id}({a.id})`, loop-invariant, ~{chain_trip} times",
                    )
        if n is s and isinstance(s, ast.AugAssign) and isinstance(s.op, ast.Add):
            if isinstance(s.target, ast.Name) and s.target.id in self.strs:
                self.add(
                    s,
                    "STRCAT",
                    chain_trip * UNKNOWN_TRIP,
                    f"`{s.target.id} += ...` builds a string over ~{chain_trip} iterations",
                )

    def pairwise(self, s, chain):
        """A loop over the same collection as an enclosing one (or its tail)."""
        key = self.iter_key(s.iter)
        if key is None:
            return
        for c in chain:
            if (
                isinstance(c, ast.For)
                and self.iter_key(c.iter) == key
                and self.trip(s) >= self.ctx["min_trip"]
            ):
                self.add(
                    c,
                    "PAIRWISE",
                    self.stmt_cost(c),
                    f"nested loops over the same collection `{key}`, ~{self.trip(c)}^2 pairs",
                    source=_text(c),
                )
                self.marked.setdefault(id(c), "PAIRWISE")
                return

    # -- threads and the GIL --------------------------------------------------------
    def _expressions(self, node, trip, bound=None):
        """Calls and comparisons with their iteration counts and comprehension bindings."""
        if isinstance(node, SCOPES):
            return
        if isinstance(
            node, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)
        ):
            for gen in node.generators:
                yield from self._expressions(gen.iter, trip, bound)
                trip *= self.iter_trip(gen.iter)
                bound = (bound or set()) | _stores([gen.target])
                for condition in gen.ifs:
                    yield from self._expressions(condition, trip, bound)
            for part in (
                (node.key, node.value)
                if isinstance(node, ast.DictComp)
                else (node.elt,)
            ):
                yield from self._expressions(part, trip, bound)
            return
        if isinstance(node, (ast.Call, ast.Compare)):
            yield node, trip, bound
        for child in ast.iter_child_nodes(node):
            yield from self._expressions(child, trip, bound)

    def calls(self, node, trip):
        for expr, times, _ in self._expressions(node, trip):
            if isinstance(expr, ast.Call):
                yield expr, times

    @staticmethod
    def iter_key(it):
        """A name for what a loop iterates, normalising range(len(X)) and range(i + 1, len(X))."""
        if (
            isinstance(it, ast.Call)
            and isinstance(it.func, ast.Name)
            and it.func.id == "range"
            and it.args
        ):
            tail = it.args[-1]
            if (
                isinstance(tail, ast.Call)
                and isinstance(tail.func, ast.Name)
                and tail.func.id == "len"
                and tail.args
            ):
                return ast.unparse(tail.args[0])
            return None
        if isinstance(it, (ast.Name, ast.Attribute)):
            return ast.unparse(it)
        if (
            isinstance(it, ast.Subscript)
            and isinstance(it.slice, ast.Slice)
            and isinstance(it.value, (ast.Name, ast.Attribute))
        ):
            return ast.unparse(it.value)
        return None


def _kw(call, name):
    """The constant value of keyword `name` of `call`, else None."""
    for k in call.keywords:
        if k.arg == name and isinstance(k.value, ast.Constant):
            return k.value.value
    return None


def _method(node):
    """The method name of ``self.name`` / ``cls.name``, else None."""
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in ("self", "cls")
    ):
        return node.attr
    return None


class _Gil:
    """Thread pools of one scope, what they run, and whether that holds the GIL."""

    def __init__(self, advisor):
        self.adv, self.sc, self.fns = advisor, advisor.sc, advisor.ctx["fns"]
        self.local, self.pools = {}, {}
        for n in self.sc.nodes():
            if isinstance(n, ast.FunctionDef):
                self.local.setdefault(n.name, n)
            elif isinstance(n, ast.withitem) and n.optional_vars is not None:
                self.bind(n.optional_vars, n.context_expr)
            elif isinstance(n, ast.Assign) and len(n.targets) == 1:
                self.bind(n.targets[0], n.value)

    def threads(self, s, chain):
        """GIL advice on the thread-pool submissions in statement `s`'s own expressions."""
        base = math.prod(self.adv.trip(c) for c in chain)
        for part in ast.iter_child_nodes(s):
            if isinstance(part, (ast.stmt, ast.ExceptHandler)):
                continue
            for call, trip in self.adv.calls(part, base):
                for target, fan, pool, line in self.submitted(call, trip):
                    self.submission(call, target, fan, f"{pool} (line {line})")

    def submission(self, call, target, fan, pool):
        """GIL_THREADS or NOGIL_MISSING for callable `target` run `fan` times by `pool`."""
        if self.adv.measured:
            self.adv.submissions.add(_text(target))
        name, fn = self.target(target)
        if fn is None:
            return
        lam = isinstance(fn, ast.Lambda)
        body = self.adv.expr_cost(fn.body) if lam else self.adv.block_cost(fn.body)
        where = f"`{name}` submitted to {pool}, ~{fan} tasks"
        jit = None if lam else self.jitted(fn)
        if jit is False:
            self.adv.add(
                call, "NOGIL_MISSING", fan * body, f"{where}; numba without nogil=True"
            )
        elif jit is None and body >= PER_ITER and self.holds(fn, {name}):
            self.adv.add(
                call,
                "GIL_THREADS",
                fan * body,
                f"{where}; loops in Python, calls nothing known to release the GIL",
            )

    def bind(self, target, value):
        """Record `target` as naming the thread pool `value` constructs, if it does."""
        label, key = self.pool(value), _dotted(target)
        if label and key:
            self.pools[key] = (label, value.lineno)

    def pool(self, node):
        """The name of the thread pool that `node` constructs, else None."""
        if not isinstance(node, ast.Call):
            return None
        full = self.sc.res(node.func) or ""
        if full in THREAD_POOLS:
            return full.rsplit(".", 1)[-1]
        if full == "joblib.Parallel" and (
            _kw(node, "prefer") == "threads" or _kw(node, "backend") == "threading"
        ):
            return JOBLIB_THREADS
        return None

    def owner(self, node):
        """(pool name, line it is made on) of the thread pool `node` is or names."""
        label = self.pool(node)
        if label:
            return label, node.lineno
        return self.pools.get(_dotted(node), (None, 0))

    def submitted(self, call, trip):
        """(callable, times run, pool, pool line) of what `call` hands to threads, `call`
        itself running `trip` times."""
        f = call.func
        if self.sc.res(f) == "threading.Thread":
            for k in call.keywords:
                if k.arg == "target":
                    yield k.value, trip, "threading.Thread", call.lineno
            return
        label, line = self.owner(f)
        if label == JOBLIB_THREADS:
            for arg in call.args:
                for inner, times in self.adv.calls(arg, trip):
                    if self.sc.res(inner.func) == "joblib.delayed" and inner.args:
                        yield inner.args[0], times, label, line
            return
        if not (isinstance(f, ast.Attribute) and call.args):
            return
        if f.attr not in POOL_MAPS | POOL_CALLS:
            return
        label, line = self.owner(f.value)
        if label and label != JOBLIB_THREADS:
            if f.attr in POOL_MAPS and len(call.args) > 1:
                trip *= self.adv.iter_trip(call.args[1])
            yield call.args[0], trip, label, line

    def target(self, node):
        """(name, def or lambda) of the callable `node` when this module defines it, else
        (None, None)."""
        if (
            isinstance(node, ast.Call)
            and self.sc.res(node.func) == "functools.partial"
            and node.args
        ):
            node = node.args[0]
        if isinstance(node, ast.Lambda):
            return "<lambda>", node
        if isinstance(node, ast.Name):
            fn = self.local.get(node.id) or self.fns.get(node.id)
            if fn is not None:
                return node.id, fn
        name = _method(node)
        if name in self.fns:
            return name, self.fns[name]
        return None, None

    def jitted(self, fn):
        """None when numba does not compile `fn` in nopython mode, else whether it is
        compiled with ``nogil=True``."""
        for d in fn.decorator_list:
            call = d if isinstance(d, ast.Call) else None
            full = self.sc.res(call.func if call else d)
            if full not in ("numba.njit", "numba.jit"):
                continue
            if call and (_kw(call, "nopython") is False or _kw(call, "forceobj")):
                return None
            return bool(call and _kw(call, "nogil"))
        return None

    def releases(self, call):
        """Whether `call` releases the GIL while it runs."""
        full = self.sc.res(call.func) or ""
        head = full.split(".")[0]
        return (
            head in NOGIL_ROOTS
            or head in self.sc.roots
            or full in NOGIL_CALLS
            or self.adv.waits(call)
        )

    def holds(self, fn, seen):
        """Whether `fn` loops in Python and calls nothing that releases the GIL, following
        the module's own functions; `seen` holds the names already followed."""
        loops, releases = self.traits(fn, seen)
        return loops and not releases

    def traits(self, fn, seen):
        """(whether `fn` or a module function it calls loops, whether any of them calls
        something that releases the GIL)."""
        loops = False
        body = fn.body if isinstance(fn.body, list) else [fn.body]
        for n in (m for s in body for m in ast.walk(s)):
            loops = loops or isinstance(n, LOOPS)
            if not isinstance(n, ast.Call):
                continue
            if self.releases(n):
                return loops, True
            name = _method(n.func) or self.sc.res(n.func) or ""
            callee = self.fns.get(name)
            if callee is None or name in seen:
                continue
            seen.add(name)
            jit = self.jitted(callee)
            if jit:
                return loops, True
            more, releases = (
                (True, False) if jit is False else self.traits(callee, seen)
            )
            if releases:
                return loops, True
            loops = loops or more
        return loops, False


def _libs(texts):
    return [k for k in CONCURRENCY if any(k in t for t in texts)]


def scan(
    source,
    rel,
    cfg,
    libs=(),
    serial_cost=50_000,
    profile=None,
    keep_unprofiled=False,
    index=None,
):
    """Advice for one file's `source`."""
    try:
        tree = parse_source(source, rel)
    except SyntaxError:
        return []
    return trace_loops(
        tree,
        rel,
        cfg,
        vectorize.scopes(tree, cfg),
        None,
        libs,
        serial_cost,
        profile,
        keep_unprofiled,
        index,
    )


def trace_loops(
    tree,
    rel,
    cfg,
    scopes,
    trace,
    libs=(),
    serial_cost=50_000,
    profile: Profile | None = None,
    keep_unprofiled=False,
    index=None,
):
    """Return unranked advice and optionally record decisions keyed by loop node."""
    defs, fns = function_index(tree)
    ctx = {
        "trace": trace,
        "defs": defs,
        "fns": fns,
        "min_trip": cfg.vectorize_min_trip,
        "libs": list(libs),
        "profile": profile,
        "keep_unprofiled": keep_unprofiled,
        "serial_cost": serial_cost,
    }
    out = []
    profile_path = rel
    if profile and rel.startswith("../"):
        profile_path = (cfg.base / rel).resolve().as_posix()
    scopes = tuple(scopes)
    fields = _sequence_fields(tree, scopes)
    if index:
        helpers = index.helpers(rel, tree, scopes)
    else:
        helpers = hotspots.result_helpers(scopes) if profile else {}
    for qual, fn, sc in scopes:
        key = (profile_path, "<module>", 1, 1)
        if profile and fn is not None:
            first = min([d.lineno for d in fn.decorator_list] + [fn.lineno])
            key = (profile_path, fn.name, first, fn.lineno)
        measured = profile.find(*key) if profile else None
        if fn is not None and hasattr(profile, "observe"):
            profile.observe(rel, qual, fn, measured)
        ctx["edges"] = profile.edges(*key) if measured else {}
        advisor = _Advisor(sc, rel, qual, ctx, measured, fields.get(fn, ()))
        items = advisor.run()
        if measured and fn is not None:
            evidence = hotspots.Evidence(rel, qual, measured, ctx["edges"], cfg)
            evidence.extend(
                items,
                fn,
                sc,
                profile,
                helpers,
                advisor.submissions,
                advisor.covered_edges,
            )
        if measured and hasattr(profile, "locations"):
            profile.bind(key, (rel, qual))
        out += items
    return out


def _auxiliary(path, cfg):
    """Match test and script patterns relative to nested project roots."""
    parts = path.split("/")
    return any(cfg.wide("/".join(parts[i:])) for i in range(len(parts)))


def advise(
    files,
    cfg,
    top=20,
    min_score=hotspots.DEFAULT_MIN_SCORE,
    kinds=(),
    profile=None,
    keep_unprofiled=False,
    per_kind=None,
):
    """The `top` advice items of `files` scoring at least `min_score`, best first. With a
    `profile` (a `Profile`), scores come from measured time and functions that never ran
    are dropped, unless `keep_unprofiled`."""
    if profile and hasattr(profile, "locations"):
        profile.locations.clear()
    parsed = [(text, rel) for rel, text in vectorize.read_sources(files, cfg)]
    libs = _libs([text for text, _ in parsed])
    index = result_index.ResultIndex(parsed, cfg) if profile else None
    found = []
    for text, rel in parsed:
        found += scan(
            text,
            rel,
            cfg,
            libs,
            profile=profile,
            keep_unprofiled=keep_unprofiled,
            index=index,
        )
    duration = max(1, getattr(profile, "duration", 0))
    relative = 10 ** (min(min_score, hotspots.DEFAULT_MIN_SCORE) / 10) - 1
    slice_floor = round(10 * math.log10(1 + max(0, relative) * duration), 1)
    found = [
        a
        for a in found
        if a.score >= min_score
        and (
            a.kind not in {"SLICED_RESULT", "REDUCED_RESULT"} or a.score >= slice_floor
        )
        and (not kinds or a.kind in kinds)
        and cfg.includes(a.path, a.line)
    ]
    if profile and hasattr(profile, "locations"):
        found = profile.collapse(found)
    auxiliary = set()
    if profile is None:
        auxiliary = {path for path in {a.path for a in found} if _auxiliary(path, cfg)}
        if per_kind is None and len(kinds) != 1:
            per_kind = (top + 1) // 2
    found.sort(
        key=lambda a: (
            a.path in auxiliary,
            a.kind in {"DEPENDENCY", "ALLOCATION", "CALL_COST"},
            -a.score,
            a.path,
            a.line,
        )
    )
    if per_kind:
        counts = Counter()
        limited = []
        for item in found:
            if counts[item.kind] < per_kind:
                limited.append(item)
                counts[item.kind] += 1
        found = limited
    return found[:top] if top else found
