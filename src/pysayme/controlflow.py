"""Normal execution paths and explicit exits of a single Python scope.

Successors are ordered true then false for tests, item then exhaustion for
iterator headers. Each suite is built backwards from its continuation.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from types import MappingProxyType
from typing import NamedTuple

from . import callfacts, dataflow, effects, iteration, origins, veclive
from .annotations import infer
from .passes import PassManager, analysis
from .vecexpr import _dotted, _own


class Block(NamedTuple):
    """One evaluation step. Names describe local bindings, not memory effects."""

    node: ast.AST | None
    kind: str
    reads: frozenset[str]
    writes: frozenset[str]


class Loop(NamedTuple):
    """Blocks from header through body, excluding iterable evaluation and else."""

    iteration: iteration.Iteration
    parent: ast.For | ast.While | None
    header: int
    blocks: range
    backedges: tuple[int, ...]
    exits: tuple[tuple[int, int], ...]


class Graph(NamedTuple):
    """Statement entry points and block edges indexed by scope-local integers."""

    blocks: tuple[Block, ...]
    succ: tuple[tuple[int, ...], ...]
    pred: tuple[tuple[int, ...], ...]
    entry: int
    exit: int
    starts: Mapping[ast.stmt, int]
    loops: Mapping[ast.stmt, Loop]
    unsupported: frozenset[str]

    @property
    def complete(self):
        return not self.unsupported


class FlowScope(veclive.Bindings):
    """Lazy structural and dataflow passes shared by the static checks."""

    def __init__(self, aliases, params, body):
        super().__init__(params, body)
        self.al = aliases
        self.call_environment = ({"*"}, {})
        self.module_bindings = frozenset()
        self.passes = PassManager()
        self.parameters = tuple(p.arg for p in self.params)

    def res(self, node):
        d = _dotted(node)
        if not d:
            return None
        head, _, rest = d.partition(".")
        full = self.al.get(head, head)
        return f"{full}.{rest}" if rest else full

    @analysis
    def nodes(self):
        return tuple(_own(self.body))

    @analysis
    def iterations(self):
        return MappingProxyType(
            {
                n: iteration.describe(n, self)
                for n in self.nodes()
                if isinstance(n, (ast.For, ast.While))
            }
        )

    @analysis
    def graph(self, profile=False):
        return _Builder(self.iterations(), profile).build(self.body, self.parameters)

    @analysis
    def flow(self):
        return dataflow.analyze(self.graph())

    @analysis
    def scalar_hints(self):
        return infer(self)

    @analysis
    def library_calls(self):
        return callfacts.infer(self)

    @analysis
    def call_effects(self):
        calls = self.library_calls()
        if not calls:
            return calls
        return callfacts.refine(calls, self.origins(), origins.numeric(self, calls))

    @analysis
    def origins(self):
        return origins.infer(self)

    @analysis
    def effects(self, loop):
        return effects.summarize(self, loop)


def _plain_definition(node):
    """A function binding whose header evaluates no calls in the enclosing scope."""
    return not node.decorator_list and all(
        isinstance(part, (ast.arguments, ast.arg, ast.Name, ast.Load, ast.Constant))
        for child in ast.iter_child_nodes(node)
        if not isinstance(child, ast.stmt)
        for part in ast.walk(child)
    )


class _Builder:
    """Allocate blocks for each structured region in a contiguous interval."""

    def __init__(self, iterations, profile):
        self.profile = profile
        self.iterations = iterations
        self.blocks, self.edges = [], []
        self.starts, self.regions = {}, {}
        self.unsupported = set()
        self.hidden = frozenset()
        self.exit = self.add(None, "exit")

    def add(self, node, kind, *edges, reads=(), writes=()):
        self.blocks.append(Block(node, kind, frozenset(reads), frozenset(writes)))
        self.edges.append(edges)
        return len(self.blocks) - 1

    def build(self, body, parameters):
        start = self.suite(body, self.exit, None)
        entry = self.add(None, "entry", start, writes=parameters)
        pred = [[] for _ in self.blocks]
        for src, edges in enumerate(self.edges):
            for dest in edges:
                pred[dest].append(src)
        loops = {}
        for node, (parent, region) in self.regions.items():
            header = region.start
            back = tuple(b for b in pred[header] if b in region)
            exits = tuple(
                (b, d) for b in region for d in self.edges[b] if d not in region
            )
            loops[node] = Loop(
                self.iterations[node], parent, header, region, back, exits
            )
        return Graph(
            tuple(self.blocks),
            tuple(self.edges),
            tuple(map(tuple, pred)),
            entry,
            self.exit,
            MappingProxyType(self.starts),
            MappingProxyType(loops),
            frozenset(self.unsupported),
        )

    def suite(self, stmts, after, active):
        for stmt in reversed(stmts):
            after = self.statement(stmt, after, active)
            self.starts[stmt] = after
        return after

    def loop(self, node, after, active):
        exhausted = self.suite(node.orelse, after, active)
        header = self.add(node, "header")
        body = self.suite(node.body, header, (node, header, after))
        if isinstance(node, ast.For):
            self.edges[header] = (self.store(node.target, body), exhausted)
        else:
            self.edges[header] = (self.expr(node.test, body, exhausted),)
        self.regions[node] = (
            active[0] if active else None,
            range(header, len(self.blocks)),
        )
        if isinstance(node, ast.For):
            return self.expr(node.iter, header)
        return header

    def statement(self, stmt, after, active):
        # pylint: disable=too-many-return-statements,too-many-branches
        match stmt:
            case ast.For() | ast.While():
                return self.loop(stmt, after, active)
            case ast.With() if self.profile:
                after = self.suite(stmt.body, after, active)
                for item in reversed(stmt.items):
                    if item.optional_vars:
                        after = self.store(item.optional_vars, after)
                    after = self.expr(item.context_expr, after)
                return after
            case ast.If():
                yes = self.suite(stmt.body, after, active)
                no = self.suite(stmt.orelse, after, active)
                return self.expr(stmt.test, yes, no)
            case ast.Break() | ast.Continue() if active:
                dest = active[2] if isinstance(stmt, ast.Break) else active[1]
                return self.add(stmt, "jump", dest)
            case ast.Return() | ast.Raise():
                end = self.add(
                    stmt,
                    "return" if isinstance(stmt, ast.Return) else "raise",
                    self.exit,
                )
                return self.sequence(ast.iter_child_nodes(stmt), end)
            case ast.Assert():
                fail = self.expr(stmt.msg, self.add(stmt, "raise", self.exit))
                return self.expr(stmt.test, after, fail)
            case ast.Assign():
                for target in reversed(stmt.targets):
                    after = self.store(target, after)
                return self.expr(stmt.value, after)
            case ast.AnnAssign() if stmt.value is not None:
                return self.expr(stmt.value, self.store(stmt.target, after))
            case ast.AugAssign():
                if isinstance(stmt.target, ast.Name):
                    after = self.store(stmt.target, after)
                return self.expr(stmt.target, self.expr(stmt.value, after))
            case ast.Expr():
                return self.expr(stmt.value, self.add(stmt, "expr", after))
            case (
                ast.FunctionDef() | ast.AsyncFunctionDef()
            ) if self.profile and _plain_definition(stmt):
                return self.add(stmt, "bind", after, writes=(stmt.name,))
            case ast.Pass():
                return self.add(stmt, "pass", after)
            case ast.Import() | ast.ImportFrom() if all(
                a.name != "*" for a in stmt.names
            ):
                names = (a.asname or a.name.split(".")[0] for a in stmt.names)
                return self.add(stmt, "import", after, writes=names)
            case _:
                return self.opaque(stmt, after)

    def opaque(self, node, after):
        self.unsupported.add(type(node).__name__)
        return self.add(node, "opaque", after)

    def store(self, target, after):
        if isinstance(target, ast.Name):
            return self.add(target, "bind", after, writes=(target.id,))
        if isinstance(target, (ast.List, ast.Tuple)):
            for child in reversed(target.elts):
                after = self.store(child, after)
            return after
        if isinstance(target, ast.Starred):
            return self.store(target.value, after)
        return self.expr(target, after)

    def sequence(self, children, after):
        for child in reversed(tuple(children)):
            after = self.expr(child, after)
        return after

    def expr(self, node, yes, no=None):
        """Evaluate for value (one continuation) or truth (two continuations)."""
        # pylint: disable=too-many-return-statements,too-many-branches
        if node is None:
            return yes
        if isinstance(node, ast.BoolOp):
            tail = self.expr(node.values[-1], yes, no)
            for child in reversed(node.values[:-1]):
                if isinstance(node.op, ast.And):
                    tail = self.expr(child, tail, yes if no is None else no)
                else:
                    tail = self.expr(child, yes, tail)
            return tail
        if isinstance(node, ast.IfExp):
            return self.expr(
                node.test,
                self.expr(node.body, yes, no),
                self.expr(node.orelse, yes, no),
            )
        if no is not None:
            if isinstance(node, ast.Constant):
                return yes if node.value else no
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                return self.expr(node.operand, no, yes)
        if isinstance(node, ast.Compare):
            return self.compare(node, yes, no)
        dest = yes if no is None else self.add(node, "test", yes, no)
        if isinstance(node, ast.Name):
            return (
                dest
                if node.id in self.hidden
                else self.add(node, "read", dest, reads=(node.id,))
            )
        if isinstance(node, ast.NamedExpr):
            return self.expr(node.value, self.store(node.target, dest))
        if isinstance(node, ast.Dict):
            return self.sequence(
                (expr for pair in zip(node.keys, node.values) for expr in pair), dest
            )
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
            return self.comprehension(node, dest)
        if isinstance(
            node, (ast.Await, ast.Yield, ast.YieldFrom, ast.Lambda, ast.GeneratorExp)
        ):
            return self.opaque(node, dest)
        return self.sequence(ast.iter_child_nodes(node), dest)

    def compare(self, node, yes, no):
        """Only successful comparisons evaluate the next operand in a chain."""
        tail = yes
        for i in reversed(range(len(node.comparators))):
            if no is not None or i < len(node.comparators) - 1:
                tail = self.add(node, "test", tail, yes if no is None else no)
            tail = self.expr(node.comparators[i], tail)
        return self.expr(node.left, tail)

    def comprehension(self, node, after):
        """Only the first iterable is evaluated outside the implicit scope."""
        clauses = node.generators
        if any(g.is_async for g in clauses):
            return self.opaque(node, after)
        outer = self.hidden
        self.hidden = outer.union(
            n.id
            for g in clauses
            for n in ast.walk(g.target)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        )
        headers = [self.add(g, "header") for g in clauses]
        items = (
            (node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,)
        )
        body = self.sequence(items, headers[-1])
        for i in reversed(range(len(clauses))):
            clause, header = clauses[i], headers[i]
            for test in reversed(clause.ifs):
                body = self.expr(test, body, header)
            body = self.expr(clause.target, body)
            self.edges[header] = (body, headers[i - 1] if i else after)
            if not i:
                self.hidden = outer
            body = self.expr(clause.iter, header)
        return body
