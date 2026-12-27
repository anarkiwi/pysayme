"""What binds a scope's names, and whether one may be read after a loop is done.

`live` follows what can run next: the statements after the loop, those after each
statement around it, and the next pass of each loop around it. Where it cannot tell,
the name may be read. `Bindings` counts what assigns each name of a scope.
"""

# pylint: disable=too-many-return-statements

from __future__ import annotations

import ast
from collections import Counter, defaultdict

from .extract import SCOPES
from .vecexpr import _own

READ, WRITE = "read", "write"
_LOOPS = (ast.For, ast.AsyncFor, ast.While)
_COMPS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_BLOCKS = ("body", "orelse", "finalbody")


def _binds(target, name):
    return any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(target))


def loads(node, name):
    """Whether evaluating `node` in this scope reads `name`.

    A comprehension that binds the name reads the outer one only in its first
    iterable; a nested def or lambda reads when it is called, which `free` answers."""
    if node is None or isinstance(node, SCOPES):
        return False
    if isinstance(node, ast.Name):
        return node.id == name and isinstance(node.ctx, ast.Load)
    if isinstance(node, _COMPS) and any(
        _binds(g.target, name) for g in node.generators
    ):
        return loads(node.generators[0].iter, name)
    return any(loads(child, name) for child in ast.iter_child_nodes(node))


def free(scope, name):
    """Whether nested scope `scope` (a def, class or lambda), or one inside it, reads
    `name` from outside itself."""
    args = getattr(scope, "args", None)
    params = {a.arg for a in ast.walk(args) if isinstance(a, ast.arg)} if args else ()
    own = list(_own(scope.body if isinstance(scope.body, list) else [scope.body]))
    declared = {
        x for n in own if isinstance(n, (ast.Global, ast.Nonlocal)) for x in n.names
    }
    names = [n for n in own if isinstance(n, ast.Name) and n.id == name]
    bound = name in params or any(not isinstance(n.ctx, ast.Load) for n in names)
    if bound and name not in declared and not isinstance(scope, ast.ClassDef):
        return False
    return bool(names) or any(free(n, name) for n in own if isinstance(n, SCOPES))


def first(stmts, name):
    """What running `stmts` does to `name` first.

    `READ` if it may read the value the name has on entry, `WRITE` if every path
    assigns the name (or leaves the function) before any read, else None. After a
    ``break`` or ``continue`` an assignment no longer lies on every path."""
    jumped = False
    for s in stmts:
        got = _first(s, name)
        if got == READ or (got == WRITE and not jumped):
            return got
        jumped = jumped or any(
            isinstance(n, (ast.Break, ast.Continue)) for n in _own([s])
        )
    return None


def _first(s, name):
    if isinstance(s, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = s.targets if isinstance(s, ast.Assign) else [s.target]
        if loads(s.value, name) or any(loads(t, name) for t in targets):
            return READ
        if s.value is None or not any(
            _binds(t, name)
            for t in targets
            if not isinstance(t, (ast.Subscript, ast.Attribute))
        ):
            return None
        return READ if isinstance(s, ast.AugAssign) else WRITE
    if isinstance(s, (ast.Return, ast.Raise)):
        return READ if loads(s, name) else WRITE
    if isinstance(s, ast.If):
        if loads(s.test, name):
            return READ
        arms = {first(s.body, name), first(s.orelse, name)}
        return READ if READ in arms else WRITE if arms == {WRITE} else None
    if isinstance(s, _LOOPS):
        head = s.test if isinstance(s, ast.While) else s.iter
        if loads(head, name) or first(s.orelse, name) == READ:
            return READ
        if not isinstance(s, ast.While) and _binds(s.target, name):
            return None
        return READ if first(s.body, name) == READ else None
    if isinstance(s, (ast.With, ast.AsyncWith)):
        if any(loads(item, name) for item in s.items):
            return READ
        if any(i.optional_vars and _binds(i.optional_vars, name) for i in s.items):
            return WRITE
        return first(s.body, name)
    return READ if loads(s, name) else None


def _path(stmts, loop):
    """``[(owner, block, index), ...]`` from `stmts` down to `loop`: each block that
    holds it, where in the block, and the statement the block is part of (None for
    `stmts`)."""
    for k, s in enumerate(stmts):
        if s is loop:
            return [(None, stmts, k)]
        if isinstance(s, SCOPES):
            continue
        blocks = [getattr(s, f, []) for f in _BLOCKS]
        blocks += [h.body for h in getattr(s, "handlers", [])]
        blocks += [c.body for c in getattr(s, "cases", [])]
        for block in blocks:
            below = _path(block, loop)
            if below:
                below[0] = (s, *below[0][1:])
                return [(None, stmts, k)] + below
    return None


def live(body, loop, name, at_end=False):
    """Whether `name` may be read after statement `loop` of scope `body` is done and
    before it is assigned again. `at_end` is the answer where the body ends first."""
    if any(free(n, name) for n in _own(body) if isinstance(n, SCOPES)):
        return True
    path = _path(body, loop)
    if path is None:
        return True
    for owner, block, k in reversed(path):
        got = first(block[k + 1 :], name)
        if got:
            return got == READ
        if isinstance(owner, _LOOPS):
            again = not isinstance(owner, ast.While) and _binds(owner.target, name)
            if (
                (isinstance(owner, ast.While) and loads(owner.test, name))
                or (not again and first(owner.body, name) == READ)
                or first(owner.orelse, name) == READ
            ):
                return True
        elif owner is not None and not isinstance(owner, (ast.If, ast.With)):
            if any(loads(n, name) for n in ast.walk(owner) if n is not loop):
                return True
    return at_end


class Bindings:
    """What binds each name of one function's (or module's) body."""

    def __init__(self, params, body):
        self.params = list(params)
        self.body = list(body)
        self.local = False  # a function's scope: no other code reads its names
        self.binds = Counter(p.arg for p in self.params)
        self.looped, self.values = set(), defaultdict(list)
        self.shared = {
            name
            for n in ast.walk(ast.Module(self.body, []))
            if isinstance(n, (ast.Global, ast.Nonlocal))
            for name in n.names
        }
        self._bind(self.body, False)

    def _bind(self, nodes, looped):
        """Count what binds each name of this scope, and note the names bound inside
        a loop and the value of each plain assignment."""
        for n in nodes:
            if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
                self.binds[n.id] += 1
                if looped:
                    self.looped.add(n.id)
            elif isinstance(n, SCOPES):
                self.binds[getattr(n, "name", "")] += 1
                continue
            if isinstance(n, ast.Assign) and len(n.targets) == 1:
                if isinstance(n.targets[0], ast.Name):
                    self.values[n.targets[0].id].append(n.value)
            self._bind(ast.iter_child_nodes(n), looped or isinstance(n, _LOOPS))

    def single(self, name):
        """Whether one statement of this scope, and no other scope, binds `name`."""
        return self.binds[name] == 1 and name not in self.shared

    def once(self, name):
        """Whether `name` is bound exactly once whenever the scope runs: a parameter
        nothing rebinds, or one binding outside every loop."""
        return self.single(name) and name not in self.looped

    def made(self, name, test):
        """Whether every binding of `name` is an assignment of a value `test` takes."""
        vals = self.values[name]
        return (
            bool(vals)
            and len(vals) == self.binds[name]
            and name not in self.shared
            and all(test(v) for v in vals)
        )

    def dead(self, loop, name, exported=False):
        """Whether nothing reads `name` once `loop` is done, so a rewrite need not
        leave it as the loop does. `exported` says a module's name is read by what
        imports the module."""
        return name not in self.shared and not live(
            self.body, loop, name, exported and not self.local
        )
