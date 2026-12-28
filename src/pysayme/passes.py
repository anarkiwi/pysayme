"""Demand-driven analysis passes for a single immutable input."""

import ast
from collections import Counter, deque
from functools import wraps
from time import perf_counter_ns

LOOPS = (ast.For, ast.While, ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)


class PassManager:
    """Cache method results on their owner, keyed by pass and positional arguments."""

    def __init__(self):
        self._results = {}
        self._active = set()
        self.runs = Counter()
        self.hits = Counter()
        self.elapsed_ns = Counter()

    def stats(self):
        """Calls, cache hits and inclusive execution time in ns by pass name."""
        return {
            name: (runs, self.hits[name], self.elapsed_ns[name])
            for name, runs in self.runs.items()
        }

    def run(self, fn, owner, args):
        key = fn, args
        if key in self._results:
            self.hits[fn.__name__] += 1
            return self._results[key]
        if key in self._active:
            raise RuntimeError(f"Cyclic analysis dependency in {fn.__qualname__}")
        self._active.add(key)
        start = perf_counter_ns()
        try:
            result = fn(owner, *args)
            self._results[key] = result
            return result
        finally:
            self.elapsed_ns[fn.__name__] += perf_counter_ns() - start
            self.runs[fn.__name__] += 1
            self._active.remove(key)


def analysis(fn):
    """Run a method once per argument tuple in the instance's pass manager."""

    @wraps(fn)
    def request(self, *args):
        return self.passes.run(fn, self, args)

    return request


def function_index(tree):
    """Index the first synchronous definition and last loop flag per name in BFS order."""
    functions, parents, looping = {}, {}, set()
    queue = deque([(tree, None)])
    while queue:
        node, owner = queue.popleft()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if isinstance(node, ast.FunctionDef):
                functions.setdefault(node.name, node)
            parents[node] = owner
            owner = node
        elif owner is not None and isinstance(node, LOOPS):
            looping.add(owner)
        for child in ast.iter_child_nodes(node):
            queue.append((child, owner))
    for fn in reversed(parents):
        if fn in looping and parents[fn] is not None:
            looping.add(parents[fn])
    return {fn.name: fn in looping for fn in parents}, functions
