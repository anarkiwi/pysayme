"""Intraprocedural facts for block graphs with reads preceding writes.

Each transfer propagates a set of sites across the graph. A definition reaches
forward until overwritten. A read reaches backward until its defining write.
A block fails to dominate wherever some path from entry bypasses that block.
"""

from collections import defaultdict, deque
from collections.abc import Mapping
from types import MappingProxyType
from typing import NamedTuple


def _postorder(entry, succ):
    """Iterative DFS from entry, including reachable cycles with no exit."""
    seen = {entry}
    stack = [(entry, iter(succ[entry]))]
    order = []
    while stack:
        block, edges = stack[-1]
        for target in edges:
            if target not in seen:
                seen.add(target)
                stack.append((target, iter(succ[target])))
                break
        else:
            order.append(block)
            stack.pop()
    return order


def _propagate(order, edges, gen, kill):
    """Union at joins. Each site crosses a given edge at most once."""
    queue = deque(order)
    reachable = frozenset(queue)
    pending = set(queue)
    incoming = [0] * len(edges)
    outgoing = [0] * len(edges)
    while queue:
        block = queue.popleft()
        pending.remove(block)
        facts = gen[block] | (incoming[block] & ~kill[block])
        added = facts & ~outgoing[block]
        if added:
            outgoing[block] = facts
            for target in edges[block]:
                if target in reachable and added & ~incoming[target]:
                    incoming[target] |= added
                    if target not in pending:
                        queue.append(target)
                        pending.add(target)
    return tuple(incoming), tuple(outgoing)


class _Sites(NamedTuple):
    """One bit for each distinct (block, name) site."""

    owners: tuple[int, ...]
    masks: Mapping[str, int]

    def select(self, bits, name):
        selected = bits & self.masks.get(name, 0)
        blocks = set()
        while selected:
            index = selected.bit_length() - 1
            blocks.add(self.owners[index])
            selected ^= 1 << index
        return frozenset(blocks)


def _sites(blocks, field):
    owners, gen = [], []
    masks = defaultdict(int)
    for index, block in enumerate(blocks):
        bits = 0
        for name in getattr(block, field):
            bit = 1 << len(owners)
            owners.append(index)
            masks[name] |= bit
            bits |= bit
        gen.append(bits)
    kill = [sum(masks.get(name, 0) for name in block.writes) for block in blocks]
    return _Sites(tuple(owners), MappingProxyType(dict(masks))), gen, kill


class Facts(NamedTuple):
    """Definitions, their uses, liveness and dominance on paths from entry."""

    reachable: frozenset[int]
    bypass: tuple[int, ...]
    definitions: _Sites
    reads: _Sites
    arriving: tuple[int, ...]
    after: tuple[int, ...]
    blocks: tuple

    def dominates(self, a, b):
        """Does every path to reachable block b visit a?"""
        return b in self.reachable and not self.bypass[b] & (1 << a)

    def reaching(self, block, name):
        """Blocks whose writes to name may reach the entry of block."""
        return self.definitions.select(self.arriving[block], name)

    def uses(self, block, name):
        """Blocks that may read the value written to name by block."""
        if name not in self.blocks[block].writes:
            return frozenset()
        return self.reads.select(self.after[block], name)

    def live_in(self, block, name):
        step = self.blocks[block]
        return block in self.reachable and (
            name in step.reads
            or (name not in step.writes and self.live_out(block, name))
        )

    def live_out(self, block, name):
        return bool(self.after[block] & self.reads.masks.get(name, 0))


def analyze(graph):
    """Compute fixed points only where all control transfers are represented."""
    if not graph.complete:
        raise ValueError("incomplete control-flow graph")
    blocks = graph.blocks
    order = _postorder(graph.entry, graph.succ)
    definitions, gen, kill = _sites(blocks, "writes")
    arriving, _ = _propagate(reversed(order), graph.succ, gen, kill)
    reads, gen, kill = _sites(blocks, "reads")
    after, _ = _propagate(order, graph.pred, gen, kill)

    # At entry every block except entry can be bypassed. Visiting a block
    # removes its own bit from the set of blocks the path has avoided.
    seed = [0] * len(blocks)
    seed[graph.entry] = ((1 << len(blocks)) - 1) ^ (1 << graph.entry)
    visited = [1 << i for i in range(len(blocks))]
    _, bypass = _propagate(reversed(order), graph.succ, seed, visited)
    return Facts(
        frozenset(order),
        bypass,
        definitions,
        reads,
        arriving,
        after,
        blocks,
    )
