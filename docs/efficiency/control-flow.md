# Loop structure and control flow

The [scope pass manager](vectorize.md#analysis-passes) provides three cached
queries. The static scans share the first. The others run on demand, including
during corpus validation. They do not change gate decisions or advice scores.

| Query | Result |
|---|---|
| `scope.iterations()` | Synchronous loop nodes in breadth-first order with their [iteration descriptions](../../src/pysayme/iteration.py) |
| `scope.graph()` | [Control-flow graph](../../src/pysayme/controlflow.py), statement entry blocks and loop regions |
| `scope.flow()` | [Dataflow facts](../../src/pysayme/dataflow.py) for a complete graph |

The iteration description retains the original AST, ordered target names,
input expressions, explicit bounds and zip strictness. Recognized forms include
`range`, `enumerate`, `zip`, `.items()`, `sorted`, `reversed`, direct iteration and
`while`. An opaque call still has a loop header, target and exits. Recognizing
syntax establishes no purity, type, aliasing or iteration-count guarantees.

## Reading a graph

```python
graph = scope.graph()
if graph.complete:
    facts = scope.flow()
    for node, loop in graph.loops.items():
        if loop.header in facts.reachable:
            for name in loop.iteration.targets:
                print(node.lineno, name, facts.reaching(loop.header, name))
```

A block represents one evaluation step. Block numbers index `blocks`, `succ`
and `pred`. Use `starts[stmt]` for the first step of a statement. Blocks
are allocated backwards from continuations, so numeric order has no execution
meaning. Each region contains its header and body, including nested loops.
Its `parent` is the enclosing active loop node. `backedges` lists predecessor
blocks inside the region and `exits` lists source and destination pairs crossing
out of it. Structural edges can be unreachable.

A `for` evaluates its iterable once. One header edge binds the target and enters
the body. The exhaustion edge reaches the optional `else` without binding the
target. A `while` retests its condition on each visit. A `continue` returns to
the active header and a `break` skips that loop's `else`. Inside an inner loop's
`else`, the outer loop owns any jumps. Explicit returns and raises lead to the
scope exit. Conditions model short-circuit evaluation, conditional expressions
and chained comparisons. Eager comprehensions hide their local targets and
evaluate the first iterable in the enclosing scope.

## Interpreting facts

- `reaching(block, name)` returns definitions that may reach block entry.
  Parameters are defined at scope entry. An empty set can mean an external
  or unbound name. A single reaching definition alone does not prove the name
  was assigned on every path.
- `uses(block, name)` returns reads reached by a definition at the block,
  including subsequent iterations. `live_in` and `live_out` test whether the
  value may be read before another write.
- `dominates(a, b)` checks whether every modeled entry path to reachable
  block `b` visits `a`. The solver propagates definitions forward, read sites
  backward and possible bypass paths forward using integer bitsets and a
  worklist. Only new facts propagate. Cycles require no iteration limit.

The graph models lexical name access and ordinary control transfers. It
does not infer implicit exceptions, effects inside callees, object mutation,
or runtime feasibility of every edge. It cannot by itself prove safe code
motion. Unsupported statements and expressions, including exception handlers,
context managers, nested definitions, lambdas, suspension and deferred
generators, mark the graph incomplete. Inspect `graph.unsupported` for the AST
kinds. The iteration inventory remains available. Requesting dataflow on an
incomplete graph raises `ValueError`.
