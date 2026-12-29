# Loop structure and control flow

The [scope pass manager](vectorize.md#analysis-passes) provides these cached
queries. The scans share iteration descriptions. Other queries run on demand.
The advisor uses container origins and effects for list scans and concurrency
recommendations. The vectorization gate does not depend on these queries.

| Query | Result |
|---|---|
| `scope.iterations()` | Synchronous loop nodes in breadth-first order with their [iteration descriptions](../../src/pysayme/iteration.py) |
| `scope.graph()` | [Control-flow graph](../../src/pysayme/controlflow.py), statement entry blocks and loop regions |
| `scope.flow()` | [Dataflow facts](../../src/pysayme/dataflow.py) for a complete graph |
| `scope.scalar_hints()` | [Scalar annotations](../../src/pysayme/annotations.py) by reachable name load |
| `scope.library_calls()` | [Resolved library targets](../../src/pysayme/callfacts.py), return kinds and protocol requirements |
| `scope.call_effects()` | Call summaries refined with container origins |
| `scope.origins()` | [Container allocation sites](../../src/pysayme/origins.py) by reachable name load |
| `scope.effects(loop)` | [Effects](../../src/pysayme/effects.py) and explicit dependencies of repeated steps |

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

## Advisory facts

`tools/numerical_baseline.py --flow` reports `scalar_reads` across functions
containing loops and `dependencies` once per loop. A direct `int`, `float` or
`bool` parameter annotation follows simple name copies when all incoming paths
supply the same hint. A possibly unbound read, conflicting definition or incomplete
graph suppresses the hint. Imports and module bindings can obscure builtin
spellings. Nested scopes and runtime rebinding may also change their meaning.
These hints never establish an exact runtime type or exclude overloaded operators.

Effects cover the target or condition and body. Initial iterable evaluation and
the loop's own `else` run outside the repeated steps. Memory roots describe
syntax and may alias. Calls without effect summaries, including I/O and random number generation, remain
unresolved. `may_raise` includes implicit iteration and name access.

- `carried` means a local write can reach a backedge and a subsequent iteration
  can read that name before overwriting it.
- `shared-write` means the loop can append to a list or assign an item in a
  list or dictionary allocated outside its repeated steps. A carried name
  takes precedence. This classification does not establish a read dependency.
- `unknown` includes incomplete graphs, unreachable headers, unresolved calls, explicit
  control transfers, unresolved mutations and other memory accesses.
- `independent` means no explicit dependency was found in the model. Implicit
  exceptions and operator dispatch can still prevent motion or reordering.

### Container aliases and calls

The same copy analysis tracks scalar annotations and container allocations.
These include list, dictionary and set literals, comprehensions and the normal returns of
`list`, `sorted`, `dict` and `set`. A load must resolve to one allocation site along every incoming
path. A site within a loop can create a different object on each iteration.
An unknown origin implies no separation guarantee.

[Container effects](../../src/pysayme/containers.py) distinguish list
`append(value)`, zero-argument shallow copies and dictionary view methods.
An append writes the list and can retain the argument. Evaluating that
argument can have separate effects. Other calls remain unresolved, including
methods with ambiguous receivers, argument unpacking or unsupported signatures.
The inventory counts calls per loop, so nested calls can contribute to more
than one loop summary.

The [standard library model](../../src/pysayme/library.py) covers selected
builtins and math functions. It assumes ordinary imports and no runtime
replacement of library symbols. Resolution covers module code, top-level
functions and methods of top-level classes. Nested functions, wildcard
imports and ambiguous bindings suppress resolution. A known return kind
can coexist with unresolved effects. For example, `sorted(xs)` returns a
fresh list on success but may call arbitrary comparison methods. A later
`len` on that list reads its length without user dispatch.

Numeric dispatch uses builtin scalar literals, the results of selected
builtins such as `int` and `len`, and simple `range` targets. The analysis
follows copies through agreeing reaching definitions and applies the
[numeric operator rules](../../src/pysayme/numeric.py) to argument expressions.
For example, in `range(len(items))` the outer call receives an integer even
when the inner length operation has unknown effects. Annotations alone
cannot discharge a protocol.

The advisor uses container origins to identify linear membership scans through
aliases. It withholds parallel and concurrent advice when an outer list used
for append also appears elsewhere in the repeated steps or is the loop's
direct iterable. This guard is conservative about extra references. Indirect
aliases through object fields, views and arbitrary callees remain unmodeled.
