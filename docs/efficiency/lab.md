# Compiler experiments

The development lab separates source collection, representation choice and
MLIR pass experiments. It runs from the repository root. Install the optional
lab group for xDSL, DuckDB and [Stoneburner MLIR](https://github.com/anarkiwi/stoneburner-mlir), then build the [MLIR image](../../tools/mlir/Dockerfile).

```sh
uv sync --group dev --group lab
docker build -t pysayme-mlir:19 tools/mlir
source .venv/bin/activate
python -m tools.lab extract tools/lab/corpus.toml
python -m tools.lab lower
python -m tools.lab audit
python -m tools.lab --opt docker design --verify-ir
python -m tools.lab --opt docker usefulness
python -m tools.lab represent
python -m tools.lab guards
python -m tools.lab --opt docker trial scalar canonicalize cse loop-invariant-code-motion
python -m tools.lab --opt docker trial index canonicalize cse
python -m tools.lab --opt docker trial fold canonicalize
python -m tools.lab --opt docker trial affine affine-parallelize
```

The default executable is local `mlir-opt-19`. Give `--work DIR` before each
command to select a different experiment directory. Extraction creates
`build/lab/facts` once and refuses to overwrite it. Lowering replays that
snapshot and writes `train.json` and `holdout.json` with IR, per-loop exclusions,
expectations and whole-program regression verdicts. Trial runs only the training
split. The result includes observations keyed by IR symbol, a state digest
and elapsed nanoseconds including process startup.

## Comparing whole-loop representations

After `lower`, run `python -m tools.lab design --verify-ir --emit`. Repeat
`--project NAME` to filter the stored programs. The study checks the loop
inventory and replays existing projection decisions before trying new forms.
It leaves the baseline and production analysis unchanged.

The [structural model](../../tools/lab/structured.py) emits normal paths
for a synchronous loop, including its header, body, nested statements and
optional exhaustion suite. The base uses `scf.for` for supported range
domains. It models local bindings, target unpacking, attribute access,
item reads and simple expressions. The experiment compares all subsets of
five additions.

| Feature | Additional operations |
|---|---|
| `iteration` | Iterator acquisition, explicit next and exhaustion checks, and predicate loops with `scf.while` |
| `collections` | List, tuple, set and dictionary construction, item stores and recognized list appends |
| `nesting` | Another loop inside the modeled loop |
| `calls` | Dynamic invocation with positional and named arguments |
| `branches` | `scf.if`, conditional values, short-circuit evaluation and guarded paths around `continue` |

A loop needs every feature used anywhere in its model. A proven list
append can use either a collection operation or a generic call. The study
emits one module per minimal alternative and counts each loop once per
combination. Unsupported operations reject the enclosing model. The first
blocker counts are diagnostic and do not predict gains from implementing
one feature. Nested loops also have their own independent inventory rows.

- `design.md` compares coverage, distinct programs and ties for the most
  additional loops at each feature count. Existing projections can cover
  just one index expression. Their counts remain separate.
- `design.json` records program and operation IDs, required features,
  invocation sites, baseline shapes and blocker witnesses.
- `--emit` writes `design.mlir`. Inspect it with
  `mlir-opt-19 --split-input-file design.mlir` from the work directory.
  External operations refer to source IDs in `operations.parquet`.
- `--verify-ir` checks every module and public symbol with MLIR. Without
  this option the study only constructs the IR.

Values use abstract object handles. External functions stand for Python
operations and implicit frame state. The study provides no implementations
of these functions and models no exceptional transfers. Even a loop with
no generic invocation can dispatch user code through operators or iteration.
Verification checks IR structure only. Execution, semantic equivalence,
optimization and parallel safety require separate evidence.

## Measuring optimization usefulness

Run `python -m tools.lab usefulness` after `lower`, `audit` and `design`.
Use the same projects for the audit and design. The command regenerates
the design witnesses and checks the loop identities, original projection
decisions and structural metadata before comparing them. The optional
lab dependencies and MLIR 19 are required. No analyzed Python program runs.

`usefulness.md` separates three kinds of evidence.

- **Native MLIR.** Canonicalization, common subexpression elimination and
  loop-invariant code motion each start from the verified input. The combined
  trial uses that order. A removed external call loses its source ID. A
  shallower call can also result from eliminating an enclosing loop. The
  structural column compares counts of other operation kinds and constants
  by loop depth. Counts are static and can overlap.
- **Local frame experiment.** An xDSL pass reuses the last local load or
  stored SSA value in a repeated block. It retains stores and dynamic
  invocations and resets bindings at region boundaries. It excludes
  module variables, shared or captured names and detected frame access.
  This assumes opaque operations cannot rebind private slots through
  introspection, tracing or other dynamic mechanisms. MLIR verifies
  rewritten modules before the combined trial runs again. Its comparison
  starts after forwarding. Removed frame traffic alone establishes no
  runtime speedup.
- **Review candidates.** Source dataflow checks unused local assignments
  and fresh list construction in both modeled and unmodeled loops. The
  structural experiment also identifies repeated attribute and item reads
  with matching SSA operands or literal keys. It drops lookup evidence
  across stores, dynamic invocations, region transitions and other
  intervening operations that may invalidate it. The source-only control
  groups equal lookup syntax in the same loop without checking effects.
  A match with the control means the pair was visible in syntax.

The JSON links each review to a source operation, line and loop. Use
`operations.parquet` to inspect the surrounding expressions. Forwarded loads
are deduplicated by program and source site. Nested loop bodies own their
review sites. Header advice refers to the unranked production advisor and
excludes expression-only findings.

| Review | What to check before editing |
|---|---|
| Unused binding | Preserve evaluation of the right-hand side. Check lifetime, finalizers and exception paths before dropping an assignment. |
| List construction | Consider an ordered comprehension. Check scope, partial results on exceptions and calls that can observe the output. |
| Repeated lookup | Consider a local temporary only if repeated reads are stable and side-effect free. Descriptors and item access can run user code. |

## Counterfactual projection coverage

Run `python -m tools.lab ceiling --verify-ir` after `lower`. Repeat
`--project NAME` to restrict the inventory. Omit `--verify-ir` for a
Python-only replay. No production analysis or pipeline configuration changes.

`ceiling.md` compares every subset of four favorable assumptions.
`ceiling.json` retains each loop's original outcomes, required assumptions
by projection, minimal alternatives, and reasons for remaining exclusions.
The command checks the stored inventory and replays baseline decisions
before changing any inputs. Each program and loop ID counts once even if
several projections succeed. A projection can represent just one part
of a loop, such as an index expression.

| Assumption | Intervention | Limits |
|---|---|---|
| `types` | Supply missing integer hints and unannotated fold inputs in the forms consumed by the lowerers. | Existing scalar hints, known array operands, invalid literals and explicit fold annotations still constrain the trial. |
| `calls` | Assume pure calls when checking fold slices. | The remaining grammar must still express the call. Other lowerers have no call-effect gate. |
| `alias` | Allow independent affine buffers and recheck all accesses for other barriers. | This estimate needs a multi-buffer representation and has no single-buffer IR witness. |
| `flow` | Lift the incomplete graph gate and permit structural reaching definitions on the available graph for fold slices. | Known unreachable loops stay excluded. Missing edges, headers and carried facts are never reconstructed. |

The model asks what each gate could unlock with favorable evidence.
Actual inference may uncover conflicts. The experiment cannot forecast new
syntax, inlining, library lowering or rewrites. The shape column gives a
separate upper bound under the current grammar. It checks supported domains
and assignment forms for scalar work, domain and access syntax for affine
work, induction-dependent arithmetic in the index prefix, or a direct
bitwise reduction for folds. These necessary conditions can overcount.
Loops outside all four shapes require a change to the projection rules.

The report enumerates all capability subsets and maximizes unique loop
coverage at each subset size. The JSON retains ties and inclusion-minimal
sets attaining the maximum. Optional verification re-emits newly covered
functions, excluding alias estimates, and checks them with MLIR without
optimization passes. This validates IR structure only. No generated code
is executed or promoted to production advice.

## Production loop audit

Run `python -m tools.lab audit` after extraction. The audit uses the
production analyzers with default configuration, without loading project
modules, requiring an MLIR executable or running xDSL. If lowering reports
are present, both splits must match the stored loop inventory. The audit
then joins projection eligibility and per-task rejection reasons by
program and occurrence ID. Repeat `--project NAME` to select projects.

`audit.md` summarizes decisions and review flags. `audit.json` includes
one record per `for`, `while` or `async for` statement, keyed by
`program_id:op_id`. The source denominator includes class bodies, compiled
functions and async iteration even when the analyzers skip them. It
excludes comprehensions. Scope and parent IDs refer to occurrences in
the same program. For a first review of parallelism advice, run

```sh
jq -r '.loops[] | select(.review | length > 0) |
  [.project, .path, .line, .scope, .dependency, (.review | join(", "))] |
  @tsv' build/lab/audit.json
```

- `advisor` records the decision reached by the cost model, available
  trip and cost estimates, and loop findings before ranking or score cuts.
  An outer recommendation can suppress advice on a nested loop.
- `vectorizer` records the loop matcher outcome before confidence filtering
  and deduplication. Expression-only findings are outside this count.
- `cfg` separates missing headers, unreachable loops and unsupported syntax
  inside or outside the loop. `regional` marks reachable headers with
  complete loop syntax in an incomplete scope. The usable loop flow total
  combines these with supported loops. Regional reads, writes and carried
  values leave scope-wide origins and projection eligibility conservative.
- `memory`, `sites`, `scalar_hints` and `origins` retain evidence from the
  shared scope. Join site IDs to `operations.parquet`. An unresolved call
  here means the production analysis could not determine its effect.
- `library_calls` maps call IDs to qualified targets, return kinds, effects
  and outstanding protocols. `sites.library` includes only calls whose local
  effect is known. Argument evaluation has its own sites. The totals count
  loops, while the effect and protocol tables count each program and call ID
  once across nested loops. NumPy models remain experimental in the lab.
- `review` compares parallel or concurrent advice with dependence and
  control-flow evidence. The advisor assumes pure callees. An unknown
  dependency indicates uncertainty. A carried value or shared write
  deserves inspection. The advisor's `parallel_check` blocks known carried
  values and shared writes except for append outputs without detected reuse.
  Collection advice requires private results and an ordered merge.
  Flags can overlap and never suppress or change production advice.

## Structural coverage

Run `represent` after `lower`. Repeat `--project NAME` to restrict the report
to selected projects. Add `--emit` to write program-local xDSL modules in
`ir/<program_id>.mlir`. These contain source literals. Keep private inputs
and their artifacts local.

Each `py.syntax` occurrence has a source ID, slot, AST kind, coordinates and
literal fields. Regions group ordered children by field, including loop
alternatives and lazy operands. The iterator protocol is recorded as a tag.
`py.cfg` carries a scope's entry, exit and unsupported constructs. Each
`py.step` links to its syntax occurrence where available and branches to
ordered successors. The lab verifies the module and recovers syntax records
and graph edges from it before counting coverage. This IR describes structure.
No Python evaluation order or executable transformation is implied by region
order. Unmodeled syntax remains opaque.

`representation.json` includes the summary and loop rows keyed by
`program_id:op_id`. Join gap IDs to `facts/operations.parquet` using the
program ID and occurrence ID. The denominator is the loop inventory from
the fact store across both splits. The command checks that lowering accounts
for the same loops. Comprehensions and async iteration outside that inventory
remain in the syntax tree. Each expression counts once in its nearest loop,
including the header and else suite. Nested definitions reset ownership.

`representation.md` ranks gaps by affected loops. A sole gap can occur
multiple times. Its removal would clear the recorded expression gaps in
that loop, without guaranteeing projection eligibility. Value hints exclude
assignment and deletion targets. Effects describe individual expressions,
excluding children, implicit iteration, statement effects and exceptions.
The lab solves each project, revision and split independently. Replay holds
one snapshot's syntax and summaries in memory. Repository-root and `src/`
Python modules support absolute and relative imports, including aliases.
The resolver follows explicit module-level imports to unique, undecorated
synchronous functions, without executing project code. Cyclic calls share
a worklist. Duplicate module paths disable incoming links to that module.

The `callee` field holds a local occurrence number, an imported
`program_id:op_id`, or a canonical library name such as `math.sqrt`.
The loop row's `calls` map records the
result hint and local effect by call ID. Summary propagation follows calls,
definite copies and binary operands until the worklist empties. A recognized
return annotation supplies an advisory kind. Otherwise reachable normal exits
must agree, including implicit fallthrough. Effects are independent of return
hints and require a supported straight-line body. Unresolved cycles retain
unknowns. Each linked call also carries an `observed` list of syntactic
operations in its callee and transitive callees. These include attribute and
subscript reads and writes (including deletions), writes to shared names,
explicit raises and unresolved calls. Branches may be unreachable. Absence
of a tag cannot establish purity.

The resolver considers bare names and qualified imports at module level
and inside top-level functions and methods. It skips generators, unpacked
arguments for project functions, star imports and ambiguous bindings.
Local imports, re-export
chains and dynamic method dispatch can remain unresolved. The analysis
assumes static module bindings and cannot detect runtime monkey-patching.

The library model covers selected builtins, math functions and NumPy
operations. Literal arguments can establish local effects. A `protocol.*`
observation indicates a possible runtime hook, such as `__len__` for
`len(x)`. A known target can still have unknown effects. The report counts
callee hints separately so changes in name resolution can be distinguished
from new call result hints.

An array access tag identifies a hinted base only. Read the separate
validation report for measured pass outcomes. Neither report proves Python
equivalence.

## Partial loop review

The `represent` report includes a `partial` section for each loop. It looks
for computations worth reviewing for repeated work, even in loops rejected
by every projection. Each candidate is a linked call or binary expression
with a name read on a reachable path back to the header. The search covers
the body and a while loop's test. It excludes nested loops, comprehensions,
the iterable evaluated before a for loop, and loop else suites. Incomplete
control-flow graphs are reported separately.

Starting from literals, resolved symbols and unique dominating definitions
outside the loop, the analysis propagates stable input bindings through
simple assignments and expression operands. All operands must qualify.
Induction variables, ambiguous definitions and loop-carried cycles stop
propagation. An unrelated call does not block analysis of a separate chain.

Each record includes a source line, a root occurrence, dependency IDs and
load-to-producer pairs for local copies. Join these IDs to the program's
operation facts. Chains can overlap. The `conditional` flag means some
input read does not dominate every reachable backedge. Review the listed
barriers for dynamic types, dispatch, allocations and callee observations.
For each loop without a projection, the report keeps each distinct barrier
set for which no other chain has a strict subset. A loop with a clear
chain needs no refinement and contributes no sets. Counts can overlap.
Resolving a category can expose additional unknowns.

Even a chain with no recorded barrier may depend on mutable state, raise,
or execute zero times. The analysis does not prove hoistability, apply a
rewrite or change the projection eligibility metric.

## Scalar dispatch cohort

For a paired comparison, keep the previous `representation.json` outside
the output directory. Run the new analysis against the same fact store
and project selection, then compare the two reports.

```sh
python -m tools.lab represent
python -m tools.lab cohort --baseline build/before/representation.json
```

The command checks the loop inventory and writes `cohort.json`. The baseline
selects loops without a projection or a clear chain, then tracks each root
whose only barrier was binary operator dispatch. A loop clears when every
selected root clears. A partial result means some cleared and the rest
retained that barrier. Missing roots and new barriers take precedence.

Numeric literals and successful calls to statically resolved builtin
`int`, `float`, `bool` and `len` supply exact scalar evidence. The worklist
propagates it through definite local copies in functions without shared
bindings and through supported arithmetic, shifts and bitwise operations.
An unknown conversion effect stays attached to the call. Operator effects
exclude operand evaluation and exceptions such as division by zero.

Annotations only suggest a result kind. A remaining dispatch witness can
include `checks` pairs of name occurrence ID and suggested exact builtin
type. These show where a runtime check such as `type(x) is int` could
distinguish subclasses. The lab neither inserts nor assumes such checks.
A cleared dispatch barrier alone cannot establish safe loop motion.

## Guarded scalar trials

Run `guards` after `represent` to probe the current dispatch cohort.
Supply the same earlier report used by `cohort` to keep the original
denominator across changes to static inference.

```sh
python -m tools.lab guards --baseline build/before/representation.json --number 100000
```

The trial replays the stored syntax and constructs an arithmetic evaluator
from supported binary operators, numeric literals and guarded name loads.
It never imports project modules or executes their source. Each name
occurrence must have a proposed exact type. Unsupported roots remain
excluded. Statically cleared roots stay separate from guarded results in
`guards.json`. The command fails on mismatches, missing baseline roots
or regressions. Static projection eligibility is unchanged.

The evaluator computes a result at first use. Only exact builtin scalar
inputs can populate the cache. On a hit, each input is identical to the
previously checked object. A subclass or unexpected type goes through
ordinary Python dispatch every time. Failures never populate the cache.
The probes compare cached and uncached values, types, floating-point bits
and exceptions on synthetic repeated and changing inputs. They do not
establish equivalence for arbitrary contexts. Reusing a result can change
its object identity and lifetime.

Timing is optional. A positive `--number` sets calls per repeat. The report
compares median nanoseconds per call for the uncached evaluator and the
instrumented Python wrapper on warm hits. A guarded-to-uncached ratio below
one favors reuse. This microbenchmark excludes planning, misses, actual
application inputs and loop overhead. CI runs the correctness probes only.

## Inputs and replay

The [manifest](../../tools/lab/corpus.toml) reads Git trees without importing
the programs. Repository paths are relative to the manifest. Add another
snapshot using the following form with a full revision for reproducible runs.

```toml
[[snapshot]]
project = "example"
repo = "/path/to/repo"
revision = "HEAD"
paths = ["src/package"]
split = "holdout"
```

Plain snapshots accept Python and `.py.txt` files. A fixture snapshot reads
the `CASES` and `QUIET` dictionaries in the pinned advisor and vectorizer
tests using their literal strings. The original test suites retain responsibility
for executing rewrite equivalence tests. The duplicate corpus contributes
unlabeled programs. Its copy judgments say nothing about loop optimization.
Inline cases specify one loop and explicit structural objectives. Keep
families in one split. Extraction rejects duplicate IDs, cross-split projects
and identical sources across splits. It cannot detect all near-duplicates.

For an independently reviewed application loop, append a label to its
holdout snapshot. Pin the full commit ID and record the expected outcome
from source before running MLIR. For example, the PySayMe snapshot includes
a sliding window.

```toml
[[snapshot.label]]
path = "src/pysayme/extract.py"
line = 176
task = "index"
expected = {inside = 1, total = 1}
reason = "Only the exclusive endpoint needs an addition."
```

The line identifies the loop header. Each file, line and task must resolve
uniquely. Affine labels use a boolean. Scalar, index and fold labels use operation
counts. The report pairs each rationale with its expectation and observation.
Excluded labels fail validation. Unlabeled cases contribute only to coverage.

The Parquet files contain source, including private inputs. Keep them local.
Use DuckDB to inspect facts without running the analyzer. For example, run
the following query from the project root.

```sql
SELECT project, kind, count(*) AS loops
FROM 'build/lab/facts/loops.parquet'
JOIN 'build/lab/facts/programs.parquet' USING (program_id)
GROUP BY project, kind ORDER BY project, kind;
```

The [schemas](../../tools/lab/facts.py) use a program ID derived from the
project, revision, path and source plus a preorder operation ID. Scope and
block IDs identify control-flow edges and binding events. Operations preserve
AST fields, operand positions and coordinates even for unsupported loops.
Replay requires the same Python minor version and schema. It rebuilds analysis
queries from the stored tree. The whole-program regression checks separately
call the public scanners on stored source. Module-level loops are included.

## Contracts

The [pass registry](../../tools/lab/pipeline.py) limits each experiment to
passes valid for its representation. Passes run on functions within independent
modules. MLIR failures abort a trial. Costs include serialization and startup.

- Scalar experiments measure the number of nonconstant arithmetic operations
  inside the loop and in the whole function. Straight-line integer expressions
  assume ordinary arithmetic without overflow. Synthetic output stores preserve
  each assignment. A smaller count is evidence about a projection, never a
  Python rewrite proof.
- Index experiments count the same operations in induction-dependent
  arithmetic at subscript and slice boundaries, including tuple components
  and builtin `slice` arguments. Selection stops at control flow and can
  include the first `if` test. Each selected expression has its own sink
  and source operation ID in `terms`. This models a single iteration with
  a symbolic induction value in a synthetic unit-step loop. External slice
  bounds are assumed stable integers. Ordinary index operands need integer
  evidence. This experiment omits trip counts, array behavior and the
  safety of moving operations. A loop can qualify for multiple projections.
  For builtin `enumerate` with two distinct name targets, only the counter
  can serve as an induction variable. A positive integer literal divisor
  allows `x % d` to lower as `x - (x // d) * d` using signed floor division.
  This preserves Python's remainder sign for negative dividends under the
  existing no-overflow assumption.
- [Fold experiments](../../tools/lab/fold.py) count arithmetic operations
  in an ordered `scf.for` with one loop-carried signed 64-bit integer.
  The source must be a directly traversed, unrebound `list[int]` or
  `tuple[int, ...]` parameter. One bitwise AND, OR or XOR updates the
  accumulator from an adjacent nonnegative integer seed. The element
  can be masked or used to shift a typed input word before masking.
  Nonnegative shift counts above 63 give the sign bit by arithmetic
  right shift. A runtime assertion guards negative counts. The model
  assumes plain signed 64-bit values, valid shifts and stable inputs.
  It omits Python exception behavior, arbitrary precision and the outer
  loop. The returned value makes the final accumulator observable.
  [Execution tests](../../tests/test_lab_fold_runtime.py) run trusted
  fixtures through `mlir-cpu-runner-19` and compare with Python.
- Affine experiments measure whether a loop becomes `affine.parallel` in the
  [memory-only model](analysis-coverage.md). These pipelines exclude dead
  code elimination because the projection omits data values. A serial result
  alone cannot establish a dependence.

## Choosing a pipeline

After extraction and lowering, run these commands in order. Only exploration
and validation need the MLIR executable.

```sh
python -m tools.lab --opt docker explore --depth 3
python -m tools.lab minimize
python -m tools.lab --opt docker validate
python -m tools.lab report
```

Read `build/lab/report.md` first. The
[analysis workflow](../../.github/workflows/analysis.yml) includes it in the
job summary and publishes the evidence below. Application source
and Parquet data remain in the local work directory.

| File | Contents |
|---|---|
| `graphs.json` | MLIR and Stoneburner versions, registry, state digests, observations and measured transitions |
| `plans.json` | Selected sequences, tradeoffs, alternate orderings, counterexamples, ablations, capability cover and paired match changes |
| `validation.json` | End-to-end results for training and holdout, missing or excluded objectives and scanner regressions |
| `studies/<task>/<digest>/` | Stoneburner study plan, pipeline inventory, paired case results and ledger |
| `verification.json` | Frozen forecast digest, coverage differences by loop ID, lost projections, precision and recall |
| `diagnosis.json`, `recommendations.json` | Representation opportunities and predicted loop IDs |

Run `explore` again for graphs created before Stoneburner integration or after
the search package version changes. Changing capability costs only requires
`minimize`, `validate` and `report`. Use one writer per study directory.

### Interpreting a recommendation

1. [Explore](../../tools/lab/search.py) uses Stoneburner’s `paths` to run each eligible pass from every
   reachable training state through the chosen depth. Empty sequences and
   repeated passes are legal. The cache key is the digest of all printed
   modules in stable symbol order. Equal states share subsequent transitions.
   Textually different but semantically equivalent modules can remain separate.
2. Minimize replays `paths` on the saved graph without invoking MLIR. It discards candidates that parallelize a labeled dependent loop.
   It maximizes exact objective matches, then minimizes distinct capability
   cost, then sequence length. Pass names break remaining ties. The Pareto
   frontier preserves alternatives on these three axes. Each capability
   costs one by default. Use `minimize --costs weights.json` with a mapping
   such as `{"cse": 2, "canonicalize": 3}` to model relative implementation
   costs. Measured subprocess times are diagnostic and never break ties.
3. Paths reaching the same state via a superset of capabilities in at
   least as many steps cannot improve the objective. The search retains
   incomparable paths. The cover calculation considers unions of their
   capability sets, maximizing the number of attainable matches across
   safe pipelines and then minimizing total cost. This is an upper bound
   on what a single fixed arrangement can match. It assumes a different
   pipeline can be chosen for each example.
4. Stoneburner’s `Corpus.search` checks the selected sequence against shorter
   arrangements of its capabilities among retained paths. It starts with one
   training witness and adds cases that distinguish a challenger from the
   selected observations. The search keeps distinct prefixes because equal
   arithmetic counts can lead to different results after another step.
   The evidence includes individual deletions and adjacent swaps. The lab
   also removes all occurrences of each pass to measure capability loss. A
   dynamic program over the state and remaining pass multiset counts all
   orders preserving the selected matches and identifies required precedence
   among those orders. This last result only applies to the selected multiset.
5. Stoneburner’s `Study.run_cases` compares the selected sequence with the
   empty pipeline using cached training observations. Each exact match earns
   one point on that case. A forbidden parallelization rejects the arm.
   The paired recommendation tracks losses separately from gains. PySayMe
   retains the weighted selection and reports lost cases. The study directory
   binds the training input, graph, evaluator, versions and selected sequence.
6. [Validate](../../tools/lab/experiment.py) replays the chosen pipeline as
   one composition in MLIR, checks the training matches, then evaluates the
   held-out labels. Missed or excluded labels and scanner regressions fail
   validation. The report remains available on failure. Artifact digests
   guard against stale inputs. Unlabeled examples contribute coverage and
   observations only. Add newly judged counterexamples as separate families
   and keep an untouched validation split for the next experiment.

The search is exact for the registered passes and depth under deterministic
printed-IR transitions. Each projection is scored separately. The same
integer counts can arise from different transformations. They are structural
targets, not proof of semantic equivalence. Scanner tests provide an
independent regression check and do not vote for MLIR passes. Use the
[measured results](validation.md#compiler-experiment) to decide which
capabilities warrant a Python experiment.

### Adding an objective

Append a case with one synchronous loop. Choose `train` or `holdout` for
the whole family. Use a fresh work directory after changing inputs.

```toml
[[case]]
family = "scaled-index"
name = "double"
split = "holdout"
source = """
def f(a, n):
    for i in range(n):
        a[i] = 2*i
"""
expected = { scalar = { inside = 1, total = 1 }, affine = true }
```

Scalar eligibility is rechecked with integer hints and literal propagation
disabled separately. Memory models record whether their access expressions
use a symbolic extent, displacement or non-unit coefficient. These facts
identify frontend requirements of the current projections. They cannot
establish that a particular implementation is uniquely necessary.

## Choosing representation work

After `extract` and `lower`, the following steps work without MLIR. With a
completed `validate` run the report also includes pass evidence.

```sh
python -m tools.lab diagnose
python -m tools.lab recommend
python -m tools.lab report
```

Use repeated `--project NAME` options on `diagnose` to restrict the holdout
population. This is design feedback from source structure. It does not use
expected outcomes or change training. Keep a fresh validation set for any
future rules developed from these examples.

- `lower` records the actual rejection and inspects the available syntax
  for additional prerequisites and barriers. These include range bounds,
  integer operations, induction roles, bindings and memory accesses.
  Unknown iterator roles stop inspection of the body. Unsupported subtrees
  remain opaque. A barrier blocks the entire projection. Cases requiring
  new integer evidence are also excluded, since operands can be arrays.
- `diagnosis.json` identifies loops by program digest and operation ID.
  DuckDB groups projections by task and exact sets of requirements and
  barriers. Each group includes its size, the number of loops with no
  successful projection, and a reproducible source location for review.
- `recommendations.json` lists the additional loop IDs for each efficient
  cost and coverage pair. Costs default to one per capability. Pass
  `recommend --costs FILE` to supply a JSON object mapping candidate names
  to positive integer costs. For example, `{"enumerate induction": 2}`
  assigns two units to modeling the counter of a two-name enumeration.
  Choose names from eligible groups in the selected population.

The SciPy mixed-integer optimizer groups identical alternatives. Each
projection needs every capability in its group. Any eligible projection
can cover a loop. Already covered loops contribute zero gain. At each
budget the solver maximizes distinct additional loops, then minimizes cost
for that gain. The next budget is one unit below that minimum. This gives
one solution per nondominated pair and permits different choices at higher
budgets. The report counts gains from the same baseline at every point.

The optimum is conditional on the modeled requirements. Review witnesses
and add independent labels before implementing an extension. Rerun lowering
on the same facts to compare predicted IDs with actual newly accepted loops.
Keep local application artifacts private, including the source locations in
these reports.

## Verifying a forecast

Use a separate output directory to hold the baseline. After extraction,
run the following commands to compare the two index extensions with the
same facts and no model changes between runs.

```sh
python -m tools.lab lower --disable "enumerate induction" --disable "integer remainder" --output build/before
python -m tools.lab --work build/before diagnose
python -m tools.lab --work build/before recommend
python -m tools.lab lower
python -m tools.lab verify --baseline build/before
python -m tools.lab report
```

An archived work directory containing `holdout.json`, `diagnosis.json`
and `recommendations.json` from before implementation can also serve as
the baseline. The comparison inherits its project selection and requires
identical loop and projection inventories. For a combination on the cost
frontier, verification reads the recorded IDs directly. For other combinations
it evaluates the frozen requirement sets. The `source` field distinguishes
these cases. Disable just one feature on the second lowering to isolate the
other. Refresh any existing diagnosis, pass search and validation artifacts
after changing the active lowering.

A gain is a previously uncovered loop that now has at least one projection.
Precision divides correctly predicted gains by predicted gains. Recall divides
them by actual gains. Empty denominators yield JSON `null`. Losing any
previously accepted projection counts as a regression even if the loop remains
covered by another task. The command writes the comparison before returning
a failure for any discrepancy. Run `validate` separately for MLIR outcomes.

The direct iteration section groups sources by evidence from syntax,
annotations and propagated origins, separating unsupported control-flow
graphs. It counts each loop once and allows overlapping effect tags.
Reduction patterns require a top-level accumulator update with a carried
binding. An unresolved call indicates missing effect information.

The `fold_review` field of `diagnosis.json` partitions the direct array
and sequence reduction patterns with supported graphs. It groups operation
IDs by acceptance or the first fold exclusion. The report gives one source
witness for each group. A fold preserves iteration order and provides no
evidence of parallel safety. Recreate baselines with the same projection
inventory before running `verify`.

### Multi-statement folds

The [slicer](../../tools/lab/slicing.py) starts at each top-level reduction
update and follows reaching definitions within the loop. It groups operations
by top-level statement and retains all in-loop producers at joins. This is a
local binding analysis. Calls, memory effects and control flow receive
separate checks across the entire body.

In `diagnosis.json`, each multi-statement candidate has a `slices` list.
Each entry identifies its `update` and the selected `statements` by operation
ID. Each `edges` pair points from a consumer to a producer. Join these IDs
with the program ID in the loop key to look up the original operations.
The `barriers` field records overlapping structural blockers. The fold
exclusion reason also covers subsequent expression and type checks.

Lowering substitutes local assignments in evaluation order. Reassigning a
temporary preserves the earlier value at earlier uses. The resulting operand
must satisfy the single-update fold contract. Outside the slice, only dead
local copies and literal assignments may be omitted. The projection assumes
no reflective access to local variables. Calls on either side of the slice,
additional carried bindings, visible temporary outputs and unsupported
statements prevent lowering.
