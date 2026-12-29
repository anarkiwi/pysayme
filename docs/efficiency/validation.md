# Validation: measurements of the efficiency checks

Measurements on real projects, kept apart from the reference docs. Each figure is from
one run on one machine; the reference docs give only coarse costs.

## Vectorize precision

The precision target is `tactira/sigmfalyzer`: about 100k lines, already heavily
vectorized, so it is the realistic "good" codebase to hold false positives against.
AST scans for structural patterns alone, without data flow, found:

| Structural pattern, no data-flow | Hits in `sigmfalyzer/` | Actually iterating an ndarray |
|---|---|---|
| `np.array([f(x) for x in ...])` | 140 | **2** (`preamble.py:327`, `:399`) |
| `sum/any/all/max/min(<comprehension>)` | 83 / 33 / 30 / 31 / 23 | mostly dicts, records, strings |
| `for i in range(len(...))` with subscripts | 6 | mostly strings and lists |
| `for` with `math.*` call and subscripts | 12 | mostly scalar tables, not sample loops |
| `.tolist()` | 119 | many legitimate (JSON, keys) |

What follows from it, and what [vectorize.md](vectorize.md) is built on:
- **Pattern matching alone is useless.** It flags hundreds of lines, nearly all iterating
  small Python collections. Only loops over data known to be a numpy array are worth
  failing on, so the analysis needs [provenance](vectorize.md#provenance).
- **A mature numpy codebase comes out nearly clean.** The two true hits
  (`np.array([_lltf_gate(int(one)) for one in np.asarray(tones).reshape(-1)])`) are the
  shape worth reporting: a Python call per element of an ndarray, the `likely`-tier
  `MAPCALL`. Zero to few findings on sigmfalyzer at the `proved` tier is the acceptance
  bar.

## Memory instruments

Overheads behind the coarse costs in [memory.md](memory.md#instruments):

| Instrument | Measured overhead |
|---|---|
| `tracemalloc` survey | about +80%; 6.1x on tactira-torchsig, whose metadata accessors ran per attribute lookup |
| memray | +30% on two test files; within noise on sigmfalyzer's 1 563 tests |
| arrays | 1.6x on tactira-torchsig's `tests/datasets` |
| process counters | 1.7x on tactira-torchsig's `tests/datasets` |
| copies | 2.7x on tactira-torchsig's `tests/test_lora.py` |
| worker processes | about 1 s of imports per spawned interpreter |

### sigmfalyzer

A numpy and SciPy suite: 40 test files, 1 563 tests, `-n 4`.

| Pass | Wall time | Facts |
|---|---|---|
| plain pytest | 3 min 30 s | |
| memray | 3 min 30 s | 20.2 MB: 14 610 sites, 1 316 functions |
| `tracemalloc`, appended | 4 min 15 s | +5.2 MB, 564 functions |

The tests allocated 372 GB of heap, 328 GB of it at project lines; 5.0 GB outlived its
test.

| Line | Volume | Allocations | Median lifetime |
|---|---|---|---|
| `transforms.py:92 -> scipy/fft/_duccfft/basic.py:31` | 39.9 GB | 1 367 331 | 3 kB |
| `boxer/level.py:78` | 19.2 GB | 38 511 | 93 kB |
| `matched.py:131` | 11.6 GB | 6 170 | 46 kB |

The ratios separate two kinds of high volume:
- **Called often, at its input's size.** `transforms._run` allocated 44.5 GB over 67 110
  calls, 1.2x its inputs and 1.7x its peaks summed.
- **Rebuilding its peak per call.** `row_levels` allocated 22 GB at 89.7x its inputs and
  14.3x its peaks summed. That looks like a loop rebuilding a buffer it could keep, and no
  peak ranking shows it.

Ranked by `outlived`, `matched.py:103` left 1.8 GB alive past its tests, none of it freed,
which reads as a cache with no bound.

### tactira-torchsig

A torch and numba suite: 7 984 tests, `-n 4 --dist loadfile`, plain pytest 577 s, CPU only.

| Pass | Wall time | Facts |
|---|---|---|
| `peak`, the survey | 58 min 36 s (6.1x) | 17 MB; the same 25 environment failures as plain pytest |
| `peak`, each focus rerun | 10 to 40 min | the lines live at the peak; 5 reruns took the next hour |
| `copies`, `tests/test_lora.py` | 54 s (plain 20 s) | 85 copy sites; numpy's and torch's calls |
| `probes`, the two resident test files | 561 s (plain 334 s) | 117 probes of 66 functions; the 26 CUDA tests skipped, none died |
| `arrays`, `tests/datasets` | 182 s (plain 114 s) | 97 array records; 56 worker processes (48 spawned, 8 forked) |
| `process`, `tests/datasets` | 193 s (plain 114 s) | 55 worker processes; the largest child 1 GB resident |

The survey's cost is its input count at each project call: a metadata accessor that runs
on every attribute lookup walks its object's fields each time. A focus rerun of a test
that calls the focused function thousands of times takes a `tracemalloc` snapshot in each
call; `--no-focus` skips the reruns.

## Loop graph coverage

Run the [pinned AST control](xdsl.md#ast-control) commands with `--flow` to
include the [loop inventory](control-flow.md). The tool checks that every loop
in a complete graph has a region and that each reachable loop header dominates
its reachable region. The three scanner digests matched the control.

| Package | All synchronous loops | Loops in selected functions | Complete and reachable | Incomplete scope |
|---|---:|---:|---:|---:|
| sigmfalyzer | 1,621 | 1,470 | 792 | 678 |
| tactira_torchsig | 745 | 690 | 462 | 228 |
| pysayme | 533 | 533 | 259 | 274 |
| Total | 2,899 | 2,693 | 1,513 | 1,180 |

The selected column counts loops inside functions visited by the scans,
excluding module bodies and skipped definitions. Every selected loop has an
iteration description, including 417 opaque iterator calls. A complete graph
allows name-flow queries. Eligibility for a numerical rewrite requires
additional checks. Unsupported reasons overlap because any unsupported node
can exclude a whole function. Generator expressions affected 613 loops and
lambdas affected 334.

### Container effects on the pinned snapshots

| Package | Carried | Shared write | Unknown | Resolved append calls | Resolved observers |
|---|---:|---:|---:|---:|---:|
| sigmfalyzer | 220 | 190 | 1,060 | 173 | 4 |
| tactira_torchsig | 145 | 78 | 467 | 108 | 0 |
| pysayme | 40 | 55 | 438 | 46 | 0 |

Against the [AST control](xdsl.md#ast-control), 323 previously unknown loops
write an outer container. No loop in these snapshots qualified as independent.
Gate findings matched on all three snapshots. Only sigmfalyzer advice changed,
from 610 to 608 records. Two `PARALLEL` recommendations disappeared.
In `waterfall.py:402`, each pyramid level depends on the last. In
`wifi.py:1081`, grouping inspects the last group before appending.
The resulting sigmfalyzer digest is
`c00a0ef420a194761b6ecbdb18f7e977cd5a8c393010a66355ea1e186b520b56`.

### Affine memory cross-check

Run the [coverage tool](analysis-coverage.md) with `--oracle docker` against
the [same source pins](xdsl.md#ast-control).

| Package | Range loops | Affine subscripts | Lowered loops | MLIR agreement |
|---|---:|---:|---:|---:|
| sigmfalyzer | 194 | 189/685 | 0/1,470 | — |
| tactira_torchsig | 131 | 98/369 | 3/690 | 3/3 |
| pysayme | 11 | 14/27 | 0/533 | — |

The analyzer rejected 115 reachable loops at the bound check and 68 at
the expression check. Of the three modeled loops, one had a memory
dependency that the production effects query left unknown. The other two
had independent stores and carried scalar state. None received parallel
advice. The small eligible subset limits conclusions about the whole corpus.
The generated suite additionally compares bounded read/write pairs with
concrete traces and checks symbolic examples.

### Compiler experiment

The initial [public manifest](../../tools/lab/corpus.toml) included 130 programs.
The lab checked 61 scanner fixtures, eight training projections and four
held-out projections. The application run appended the same 459 pinned
source files used in the [affine cross-check](#affine-memory-cross-check).
It recorded 1,376,836 operation rows across 589 programs. The 2,821 loops
include module-level loops and fixtures. Only three of the application
loops qualified for the memory projection and none for the scalar projection.
The application snapshots added no ground-truth optimization labels.

With MLIR 19.1.1, depth three and unit costs, all 73 expectations matched.
The scalar search reached 13 distinct IR states with 27 measured transitions.
Two orders preserved all six scalar training objectives. Both required
canonicalization before common-subexpression elimination and loop-invariant
code motion. The latter two passes could run in either order. Removing
canonicalization lost four matches, removing CSE lost two, and removing
loop-invariant code motion lost three. Four matched scalar cases required
integer hints and one required literal propagation. The affine search
reached two states in six transitions. Only `affine-parallelize` contributed
a required match.

For PySayMe, this supports testing simplification before expression reuse
and invariance queries in the integer subset. The corpus gives no reason to
force a relative order between those two queries.

### Index arithmetic and held-out application loops

The initial index experiment used 180 programs and 78 expectations,
including three reviewed PySayMe slice endpoints. A local run added seven
source judgments from the other two pinned applications. All ten application
judgments matched, including three affine memory judgments. The remaining
unlabeled projections measure reach only.

| Application | Loops assessed | Index | Affine | Either |
| --- | ---: | ---: | ---: | ---: |
| sigmfalyzer | 1,470 | 21 | 0 | 21 |
| tactira-torchsig | 710 | 13 | 3 | 15 |
| PySayMe | 533 | 3 | 0 | 3 |
| Total | 2,713 | 37 | 3 | 39 |

The index search selected canonicalization and CSE at depth three with
unit costs. Each pass accounted for one of the two training objectives.
Both orders matched, so this evidence supports simplifying and sharing
index expressions without imposing an order. The memory projection still
covers only three loops. No production parallelization rule follows from
the arithmetic results.

### Representation opportunities

The [diagnosis workflow](lab.md#choosing-representation-work) used the same
three pinned application snapshots and unit capability costs. Of 2,713
distinct loops, 39 already had a projection. The public holdout at that point had
no eligible gains under the modeled extensions.

| Capabilities | Estimated additional loops | Estimated total |
|---|---:|---:|
| Counter of a two-name enumeration | 7 | 46 |
| Enumeration counter and integer remainder | 9 | 48 |

Seven index probes needed the counter alone, one needed remainder alone
and one needed both. Five other projections required integer evidence.
Source review identified an array-valued operand in this group, so these
cases stay outside the optimization. The largest excluded group comprised
597 direct iterations without a modeled induction role. Its size gives no
estimate of how many would lower with iterator support.

### Verifying index coverage

The [verification command](lab.md#verifying-a-forecast) compared each
configuration against the frozen pre-extension application forecast. It
matched by program digest and loop operation ID.

| Enabled index feature | Predicted gains | Observed gains | Covered loops |
|---|---:|---:|---:|
| Enumeration counter | 7 | 7 | 46 |
| Positive-literal remainder | 1 | 1 | 40 |
| Both | 9 | 9 | 48 |

The remainder-only estimate came from the recorded requirements. The
other two came from the cost frontier. All predicted IDs matched, and
no previously accepted projection was lost. The nine new index probes
also matched source-reviewed arithmetic counts with MLIR 19.1.1.
These snapshots guided the choice of features. The result measures
agreement on those inputs, with no estimate of generalization.

The index verification corpus had 183 programs and 81 expectations, including
three held-out examples for the two extensions and their interaction.

### Direct iteration

Of 1,085 direct loops, 488 also had unsupported control-flow graphs.
The remaining 597 had the following source and body evidence.

| Source | Loops | Carried state | Reduction pattern | Unresolved call |
|---|---:|---:|---:|---:|
| Sequence | 232 | 49 | 22 | 205 |
| Array | 21 | 10 | 3 | 19 |
| Set | 1 | 0 | 0 | 1 |
| Unknown | 343 | 59 | 31 | 313 |
| Total | 597 | 118 | 56 | 538 |

Tags overlap. The 56 reduction patterns include 25 with array or sequence
evidence.

### Ordered bitwise folds

The [fold projection](lab.md#contracts) accepted one of the 25 application
candidates. The initial review grouped each candidate by the first applicable outcome.

| Outcome | Loops |
|---|---:|
| Multiple statements or control flow | 16 |
| Unpacked element | 3 |
| Non-bitwise update | 3 |
| No adjacent plain integer seed | 2 |
| Accepted | 1 |

The accepted loop accumulates the parity of selected bits in an integer
word. The modeled operations are a shift-count check, a clamp, an arithmetic
right shift, a mask and XOR. The held-out application matched all five.
Across 2,713 application loops, 49 now have at least one projection.
The other candidates include list concatenations, array updates and nested
state transitions. Extending the integer fold to them would require additional
type and effect evidence.

The initial fold corpus included two training examples and one held-out
example. At depth three with unit costs, Stoneburner selected canonicalization
to remove an identity operation. The existing pass registry sufficed.
Execution tests compare Python and MLIR before and after canonicalization
on empty inputs, signed words, repeated elements and large shift counts.
These checks concern the accumulator result within the projection contract.

### Multi-statement reduction review

[Dependency slicing](lab.md#multi-statement-folds) found 19 top-level
updates in the 16 previously excluded application loops. All 16 remained
excluded. The set of accepted projections was identical for each of the
2,713 application loops, with 49 loops covered.

| Evidence | Distinct loops |
|---|---:|
| Call in a selected statement | 14 |
| Call outside a slice | 8 |
| Additional accumulator access | 9 |
| Control flow | 9 |
| Other output used beyond the loop | 6 |
| Nested loop | 4 |
| Multiple reduction updates | 3 |
| Additional carried state | 2 |
| Memory write | 2 |

Rows overlap. Every loop contained a call. A call in a selected statement
was the only recorded slicing barrier for three loops. Source review
identified an array mask, an array sum and list construction in those three.
None meets the plain integer accumulator contract. Whitelisting the calls
alone would therefore overestimate the coverage gain.

The public holdout includes a staged mask and a loop with an unrelated
observer call. The first lowers using the mask binding that reached the
element expression. The second remains excluded. The MLIR execution tests
also compare staged masks and shifts with Python before and after
canonicalization.
