# Evaluating xDSL for numerical advice

**Decision** — Keep xDSL experimental. Its loop-invariant code motion and common
subexpression elimination work on typed scalar arithmetic. The largest open
question for PySayMe is whether different iterations can touch the same memory.
The audited release offers little direct help with that proof. Keep the AST
implementation as the control and leave xDSL out of the package dependencies.

## What can be reused

The audit covers the Python sources in the [xDSL 0.81.0 distribution](https://pypi.org/project/xdsl/0.81.0/).
Paths below are relative to its `xdsl/` directory. A missing capability means
no suitable implementation was found in this release.

| Question | xDSL implementation | Remaining work |
|---|---|---|
| Can a computation leave a loop? | `transforms/loop_invariant_code_motion.py` checks operand origins, side effects and speculation safety. `scf.ForOp` implements its loop interface. `affine.ForOp` does not. | Model Python exceptions, empty loops and observable effects before marking an operation safe to speculate. |
| Are two computations interchangeable? | `transforms/common_subexpression_elimination.py` matches equivalent operations and checks intervening effects for reads. | Establish stable types and effects. Preserve source locations when reporting eliminated operations. |
| Can iterations overlap? | `ir/affine/affine_map.py` composes and evaluates maps. `transforms/loop_hoist_memref.py` follows induction-variable uses and matches individual accesses. | Determine aliasing of views and solve cross-iteration access constraints. No general counterpart to MLIR's [checkMemrefAccessDependence](https://mlir.llvm.org/doxygen/AffineAnalysis_8h.html) was found. |
| Is a recurrence a reduction? | `dialects/scf.py` represents carried values and `dialects/linalg/attrs.py` declares reduction iterators. | Recognize the source recurrence, prove dtype and accumulation semantics, and decide whether reordering is legal. |
| Can two loops be fused? | The registered transforms include specialized rewrites such as multiply-add fusion. | No general counterpart to MLIR's [affine loop fusion and parallelization passes](https://mlir.llvm.org/docs/Passes/#-affine-loop-fusion) was found. |

## Executable probe

Run each pipeline on [the same input](../../tools/numerical_probe.mlir) from
the repository root. The experiment requires no changes to the project environment.

```sh
uvx --from xdsl==0.81.0 xdsl-opt -p licm tools/numerical_probe.mlir
uvx --from xdsl==0.81.0 xdsl-opt -p licm,cse tools/numerical_probe.mlir
```

With `licm`, both multiplications and their sum move above `scf.for`.
With `licm,cse`, only one multiplication remains and the sum uses it twice.
The load of element zero stays inside the loop in both runs. The first iteration
can overwrite that element. This outcome alone does not establish alias analysis.
The input supplies typed IR directly, so this experiment measures no Python
lowering, precision gain or end-to-end speedup.

## AST control

Use a checkout of each target with the listed commit available. From the
PySayMe root, run in a fresh process per package with PySayMe installed.
The reference scanner is commit `006b69f604f9e51103f7d1b01a9d326bb333f0fa`
on CPython 3.13.18. The benchmark tool can be run against that scanner by
putting its `src` directory first on `PYTHONPATH`.

```sh
export PYTHONHASHSEED=0
python tools/numerical_baseline.py "$SIGMFALYZER" sigmfalyzer --revision a08f329232e00da5563a6018768bb14309ba0501
python tools/numerical_baseline.py "$TORCHSIG" tactira_torchsig --revision 358d2cbee81de7c69ed4d85fbc4777f9e4ad035b
python tools/numerical_baseline.py . src/pysayme --revision 006b69f604f9e51103f7d1b01a9d326bb333f0fa
```

[The tool](../../tools/numerical_baseline.py) reads regular Python files from
`git archive` and never executes the target. Loops count every synchronous
`for` and `while`, including nonnumerical loops. Counts include raw
`advise.scan` and `vectorize.scan` results with default settings before CLI
filtering, ranking or allowlists. All 19 vectorization results were `likely`.

| Package | Files | Loops | Advice | Vectorize | Advice s | Vectorize s | Peak KiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| sigmfalyzer | 209 | 1,621 | 610 | 15 | 4.36 | 2.50 | 74,884 |
| tactira_torchsig | 202 | 745 | 232 | 4 | 2.51 | 1.49 | 68,436 |
| pysayme | 48 | 533 | 179 | 0 | 0.86 | 0.30 | 61,616 |

Times sum scan calls in one run. Linux peak RSS includes the interpreter,
archive and counting pass. Compare the same environment and tool across
backends. Two runs produced identical SHA-256 digests of the ordered file
names and complete result records, including scores and source text.

| Package | Digest |
|---|---|
| sigmfalyzer | `ac7906c6da2087144bd046b63a7add6e3b837d1fd85926adf32716b6cb1225dc` |
| tactira_torchsig | `e6917e510d8578cfd66748f5d5ffcf923c99c42c954d6d3ee19e9998c93fc214` |
| pysayme | `da2abed5cc09e9c85f619888a6368a53c9755a4590d558b0b76c0b498619eaea` |

## Next experiment

Compare scalar invariant detection in the AST and in a disposable `scf.for`
module built for the same eligible loops. Keep the pass manager's cached input
immutable. Track the fraction lowered, reasons for rejection, verified new advice,
false positives, scan time and peak RSS. Include zero trips, mutable views,
throwing expressions and overloaded arithmetic as negative controls. Keep new
diagnostics separate so the control digests remain comparable. Stop if the
AST implementation finds the same opportunities with less machinery.
