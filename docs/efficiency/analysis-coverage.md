# Loop analysis coverage and MLIR checks

[Analysis coverage](../../tools/analysis_coverage.py) measures how much of a
committed package PySayMe understands. The package is read from a Git archive
without importing it. Run from the repository root with the project environment
active. The Python report works without Docker or LLVM.

```sh
mkdir -p build/analysis
baseline=tools/mlir/baseline.json
rev=$(jq -r .commit "$baseline")
python tools/analysis_coverage.py . src/pysayme --revision "$rev" \
  --baseline "$baseline" --markdown build/analysis/native.md > build/analysis/native.json
```

Substitute a repository path, package directory and revision to analyze another
corpus. Omit `--baseline` on the first run. Pass the resulting JSON as the
baseline after changing the analyzer. Comparisons require the same package
and resolved commit. Review changes in percentage points alongside the raw
counts. A zero denominator displays as a dash. The report records elapsed
seconds for scanning and comparison separately and peak Python process RSS
in KiB. The latter excludes the oracle process.

## Reading the report

- Loop counts cover synchronous loops in the functions selected by the
  numerical scanner. A recognized iteration has a non-opaque description.
  Explicit range bounds include symbolic expressions. Reachable CFG coverage
  requires a complete [scope graph](control-flow.md) and a reachable header.
- Scalar hints and literal origins count name loads in selected functions
  with loops. The denominator includes loads in unsupported scopes. Calls
  count repeated steps per loop, including nested calls in enclosing loops.
- Classified dependencies include carried names, shared writes and explicit
  independence. The graph and effect blockers can overlap. Each rejected
  reachable loop has one first affine rejection reason. Locations give path,
  line, zero-based column and qualified function name.
- Affine subscripts count syntactic linear index expressions relative to
  each simple range induction variable, including constants. Nested bodies
  count once per enclosing range. A whole memory model also requires a
  supported domain, body, index bounds and base. The JSON `cases` keys
  match the functions in the emitted IR.

## Differential evaluation

```sh
docker build -t pysayme-mlir:19 tools/mlir
python tools/analysis_coverage.py . src/pysayme --revision "$rev" \
  --oracle docker --emit build/analysis/loops.mlir --baseline "$baseline" \
  --markdown build/analysis/summary.md > build/analysis/coverage.json
PYSAYME_MLIR_ORACLE=docker pytest -n auto --dist=worksteal --no-cov \
  tests/test_affine_model.py tests/test_affine_oracle.py tests/test_analysis_coverage.py
```

Both oracle options also accept a local executable path. The
[Docker image](../../tools/mlir/Dockerfile) builds a C++ executable against
LLVM/MLIR 19 and runs it without network access when invoked by the tool.
One module goes to standard input. A JSON object maps function names to
`dependent`, `independent` or `unknown`. Invalid IR, missing answers and
process errors fail the run. An unsupported function is excluded from the
agreement denominator.

The [Python model](../../tools/affine_model.py) normalizes positive constant
range steps and solves pairwise index equalities for distinct iterations.
The [oracle](../../tools/mlir/oracle.cpp) uses upstream
[affine dependence analysis](https://mlir.llvm.org/doxygen/AffineAnalysis_8h_source.html)
on ordered access pairs including a store paired with itself. Both share
the source projection. Generated bounded cases independently record actual
read and write indices to catch extraction errors. Each failing pair
identifies the trip count and both index coefficients and offsets.

The projection assumes builtin range and length operations, a single stable
one-dimensional buffer with distinct elements, valid accesses and ordinary
scalar operations. Symbolic trip counts ask whether a conflict is possible
for any extent. Negative offsets after normalization, ambiguous bases, calls
in the body and branching are rejected. The model omits scalar recurrences,
implicit effects and exceptions. Memory independence alone cannot authorize
parallel execution.

The report compares the two **memory** answers. It separately records the
production effect class and parallel or concurrent advice. Review a conflicting
answer or advice against the original source before changing the gate.
An unknown production effect with a known memory result is a candidate for
further analysis. Production code never invokes either evaluation model.

The [CI job](../../.github/workflows/analysis.yml) runs on pull requests,
main pushes, weekly and on demand. It publishes the summary, JSON, emitted
IR and test results. Fixture disagreements fail CI. Coverage changes are
advisory. Refresh the [baseline](../../tools/mlir/baseline.json) deliberately
by retaining the package, commit and metrics of a reviewed report.
