# Efficiency: computational and memory waste

These checks find work the project does more slowly, more often or in more memory than
it needs. [docs/duplicates/](../duplicates/README.md) is the other family: code that
duplicates dependency or project code. [workflow.md](../workflow.md) says which checks
belong in CI and which to run by hand.

## Would numpy, more cores or a JIT run this loop faster?

- **`pysayme vectorize`**: static; a gate. Fails on a pure-Python loop over an ndarray
  that one numpy call replaces, and shows the call. About as cheap as parsing.
- **`pysayme advise`**: static; advice. Ranks loops by estimated (or, with `--profile`,
  measured) waste: vectorize, parallelize, JIT, or fix an algorithmic trap. As cheap as
  parsing, plus a cProfile run for `--profile`.
- Detail: [vectorize.md](vectorize.md).
- [xDSL evaluation](xdsl.md) covers numerical passes and the AST benchmark.
- [Type inference comparison](type-inference.md) measures how much more loop analysis type information enables.
- [Loop structure and control flow](control-flow.md) describes graph and dataflow queries.
- [Analysis coverage and MLIR checks](analysis-coverage.md) tracks blockers and compares affine memory dependencies.
- [Compiler experiments](lab.md) describes replayable facts, projections and pass trials.

## Is the same work computed twice at runtime?

- **The trace gate** (`trace = true`, `pytest --pysayme-trace`, `check --trace`):
  dynamic; a gate. Runs the tests, records costly numpy and SciPy calls, and fails on a
  call repeated on identical input bytes. Digests every traced array, so trace a chosen
  subset of tests.
- Detail: [trace.md](trace.md).

## How much memory is held or churned, and are arrays wider or more replicated than needed?

- **`pysayme peak`**: dynamic; advice. Ranks calls by memory held above their inputs,
  then reruns the top ones to name the lines live at the peak. About 2x, plus a rerun
  per ranked call. `--floor` adds whether each ranked function would lower through XLA.
- **`pysayme churn collect` / `churn report`**: dynamic; advice. One backend per run
  writes facts (memray churn, returned arrays, probes, process counters, copies); the
  policy ranks them. Cost depends on the backend, from low (memray) to a fork per probe.
- **Verdict keys** (`narrow:`, `replica:`, `broadcast:`, `retain:`, `void:`,
  `partial:`): **`pysayme churn verdicts F`** fails on new ones against the allowlist,
  and on stale entries.
- `trace-memory = true` runs the arrays backend in the same pytest run as the trace
  gate, writing facts beside the trace.
- Detail: [memory.md](memory.md).

## Do threads wait on a held GIL?

- **`pysayme churn collect --backend gil` / `churn report`**: dynamic; advice. A heartbeat
  thread wakes every millisecond through each test; a wake later than the threshold
  (20 ms) is a call that held the GIL, charged to the line it was made from. Ranks tests
  and lines by time stalled. Costs a thread wake per tick.
- **`pysayme churn gate A B`**: a gate on the same facts, when a test's or a line's
  stalled time grew between two runs.
- `advise` finds the same risk statically (`GIL_THREADS`, `NOGIL_MISSING`).
- Detail: [memory.md, How the gil backend counts](memory.md#how-the-gil-backend-counts).

## How far do threads run in parallel?

- **`pysayme churn collect --backend gil` / `churn report`**: dynamic; advice. The same
  heartbeat samples every thread every 10 ms: CPU used, time queued for a CPU, parked in
  a wait that released the GIL, or waiting for the GIL. Ranks tests by thread time spent
  waiting for the GIL, with each test's `parallelism` (process CPU over wall time) and
  serialized share, and the lines threads waited on. Costs two `/proc` reads per thread
  per sample.
- **`churn collect --backend gil --sampler py-spy`**: the same waits read from outside
  the process (py-spy and `/proc`), so not a lower bound; no stalls. Needs
  `pysayme[gil]`, ptrace and one process (no xdist).
- **`pysayme churn gate A B`**: a gate when a test's or a line's waiting time grew.
- `advise` finds pure-Python CPU work handed to threads statically (`GIL_THREADS`).
- Detail: [memory.md, How the gil backend counts](memory.md#how-the-gil-backend-counts).

## What does the GIL cost?

- **`churn collect --backend gil --python 3.14t` / `churn report A B`**: dynamic; advice.
  Runs the tests on a free-threaded build, in an environment uv makes under the project,
  with `PYTHON_GIL=0` so no import turns the GIL back on, and compares each test's wall
  time with a GIL run's: ranks tests by time saved. Costs an environment (made once, then
  reused) and a second run of the tests.
- `advise` finds, statically, threaded work the GIL serializes (`GIL_THREADS`,
  `NOGIL_MISSING`).
- Detail: [memory.md, What the GIL costs](memory.md#what-the-gil-costs).

## Did memory regress between two runs?

- **`pysayme churn diff A B`**: compares two facts files; prints per-measure deltas and
  never fails.
- **`pysayme churn gate A B`**: fails when a shared measure grew past the policy's
  limits and the run-to-run noise. Memray judges functions and tests. Costs one measured run per side.
- Detail: [memory.md, Comparing runs](memory.md#comparing-runs).

## Measurements

[validation.md](validation.md): vectorize precision on a mature numpy codebase, and the
memory instruments' measured overheads on real suites.
