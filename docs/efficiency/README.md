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

## Is the same work computed twice at runtime?

- **The trace gate** (`trace = true`, `pytest --pysayme-trace`, `check --trace`):
  dynamic; a gate. Runs the tests, records costly numpy and SciPy calls, and fails on a
  call repeated on identical input bytes. Digests every traced array, so trace a chosen
  subset of tests.
- Detail: [trace.md](trace.md).

## How much memory is held or churned, and are arrays wider or more replicated than needed?

- **`pysayme peak`**: dynamic; advice. Ranks calls by memory held above their inputs,
  then reruns the top ones to name the lines live at the peak. About 2x, plus a rerun
  per ranked call.
- **`pysayme churn collect` / `churn report`**: dynamic; advice. One backend per run
  writes facts (memray churn, returned arrays, probes, process counters, copies); the
  policy ranks them. Cost depends on the backend, from low (memray) to a fork per probe.
- **Verdict keys** (`narrow:`, `replica:`, `broadcast:`, `retain:`, `void:`,
  `partial:`): `gate.check_facts` fails on new ones against the allowlist, from Python.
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

## Did memory regress between two runs?

- **`pysayme churn diff A B`**: compares two facts files; prints per-measure deltas and
  never fails.
- **`pysayme churn gate A B`**: a gate. Fails when a measure grew past the policy's
  limits and the run-to-run noise. Costs one measured run per side.
- Detail: [memory.md, Comparing runs](memory.md#comparing-runs).

## Measurements

[validation.md](validation.md): vectorize precision on a mature numpy codebase, and the
memory instruments' measured overheads on real suites.
