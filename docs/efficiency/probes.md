# Probe isolation and verdicts

Run probes on isolated tests that can safely run repeatedly.

```sh
pysayme churn collect --backend probes --facts probes.jsonl -- tests/test_arrays.py
pysayme churn report probes.jsonl
```

The ordinary test still runs once. Observations and [array changes](memory.md#how-the-probes-backend-changes-arrays)
each run in a disposable child with a 120 second timeout.

Replays disable Python bytecode writes. If a library builds a persistent
cache on first import, add `--probe-warmup` before `--`. This runs the
ordinary test first, so it can populate that cache. Each guarded replay
then starts in a fresh interpreter. The ordinary test still runs only once
and its time is excluded from the probe budget.

For an unused-array check, add `--void-only` before `--`. This keeps the
whole-array checks and skips half-array and precision replays. The facts
header lists only `void` as measured.

To overlap isolated replays, add `--probe-jobs 4` before `--`. The default
is one. With multiple jobs, each pytest worker uses fresh interpreters and
runs up to that many whole-array fills concurrently, including in
`--void-only` mode. There are four distinct fills at most. Half-array
and precision checks can run concurrently with one another. Each half
stops at its first observed change. Extra jobs can increase memory use and run
fills that serial probing would have skipped. Use this option only when
simultaneous runs can safely share the project and any external resources.

## Estimating and limiting probe time

After the first observation, PySayMe prints the test name, number of selected
arrays and an estimated upper limit for the full replay schedule before
retries. This assumes every scheduled replay runs at the observed speed.
It accounts for eligible fills, half-array checks, rounding checks and
`--probe-jobs` concurrency. After each array it updates the time remaining
using the elapsed time for processed arrays, weighted by their planned
batches of replays. This excludes baseline observations. Early decisions
can shorten the run. Worker regrouping retries and contention can lengthen it.

Use `--probe-budget SECONDS` to limit the total time spent on isolated runs.

```sh
pysayme churn collect --backend probes --probe-budget 60 --facts probes.jsonl -- tests
```

The clock includes the first observation and runs only during probes.
Each pytest worker has its own budget for the session. Parallel replays
share that worker's deadline. At expiry PySayMe stops outstanding replays,
keeps completed arrays and records `budget` skips for unfinished arrays
and unprobed tests. Cleanup may take additional time. Ordinary tests still
run. The default has no cumulative limit.

## Selecting the child

On macOS, PySayMe starts a fresh interpreter for each replay. Linux can fork
when Python and `/proc/self/task` both report one thread. A native pool, a
live Python worker or an unavailable thread count selects fresh replay too.
The probe CLI defaults OpenBLAS, MKL and OpenMP to one thread to avoid
starting idle pools. Explicit thread settings take precedence. Boolean arrays
need one replay per region because every fill inverts the same bits.

Fresh replay selects the pytest node ID in the original working directory
with the same root and config file. It clears pytest addopts and runs without
xdist distribution. Collection and fixtures can run again. A test that depends
on state left by an earlier test may fail in isolation. The fork path inherits
collection state and runs PyTorch on one thread if PyTorch was imported.

## Interpreting results

Two observations establish the baseline when there are candidate arrays.
PySayMe keeps the order of returns within each thread. It compares the main
thread separately and matches worker sequences regardless of worker ID or
completion order. When the same calls are split differently between workers,
PySayMe retries that observation or changed run once. Persistent regrouping
makes the test or affected array inconclusive. Functions whose values vary
between observations are left out of digest comparisons.

Each replay has its own temporary directory. Use pytest's `tmp_path`,
`tempfile.TemporaryDirectory()` or `tempfile.TemporaryFile(dir=tmp_path)`
for scratch writes. In a fresh interpreter the private `TMPDIR` is available
during collection. A fork inherits files opened before the replay, so create
temporary files inside the test or its fixtures. An explicit destination
outside the private directory (even a shared `/tmp` path) is blocked.
The parent removes the private directory even if the child dies. PySayMe
compares the relative paths and contents of audited temporary outputs that
remain at teardown. If the two observations agree and changing an array
changes these files, the probe records a difference (`void: false` for a
whole-array change). Deleted files and intermediate writes are unobserved.

A `probe_skip` record gives the reason a test or array has no verdict.
An array-specific skip names its `func` and `index`.

- `failed` or `skipped` means the first observation did not pass.
- `unstable` means persistent worker regrouping or baseline disagreement on
  the outcome, return sequences or temporary outputs.
- `file_write` means a replay had unreadable outputs or attempted a blocked
  write. The report names the closest project line for the blocked write,
  such as `file_write at src/save.py:42 -> 'report.csv'`. The fact stores the
  line in `site` and the path or descriptor in `destination` when known.
  A blocked write during import sets `import_write` and records whether
  warm-up ran in `warmup`. The report suggests `--probe-warmup` unless
  it was already enabled.
  PySayMe blocks audited opens for writing outside the private directory
  and direct writes to unrecognized file handles or descriptors above 2.
  These checks also cover local tests and fixtures excluded from profiling.
  Their temporary outputs still count when comparing replays.
  A blocked baseline skips the test. A write specific to a changed array skips
  that array alone. The ordinary test can still write.
- `died` means a child failed to produce a result, including a timeout or
  abnormal exit. Losing any observation or changed run discards all probe
  results for that test. Collection and the CLI commands judging these facts
  exit 2 and name the failed test.

Probes cannot isolate effects during collection, native writes, subprocess
activity or network requests. A verdict describes the observed returns and
test outcome. It cannot establish that a value is unused outside that scope.
