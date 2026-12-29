# Probe isolation and verdicts

Run probes on isolated tests that can safely run repeatedly.

```sh
pysayme churn collect --backend probes --facts probes.jsonl -- tests/test_arrays.py
pysayme churn report probes.jsonl
```

The ordinary test still runs once. Observations and [array changes](memory.md#how-the-probes-backend-changes-arrays)
each run in a disposable child with a 120 second timeout.

## Selecting the child

On macOS, PySayMe starts a fresh interpreter for each replay. Linux can fork
when Python and `/proc/self/task` both report one thread. A native pool, a
live Python worker or an unavailable thread count selects fresh replay too.

Fresh replay selects the pytest node ID in the original working directory
with the same root and config file. It clears pytest addopts and runs without
xdist distribution. Collection and fixtures can run again. A test that depends
on state left by an earlier test may fail in isolation. The fork path inherits
collection state and runs PyTorch on one thread if PyTorch was imported.

## Interpreting results

Two observations establish the baseline when there are candidate arrays.
PySayMe keeps the order of returns within each thread. It compares the main
thread separately and matches worker sequences regardless of worker ID or
completion order. A change in how a pool distributes work can still change
these sequences. Functions whose values vary between observations are left
out of comparisons.

A `probe_skip` record gives the reason a test has no verdict.

- `failed` or `skipped` means the first observation did not pass.
- `unstable` means the observations disagreed on the outcome or return sequences.
- `file_write` means project code attempted file output. PySayMe blocks audited
  opens for writing and direct writes to standard Python file handles or
  descriptors above 2 in the probe. The ordinary test can still write.
- `died` means a child failed to produce a result, including a timeout or
  abnormal exit. Losing any observation or changed run discards all probe
  results for that test. Collection and the CLI commands judging these facts
  exit 2 and name the failed test.

Probes cannot isolate effects during collection, native writes, subprocess
activity or network requests. A verdict describes the observed returns and
test outcome. It cannot establish that a value is unused outside that scope.
