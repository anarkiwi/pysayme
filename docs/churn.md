# Memory facts: peak and churn, measured apart from how they are judged

`pysayme peak` and `pysayme churn` measure how a test suite uses memory and write what
they measure to a facts file. A policy reads the facts and decides what to report. The
default policy ships with pysayme. A consumer with other limits, such as a 2 GB worker, a
latency budget or a GPU port, can tune it with a TOML file, or read the facts directly and
write their own.

Nothing here fails a build. `peak` and `churn report` are advice, and exit 0 whatever
they find.

## Two kinds of memory use

- **Peak** is the most a call held at once, above what was held when it started. It
  decides whether the work fits.
- **Churn** is what a call allocated and freed on its way, the peak included. It decides
  allocator and page-fault traffic. A line that peaks at 58 MB can allocate 381 MB over a
  run.

Each has its own backend, and both write to the same facts file.

| Metric | `tracemalloc` backend (`peak`) | memray backend (`pysayme[churn]`) |
|---|---|---|
| `peak`, `over`, `kept`, `input`, `result` per call | exact | absent (memray has no call boundaries) |
| `volume`, `allocations` | absent | exact, per line and dependency line |
| `lifetime` | absent | exact (frees are matched by address) |
| `outlived`, `mapped` | absent | exact |
| per test | yes | yes |
| overhead | about +80% | +30% on two test files; within noise on 1 563 tests |

Each file's header says which metrics its backend measures (`exact`) and which it cannot
(`absent`).

## Commands

```bash
pysayme peak -- -n 4 tests                        # rank calls by peak, name the lines
```
```bash
pysayme peak --facts f.jsonl -- -n 4 tests        # ... and keep the facts
```
```bash
pysayme churn collect --backend memray --facts f.jsonl -- -n 4 tests
```
```bash
pysayme churn collect --backend tracemalloc --append --facts f.jsonl -- -n 4 tests
```
```bash
pysayme churn report f.jsonl --policy p.toml      # judge saved facts; runs no test
```

- **`peak`** runs the tests under the `tracemalloc` survey and ranks calls with the
  default policy. Each top call's test is then rerun alone, watching only that function.
  The rerun names the lines live at its peak, inside dependencies too (`proj.py:5 ->
  numpy/lib/_arraypad_impl.py:115`). It also names the peak inside each C call, charged
  to the line that made the call. `--no-focus` skips the reruns.
- **`churn collect`** runs the tests with one backend and writes facts only. Without
  `--append` it starts the file afresh. `--native` records native stacks (memray);
  `--keep-captures DIR` keeps memray's capture files.
- **`churn report`** applies the policy to facts files, merged. It prints the peak
  sections if `tracemalloc` facts are present, and the churn sections if memray facts are.

memray is an optional dependency: `pip install 'pysayme[churn]'` (Linux and macOS).
Under pytest-xdist each worker appends its own records to the file, under a lock.

## The facts file (schema 1)

JSON Lines. Each process that watched tests appends a `run` header, then its records.
`pysayme.churn.load(paths)` merges any number of files.

| Record | Backend | Holds |
|---|---|---|
| `run` | both | schema version, tool version, Python, numpy and SciPy versions, backend, recording floor, caps, and each metric's exactness |
| `function` | `tracemalloc` | one function in one process: calls over the floor, call records dropped by the caps, and per input-size bucket (powers of two) a histogram of `excess`, `over`, `kept`, `input` and `result` |
| `call` | `tracemalloc` | one call over the floor: `test`, `excess`, `over`, `given`, `made`, `kept`, `within`, `imported`, `first_at_size`, and for a first call `later` |
| `totals` | `tracemalloc` | one function in one process, over every call: calls, input bytes, excess |
| `tracemalloc` | `tracemalloc` | a test that drove `tracemalloc` itself, and what it did |
| `site` | memray | one project line, the dependency line beneath it (`within`), its function, heap `volume`, `mapped` bytes, `allocations`, bytes `freed` and `outlived` within their test, a size histogram, a lifetime histogram, and the eight tests that allocated most there |
| `volume` | memray | one function in one process: bytes and allocations of its own (`self`) and with its callees (`inclusive`) |
| `test` | memray | one test: whether it was tracked, its volume, mapped bytes, allocations, peak and bytes left allocated |

The fields, in short:
- **`excess`** is the most a call held above its start.
- **`over`** is `excess` less the larger of its inputs and its result. It is what the call
  held beyond the data it was handed and gave back.
- **`kept`** is what stayed allocated after the call returned, less its result.
- **`within`** (on a call) is the callee its peak was reached inside.

Histograms have power-of-√2 bins, signed, with an exact count, sum, minimum and maximum
and the test that set the maximum. Two histograms merge exactly, so worker files and runs
combine without loss.

A line key is `path:lineno#hash`, the hash taken over the stripped source line, so keys
survive edits that only move lines. Dependencies are named from their package directory
on (`numpy/_core/numeric.py:232`), the standard library from its directory on
(`ast.py:50`).

### How the `tracemalloc` survey measures

`sys.monitoring` numbers each project call. Each call resets the `tracemalloc` peak at its
entry, so a nested call keeps its own peak, and the parent folds it into its own.
- **Inputs** count the arrays of any array-API library, in containers and in objects'
  fields, each buffer once.
- **The result** counts the arrays returned.
- **Tests that drive `tracemalloc`** (start, stop, clear, reset) are survived where
  possible and named.

The survey keeps every call over the floor in the histograms. Per function and process it
keeps call records for:
- every first call at an input size, up to 64, among the first 1 024 sizes;
- every call that imported a module, up to 64;
- of the rest, the most `over`, and the most `over` per power of two of `over`.

That is enough for the default ranking at any power-of-two `min-bytes`.

### How the memray backend attributes

One `memray.Tracker` runs per test. When the test ends, its capture is read back and
folded, then deleted. Each allocation's stack, innermost first, is walked:
- **The project line** is the innermost frame that is the project's and not a test's.
- **The dependency line** is the frame beneath it, if that frame is not the project's.
- **An allocation with no project frame** goes to `(test)` if a test frame made it, else
  to `(other)`.
- **Functions** are named as `co_qualname` names them: `Class.method`,
  `outer.<locals>.inner`, a generator expression under its function.

**Lifetime** is measured on an allocation clock: the bytes the process allocated between
an allocation and its free. It does not depend on machine speed, and reads as "how much
else was allocated while this was alive". A large volume with a short lifetime is a
buffer made and dropped over and over. Whatever a test has not freed by its end is
`outlived`.

Limits:
- Python's small objects (pymalloc) are not seen. Every array buffer is.
- A `realloc` reads as a free and a new allocation.
- Stacks are cut at 64 frames, keeping the innermost.

### Joining the two

`Facts.functions()` joins memray's `volume` records with the survey's `totals`, of the
same tests:
- **`amplification`** is inclusive volume over the input bytes of every call.
- **`recycling`** is inclusive volume over every call's excess summed: how many times the
  function's peak was allocated and freed again.

Both are raw. A function handed only a path or a count has a tiny input and a huge
amplification; the policy floors it.

```python
from pysayme import churn

facts = churn.load(["f.jsonl"])
rows = facts.functions(metric="over", percentile=95)
```

## The default policy

`pysayme.policy` reads loaded facts and nothing else. Its settings come from a TOML file
(`--policy`, top level or a `[policy]` table), overridden by the command line. An unknown
key is an error.

```toml
min-bytes = 1048576            # peak: smallest `over` ranked
by = "ratio"                   # peak: "ratio" (over for its size) or "bytes"
top = 10                       # peak: calls to rank; 0 for all
include-first-calls = false    # peak: rank one-time costs too
include-imports = false
churn-by = "volume"            # lines: volume, allocations, outlived or mapped
churn-functions-by = "self"    # functions: self, inclusive or amplification
churn-input-floor = 65536      # amplification: least input a call counts as handed
churn-min-bytes = 16777216     # lines and functions: least volume ranked
churn-top = 10
include-test-lines = false
```

The peak rules:
- **Ranking.** Each function is ranked by one call, the one with the most `over` (or the
  most for its size), at least `min-bytes`. A call whose peak was reached inside a callee
  is listed under that callee.
- **One-time costs.** These are left out and listed apart:
  - a first call at its input size that a later call as large held under half of, having
    left at least half the difference allocated (a cache filled, a plan made);
  - a call that imported a module and left half its peak behind.

The churn rules:
- **Lines** are ranked by `churn-by`. Each is printed with:
  - its dependency line;
  - its mean allocation size;
  - its median lifetime;
  - the share freed within its test;
  - the test that allocated most there.
- **Functions** are ranked by their own volume by default:
  - by `inclusive`, the dispatch wrappers every call passes through come first;
  - by `amplification`, the drivers handed a path that read their own data come first.

  Each function is printed with both ratios where both backends were loaded.
- **Untracked tests** are named.

## On a real suite

sigmfalyzer: 40 test files, 1 563 tests, `-n 4`.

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

## Not built

- **`churn export`:** pprof, with `alloc_space`, `alloc_objects`, `peak_space` and
  `kept_space` sample types, for `pprof`, speedscope or Pyroscope.
- **`churn diff`:** per-key deltas between two runs, as facts, for a CI job's own
  thresholds.
- **A noise estimate in the header:** one file run twice, the spread per key.
