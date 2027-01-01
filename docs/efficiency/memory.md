# Memory facts: peak and churn, measured apart from how they are judged

`pysayme peak` and `pysayme churn` measure how a test suite uses memory and write what
they measure to a facts file. A policy reads the facts and decides what to report. The
default policy ships with pysayme. A consumer with other limits, such as a 2 GB worker, a
latency budget or a GPU port, can tune it with a TOML file, or read the facts directly and
write their own.

`peak` and `churn report` are advice, and exit 0 whatever they find. Two commands judge
saved facts and fail a build: `churn gate` on a regression between two runs
([A regression gate](#a-regression-gate)), and `churn verdicts` on a new memory finding
against the allowlist ([Verdicts](#verdicts-findings-a-gate-fails-on)).

## Retention across distinct inputs

Run a synchronous Python function with distinct integer keys in the same interpreter.

```sh
pysayme retention myproject.cache:lookup --runs 8 --min-bytes 4096
```

The function receives `0` through `7` in this example. For other inputs, write
a one-argument wrapper that uses the key to select a different input. The
command imports from the current directory and installed packages. It runs
real code with its usual side effects. Use a target that is safe to repeat.

PySayMe discards each result and collects garbage before sampling live
allocations. The first call sets the baseline. The report separates sites
that grew on every subsequent call from other sites with net growth. The
latter include caches that filled and then plateaued. Their final bytes
include allocations from the first call. Both sections require net growth
of at least `--min-bytes`. At least three calls are required. The default
is five. Test beyond a bounded cache's capacity to see it plateau.

For expensive runs, `--net-only` executes all calls and takes just two
snapshots, after the first and last calls. It reports net growth alone
because it cannot distinguish sustained growth from a plateau. To exclude
the cost of lazy imports, use `--preload MODULE` once per module. These
imports run before tracing, so their allocations are outside the report.

PySayMe includes live tracemalloc blocks whose recorded stack contains
the target file or starts in Python's threading or thread pool module.
It groups retained bytes by the project frame nearest the allocation and its
next project caller when available. Calls to a shared allocator from different
lines therefore have separate growth histories and thresholds. When
a worker stack has no project frame, PySayMe reports the allocation line
itself, which can be in the standard library. The default depth is 16.
Increase `--frames` to reach deeper callers, or use `--frames 1` for
faster process-wide sampling without caller attribution.

Join workers before returning and avoid unrelated background work, which
can also appear in the report. Native allocators outside tracemalloc and
stacks too deep to include either source can escape detection. For separate
processes use `churn collect --repeat` to measure run-to-run variation.

## Memory across notebook cells

In IPython or Jupyter, run `%load_ext pysayme.cells` once. After each cell,
PySayMe prints the kernel's resident memory in bytes, the change since the
previous cell and the total change since loading the extension. Use
`%unload_ext pysayme.cells` to stop, or `%reload_ext pysayme.cells` to reset
the baseline. Sampling keeps no references to cell outputs.

Repeated positive changes can reveal accumulating memory. RSS includes
background work, IPython output history and memory an allocator keeps for
reuse. It cannot by itself establish a leak or identify the retaining object.

## Two kinds of memory use

- **Peak** is the most a call held at once, above what was held when it started. It
  decides whether the work fits.
- **Churn** is what a call allocated and freed on its way, the peak included. It decides
  allocator and page-fault traffic. A line that holds little at once can allocate many
  times that over a run.

Each has its own backend, and both write to the same facts file. A third backend,
`arrays`, measures what project functions return: how wide their arrays are for the values
they hold, and whether they repeat memory already held. A fourth, `probes`, changes a
returned array and records what changed downstream. A fifth, `process`, records what each
test cost the process: page faults, its resident high-water mark and the malloc arena. A
sixth, `copies`, records the bytes numpy's copying and converting calls left held, and the
dtypes they converted between, by the project line that made them. A seventh, `gil`,
measures time rather than memory: how long each test's threads waited on a call that held
the GIL, by the line that made it, and how far its threads ran in parallel, with the lines
they queued behind the GIL on.

| Metric | `tracemalloc` backend (`peak`) | memray backend (`pysayme[churn]`) |
|---|---|---|
| `peak`, `over`, `kept`, `input`, `result` per call | exact | absent (memray has no call boundaries) |
| `volume`, `allocations` | absent | exact, per line and dependency line |
| `lifetime` | absent | exact (frees are matched by address) |
| `outlived`, `mapped` | absent | exact |
| per test | yes | yes |
| overhead | about 2x | low |

Measured overheads are in [validation.md](validation.md#memory-instruments).

Each file's header says, for every metric, whether its backend measures it (`exact`),
measures part of it (`sampled`, `bounded`, `per test`), or cannot see it (`absent`).

## Instruments

Every instrument here measures and writes facts, or prints what it found. None of them
fails a build: the policy (`churn report`, `churn gate`, `churn verdicts`) and the trace
gate judge.

| Instrument | Entry point | Records | Overhead | Where it is described |
|---|---|---|---|---|
| peak survey (`tracemalloc`) | `pysayme peak`; `churn collect --backend tracemalloc` | `function`, `call`, `totals`, `tracemalloc` | about 2x; grows with project calls and the arrays they are handed | [How the `tracemalloc` survey measures](#how-the-tracemalloc-survey-measures) |
| peak focus | `pysayme peak` unless `--no-focus` is set | live allocation sites and their subtotal against focus excess, printed | one test rerun by default, snapshots at geometrically spaced increases | [Reading the peak breakdown](focus.md#reading-the-peak-breakdown) |
| memray | `churn collect --backend memray` (`pysayme[churn]`) | `site`, `volume`, `test` | low | [How the memray backend attributes](#how-the-memray-backend-attributes) |
| arrays | `churn collect --backend arrays`; `trace-memory = true` | `array`, `replica`, `retain`, `kernel` | about 2x | [How the arrays backend measures](#how-the-arrays-backend-measures), [Arrays beside a trace](#arrays-beside-a-trace-trace-memory) |
| probes | `churn collect --backend probes` | `probe`, `probe_skip` | isolated observations and one child per change, 120 s limit per child | [How the probes backend changes arrays](#how-the-probes-backend-changes-arrays) |
| process counters | `churn collect --backend process` | `process` (with `children_*`) | about 2x | [How the process backend counts](#how-the-process-backend-counts) |
| copies | `churn collect --backend copies` | `copy`, `tracemalloc` | 2x to 3x | [How the copies backend sees a copy](#how-the-copies-backend-sees-a-copy) |
| GIL stalls and waits | `churn collect --backend gil` | `gil`, `gil_site`, `gil_wait_site` | a thread wake per tick (1 ms); two `/proc` reads per thread per sample (10 ms) | [How the gil backend counts](#how-the-gil-backend-counts) |
| GIL waits from outside | `churn collect --backend gil --sampler py-spy` (`pysayme[gil]`) | `gil`, `gil_wait_site` | py-spy reading the process's memory and two `/proc` reads per thread per sample (10 ms); ptrace; no xdist | [The py-spy sampler](#the-py-spy-sampler) |
| GIL cost | `churn collect --backend gil --python 3.14t`, then `churn report A B` | `gil` records of a free-threaded run | an environment uv makes once, then a second run of the tests | [What the GIL costs](#what-the-gil-costs) |
| worker processes | every backend above but probes; `--no-children` turns it off | each worker's records and a `process` record with its `parent` | pysayme's imports per spawned interpreter, then its backend's | [Worker processes](#worker-processes) |
| run-to-run noise | `churn collect --repeat N` | `noise`, `noise_run` | N runs | [Comparing runs](#comparing-runs) |
| deltas | `churn diff A B` | one JSON line per changed measure | none: reads two files | [Comparing runs](#comparing-runs) |
| XLA coverage check | `pysayme peak --floor` | printed under each ranked call | imports the ranked functions' modules; runs none of them | [The XLA coverage check](#the-xla-coverage-check-peak---floor) |
| repeated computation | `trace = true`, `pytest --pysayme-trace`, `check --trace` | the trace file | digests every traced array; see trace.md | [trace.md](trace.md) |

What every backend can and cannot see:
- **torch and other array libraries**: tensors and array-API arrays are recognised by type,
  and torch is never imported by pysayme. Values are read on the CPU only; an array on a
  device is recorded by dtype, shape and device, never copied or synchronised (`values:
  "skipped: device"`). No backend measures device memory, and `tracemalloc` cannot see
  torch's CPU allocator either: only memray sees a CPU tensor's buffer. See
  [What a backend reads of a value](#what-a-backend-reads-of-a-value) and
  [Other libraries' arrays](#how-the-arrays-backend-measures).
- **numba**: a compiled kernel runs no Python, so nothing inside it is seen. The arrays
  backend puts what a project function returns after calling one down to that function,
  with a `kernel` field and a `kernel` record for the calling line.
- **Worker processes**: followed while they exit normally; see
  [Worker processes](#worker-processes) for what is lost.
- **Probe isolation** uses a fresh interpreter on macOS and whenever the parent
  has other threads. See [Probe isolation and verdicts](probes.md).

## Commands

```bash
pysayme peak -- -n 4 tests                        # rank calls by peak, name the lines
```
```bash
pysayme peak --facts f.jsonl -- -n 4 tests        # ... and keep the facts
```
```bash
pysayme peak --floor -- -n 4 tests                # ... and say which would lower through XLA
```
```bash
pysayme churn collect --backend memray --facts f.jsonl -- -n 4 tests
```
```bash
pysayme churn collect --backend tracemalloc --append --facts f.jsonl -- -n 4 tests
```
```bash
pysayme churn collect --backend arrays --append --facts f.jsonl -- -n 4 tests
```
```bash
pysayme churn collect --backend probes --append --facts f.jsonl -- -n 4 tests
```
```bash
pysayme churn collect --backend process --append --facts f.jsonl -- -n 4 tests
```
```bash
pysayme churn collect --backend copies --append --facts f.jsonl -- -n 4 tests
```
```bash
pysayme churn collect --backend gil --stall-ms 20 --sample-ms 10 --append --facts f.jsonl -- -n 4 tests
```
```bash
pysayme churn collect --backend gil --sampler py-spy --facts s.jsonl -- tests   # pysayme[gil]
```
```bash
pysayme churn report f.jsonl --policy p.toml      # judge saved facts; runs no test
```
```bash
pysayme churn verdicts f.jsonl --policy p.toml    # exit 1 on a new memory finding
```
```bash
pysayme churn collect --backend memray --repeat 2 --facts a.jsonl -- -n 4 tests
```
```bash
pysayme churn diff a.jsonl b.jsonl --out d.jsonl  # per-measure deltas, as facts
pysayme churn gate a.jsonl b.jsonl                # exit 1 on a regression
```

- **`peak`** runs the tests under the `tracemalloc` survey and ranks calls with the
  default policy. By default, focus reruns the test for the highest resident peak.
  The rerun lists live allocations, including those inside dependencies (`proj.py:5 ->
  numpy/lib/_arraypad_impl.py:115`). Their subtotal is compared with the rerun's own
  traced growth above entry. The report labels any positive remainder **not itemised**
  and flags a subtotal that exceeds net growth. C call peaks and RSS are separate
  measurements. See [Reading the peak breakdown](focus.md#reading-the-peak-breakdown)
  for the snapshot limits and how a pause for Numba compilation affects the comparison.
  Peak reports use B, KiB and MiB. Other sections formatted by `churn.mb` use decimal
  kB (1,000 bytes) and MB (1,000,000 bytes). Saved facts keep sizes in bytes.
  To measure variation, use `pysayme peak --repeat 4 -- tests`. Each survey
  runs the tests in a fresh process. The first sets the ranking and focus
  target. Additional surveys provide a range of observed peak gaps without
  multiplying focus reruns. The gap is zero when a different function wins.
  A survey is comparable when the winning worker also saw the target function
  in the original test and a second eligible function. Saved facts retain
  these measurements for `churn report` in separate `resident_survey` records.
  `--focus-all` reruns every listed test call. `--no-focus` skips reruns. `--floor` adds, for each
  ranked function, whether it would lower through XLA
  ([The XLA coverage check](#the-xla-coverage-check-peak---floor)).
  Focus snapshots are taken at geometrically spaced memory increases. Each focus rerun
  shows progress and stops after 1800 seconds by default; `--focus-timeout SECONDS`
  changes that bound. A timeout preserves the latest complete checkpoint when
  available. See [partial focus and startup filtering](focus.md).
  Focus reports peak resident memory for the call. When the process high-water
  mark cannot be reset, a new process record during the call gives its peak.
  Otherwise focus labels the largest observed RSS sample as a sampled peak.
  Samples can miss short spikes. The untracked estimate shows positive RSS
  growth beyond traced growth, with a sampled call site when available.
  This residual can include runtime and measurement overhead.
  At the peak, focus inspects large arrays held by the active call stack and reports
  narrower fitting integer dtypes, ranges, and allocation sites. It also flags candidate
  packed/split arrays and arrays built by `repeat(arange(...), counts)`; those matches
  are suggestions to inspect, not proof of wasted storage. Unsupported dtypes and empty
  arrays have no reported range.
- **`churn collect`** runs the tests with one backend and writes facts only. Without
  `--append` it starts the file afresh. `--native` records native stacks (memray);
  `--keep-captures DIR` keeps memray's capture files. The worker processes tests start
  write facts too ([Worker processes](#worker-processes)); `--no-children` (or
  `PYSAYME_CHILDREN=0`) measures the test processes alone. `--python` runs the gil
  backend's tests under another interpreter ([What the GIL costs](#what-the-gil-costs)).
  `--sampler py-spy` samples the gil backend's threads from outside the test process
  ([The py-spy sampler](#the-py-spy-sampler)).
  See [Interrupted collections](#interrupted-collections) for recovering completed tests.
- **`churn report --reached-by NODEID`** runs the selected tests to [filter
  sites](../workflow.md#reports-for-selected-tests). Saved totals still cover the original run.
- **`churn report`** applies the policy to facts files, merged. It prints the peak
  sections if `tracemalloc` facts are present, the churn sections if memray facts are,
  the returned-array sections if `arrays` facts are, the probe sections if `probes`
  facts are, the tests' process counters if `process` facts are (joined by test id with
  memray's `test` records where both were loaded), the copy sections if `copies`
  facts are (joined by line key with memray's `site` records), and the GIL stall
  and wait sections if `gil` facts are, with what the GIL costs where a free-threaded
  run's `gil` facts are loaded beside a GIL run's.
- **`churn verdicts`** judges the arrays, copies and probes facts' findings against
  `[tool.pysayme.allow]` (`--config`, default `pyproject.toml`) with the policy
  (`--policy`); `--all` prints allowlisted findings too. See
  [Verdicts](#verdicts-findings-a-gate-fails-on).

- **`churn collect --repeat N`** runs the tests N times. It keeps the first run's facts and
  adds the spread of every measure over all N: a noise estimate for `churn diff`.
- **`churn diff A B`** compares two facts files measure by measure and prints one JSON
  line per measure that changed (`--all`: every measure), to stdout or `--out`. It judges
  nothing and exits 0; a CI job applies its own thresholds.
- **`churn gate A B`** (or `--deltas D`, a `churn diff` output) applies the policy's
  regression limits to the same deltas. It exits 1 on a regression, 2 without facts. See
  [A regression gate](#a-regression-gate).

`peak` and `churn report` take `--policy FILE` and override its settings for one run:
`--top N` (`top`), `--min-bytes N` (`min-bytes`), `--by ratio|bytes` (`by`); `churn
report` also takes `--churn-by` (`churn-by`), `--churn-functions-by`
(`churn-functions-by`), `--churn-top N` (`churn-top`) and `--process-by` (`process-by`).
`churn collect --min-bytes` sets the recording floor instead: the tracemalloc survey's
smallest excess kept (default 1048576), the arrays backend's smallest array measured
(4096) and the probes backend's smallest array probed (65536). `churn gate` takes
`--ratio`, `--min-bytes`, `--min-count` and `--min-seconds` ([A regression
gate](#a-regression-gate)).

memray is an optional dependency: `pip install 'pysayme[churn]'` (Linux and macOS); py-spy,
for the gil backend's `--sampler py-spy`, is another: `pip install 'pysayme[gil]'`.
Under pytest-xdist each worker appends its own records to the file, under a lock.

## The facts file (schema 1)

JSON Lines. Each process that watched tests appends a `run` header, then its records.
`pysayme.churn.load(paths)` merges any number of files.

| Record | Backend | Holds |
|---|---|---|
| `run` | both | schema version, tool version, Python, numpy and SciPy versions, backend, recording floor, caps, and each metric's exactness; the gil backend's adds `sampler` (`heartbeat` or `py-spy`), `threshold` and `tick` (heartbeat), `rate` and `clock_offset` (py-spy), `sample`, `switch_interval`, `gil_enabled`, `free_threaded` and `python` (`version`, `executable`) |
| `function` | `tracemalloc` | one function in one process: calls over the floor, call records dropped by the caps, and per input-size bucket (powers of two) a histogram of `excess`, `over`, `kept`, `input` and `result` |
| `call` | `tracemalloc` | one call over the floor: `test`, `excess`, `over`, `given`, `made`, `kept`, `within`, `imported`, `first_at_size`, and for a first call `later` |
| `totals` | `tracemalloc` | one function in one process, over every call: calls, input bytes, excess |
| `tracemalloc` | `tracemalloc`, `copies` | a test that drove `tracemalloc` itself, and what it did |
| `site` | memray | one project line, the dependency line beneath it (`within`), its function, heap `volume`, `mapped` bytes, `allocations`, bytes `freed` and `outlived` within their test, a size histogram, a lifetime histogram, and the eight tests that allocated most there |
| `volume` | memray | one function in one process: bytes and allocations of its own (`self`) and with its callees (`inclusive`) |
| `test` | memray | one test: whether it was tracked, its volume, mapped bytes, allocations, peak, bytes left allocated and number of allocating threads |
| `array` | `arrays` | one function, return position and dtype in one process: calls, a histogram of bytes, `fits`, `min`, `max`, `ranges` (element count -> `[min, max]`), `ranges_dropped`, `nonfinite`, `distinct`, `inherited`, `constant`, `axes`, `views`, `view_ratio`, the eight tests that returned the most bytes, `device` (where its memory was: `cpu`, `cuda:0`, comma-joined), `values` (`skipped: device` or `skipped: dtype` when some returns' values were not read; absent when every one was) and `kernel` (the numba kernels the function called, when any) |
| `kernel` | `arrays` | one project line, its function and the numba kernel (`path:qualname` of its Python function) it called: calls, and the eight tests that called it most |
| `replica` | `arrays` | one function and return position, and the function whose live returned array it repeated (`held`): how many times, and the largest bytes |
| `probe` | `probes` | one array a project function returned to a project caller, probed in one test: `test`, `func`, `index`, `bytes`, `dtype`, `shape`, the values project code returned after it (`downstream`) and those holding a non-float value (`decisions`), the functions left out as `unstable`, whether a change could be `applied`, and whether every value downstream and the outcome held under every fill of the whole array (`void`), of each half along each axis (`halves`, `"0:lo"` -> bool), and, for `float64` or `complex128`, whether every non-float value and the outcome held when rounded (`round`) |
| `probe_skip` | `probes` | a test or array without a verdict and its reason, one of `failed`, `skipped`, `died`, `unstable` or `file_write`. See [Probe isolation and verdicts](probes.md). |
| `process` | `process` | one test: `minor_faults` and `major_faults` over it, the resident set at its start and end (`rss_start`, `rss_end`) and its high-water mark during it (`rss_peak`), in bytes, and glibc's malloc arena after it (`malloc`: `arena`, `in_use`, `free`, `mapped`, `releasable`, `arena_grown`); each `absent` where it cannot be read |
| `process` (worker) | `tracemalloc`, memray, `arrays`, `copies`, `process`, `gil` | one worker process a test started: the test's id (`test`), its `pid`, its `parent` pid, how it started (`start`: `spawn` or `fork`), the `backend`, and the counters above over its life |
| `copy` | `copies` | one line key (as `site` names it), function, callable and dtype pair (`from`, `to`) in one process: calls, the bytes they left held (`copied`, and a histogram), the calls that copied nothing (`none`), the eight tests with the most bytes, `direction` (`same`, `h2d`, `d2h` or `d2d`) and, for torch's calls, `bytes_from: "shape"` |
| `gil` | `gil` | one test: its `wall` time, the process's CPU over it (`cpu`, native threads included) and `parallelism` (`cpu / wall`), the heartbeat's `ticks`, the most other `threads` alive at once, the holds (`stalls`), their total (`stalled`) and longest (`max_stall`), the stalls two or more threads ran through (`contended`, `contended_stalled`), the thread `samples`, the Python threads' CPU (`python_cpu`), their thread-seconds `running`, `queued` for a CPU, `parked` and `gil_waiting`, the wall time of samples that ran one thread at a time while two or more wanted to (`serialized`), times in seconds, `switch_interval`, `gil_enabled`, `free_threaded`, and whether a phase `failed`; with the GIL disabled every count but `wall`, `cpu` and `parallelism` is `absent`. A worker process's adds its `pid` and `parent` |
| `gil_site` | `gil` | one line key (as `site` names it) and test a hold was charged to: its `source` line, whether it is `project` code, the holds (`count`), their total (`stalled`) and longest (`max_stall`) |
| `gil_wait_site` | `gil` | one line key and test threads waited for the GIL on: its `source` line, whether it is `project` code, the `samples` that found a thread waiting there, and the thread-seconds they waited (`waited`) |
| `retain` | `arrays` | one function and the place in its return (`where`) of views of a larger buffer: calls, the largest buffer (`root`) and its view's bytes (`view`), the checks that found only such views holding it (`held`), the bytes they kept alive for nothing (`drag`), the largest buffer-to-views ratio confirmed, and the test of the last |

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

### Which code is the project's

A file is project code for every backend when `pysayme check` would check it: it lies
under one of `[tool.pysayme]`'s absolute or config-relative `roots` (`["."]`
by default), and no `exclude` glob matches its relative path (`trace.in_scope`). Test
code inside the config directory (a `tests/` directory, `test_*.py`, `conftest.py`) is still told apart, as tests,
whether or not a root names it. Anything else, such as `scripts/` outside the roots or a
module a test writes under `/tmp`, is a dependency: its frames are not watched, and its
allocations are charged to the project line that called into it. `PYSAYME_ROOTS` and
`PYSAYME_EXCLUDE` (joined by `os.pathsep`) override the table. Every backend names files,
functions (`path:qualname`) and lines (`path:lineno#hash`) through one `pysayme.naming`,
so facts from two backends join on the same keys. The tracemalloc, memray, arrays,
copies, process and gil backends share one pytest lifecycle and one way of following
worker processes (`pysayme.backend`): each supplies a watch that holds only what it
measures. A test's facts begin before its setup and end after its teardown. A watch that
traces with `tracemalloc` stops the tracing it started when the session ends, and leaves
running a tracing that was on before it.

### What a backend reads of a value

Every backend looks at the arguments and returns of project code, `self` included, and
reads them from their type (`pysayme.arraylike`). A project class may define
`__getattribute__` or `__getattr__`, and a half-built object's may raise anything. So no
backend asks an object for an attribute through its own lookup, nor calls `isinstance`,
which asks for `__class__`:
- whether a value is an array, a tuple, a dict or a scalar is read from `type(value)`;
- an object's fields come from its instance dictionary, read through
  `object.__getattribute__` when its type keeps it in CPython's own slot. The arrays
  and probes backends also read dataclass slots through their member descriptors;
- a property, a descriptor with a Python `__get__`, and an attribute only
  `__getattr__` serves read as absent.

A project's attribute accessors (`__getattribute__`, `__getattr__`, `__setattr__`,
`__delattr__`, and a descriptor's `__get__`, `__set__` and `__delete__`;
`trace.ACCESSORS`) are not watched by the `tracemalloc` survey, the arrays, probes or copies
backends. One runs on every attribute access, so watching it as a call multiplies a
survey's cost by the accesses made, and a getter that returns an array it holds made
nothing: its returns would read as replicas of the array it holds. What an accessor
allocates is charged to the call that made the access.

The copies backend still evaluates a call's `dtype` argument again in the calling frame,
as the line itself did (see below); a hook that raises there makes the dtype `?`.

### How the `tracemalloc` survey measures

`sys.monitoring` numbers each project call. Each call resets the `tracemalloc` peak at its
entry, so a nested call keeps its own peak, and the parent folds it into its own.
- **Inputs** count the arrays of any array-API or DLPack library and torch tensors, in
  containers and in objects' fields, each buffer once. `tracemalloc` sees numpy's buffers
  but not torch's allocator, nor any device's memory: a tensor counts in a call's inputs
  and result, never in its `excess`. The memray backend sees CPU tensors' buffers, as it
  sees every `malloc`; no backend sees device memory.
- **The result** counts the arrays returned.
- **Tests that drive `tracemalloc`** (start, stop, clear, reset) are survived where
  possible and named (`tracemalloc` records). A test that starts it while the survey
  traces, measures and stops it sees its own numbers: `get_traced_memory()` counts from
  its `start()`, and its peak keeps every peak the survey reset in between. The copies
  backend, which also keeps `tracemalloc` running, guards it the same way.

The survey keeps every call over the floor in the histograms. Per function and process it
keeps call records for:
- every first call at an input size, up to 64, among the first 1 024 sizes;
- every call that imported a module, up to 64;
- of the rest, the most `over`, and the most `over` per power of two of `over`.

That is enough for the default ranking at any power-of-two `min-bytes`.

### The XLA coverage check (`peak --floor`)

A memory floor would run a numpy-only function as `jax.numpy` under `jit` and read XLA's
temporary bytes: what the computation needs at least, set against the peak measured. That
floor is not built. `pysayme peak --floor` runs the check that would gate it
(`pysayme.floor`): for each ranked function, whether rebinding numpy's names to
`jax.numpy` would trace it. It prints `XLA floor: lowers` or `XLA floor: refused: <the
first reason>` under each ranked call, and how many of them lower.

A function lowers when every call in its body is a numpy, `numpy.fft` or `scipy.fft`
function `jax.numpy` has (numpy's own names without JAX installed), an array method `jax`
arrays have, or a builtin such as `len` or `range`; when it stores to no item, slice or
attribute, inside a tuple or list target too (`out.real, out.imag = ...`, `out[0], out[1]
= ...`, a loop target); when no `if`, `while`, conditional expression or `assert` tests a
value computed from an array (a shape, `ndim`, `size`, `dtype` or `len` is fine); and when
it defines no function, uses no `try`, `with`, `global` or `nonlocal`, and yields nothing.
Decorators, defaults and annotations are not read: they run when the function is defined,
and the check reads the unwrapped function (`inspect.unwrap`), as `@lru_cache` leaves it.

It is static: it reads source and imports the ranked functions' modules from the working
directory, and runs no project function. It cannot see through calls to other project
functions, which it refuses, so it is a lower bound on what an inlining lowering could
cover. It writes no facts and is never a gate.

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

### How the arrays backend measures

`sys.monitoring` watches project functions on the main thread and Python worker
threads. Tests' own functions and generators are left out. Threads in a process
share array profiles, kernel counts and the set of live arrays used to identify
replicas. Measurements run one at a time and are charged to the current test.
Reports still show the number of unmeasured worker returns in older facts.

The arrays and probes backends identify each output by `index`. A bare array has
index `-1`, and a direct tuple member keeps its integer position. Other outputs have
paths such as `['result'].data[0]`. Both backends follow tuples, the first 32 members
of lists and dictionaries (string and integer keys), and the first 32 stored fields of
dataclasses, including slotted ones. They follow up to three levels and skip cycles.

The arrays backend measures the following for each array of at least 4 096 bytes
(`--min-bytes`).
- **`fits`** is the narrowest dtype that holds every value of every return exactly: a
  smaller integer type, or bool, for integers; `float32` for a `float64` that round-trips
  through it; the real part's type for a complex array with no imaginary part. A float is
  never offered an integer type, which would change what division and overflow do.
- **`min`** and **`max`** are over finite values; `nonfinite` counts the returns that
  held a NaN or an infinity. **`distinct`** is the most distinct values among the first
  65 536 elements of a return, counted up to 257.
- **`ranges`** holds the same least and greatest finite value per element count of a
  return, as `{"4096": [min, max]}`, for the first 32 counts a process saw (the header's
  `caps.sizes`); `ranges_dropped` counts the returns at a count past them. Their overall
  range is still in `min` and `max`. `load` merges them exactly: per count, the least
  `min` and the greatest `max`, over the union of every process's counts. Facts written
  before `ranges` existed have neither field and load with no ranges.
- **`inherited`** counts the returns whose dtype was one of the arrays the call was
  handed, including arrays inside the same containers and variadic arguments.
  The caller supplied that width.
- **`constant`** counts the returns whose every element was equal. **`axes`** holds, per
  axis of an array of two or more dimensions, the returns at which the axis was longer than
  one and those at which every slice along it was equal: a broadcast made real.
- **`view_ratio`** is, for a view, the bytes of the buffer under it over its own.
  A file mapping counts as no buffer.
- **Replicas.** Each returned array is compared, by value, with the 32 newest live arrays
  of its dtype and shape that earlier returns left, held by weak reference. One equal to it
  in other memory is a `replica`. A constant array is never one.
- **Retention.** A view anywhere in a returned value (a tuple, list or dict member, an
  object's field, three levels down) of a buffer at least twice its size is a candidate.
  Every 64 returns, and between tests, each live candidate is checked: if only candidate
  views hold its buffer, the buffer stays alive for their sake alone, and the bytes beyond
  theirs are added to `drag`. Holders are read from the buffer's reference count,
  calibrated at import on each Python version (`trace.holders`).

Comparing and digesting arrays allocates and takes time, so this backend runs in its own
pass, never with the `tracemalloc` or memray backends.

**Other libraries' arrays.** A torch tensor (once torch is imported; pysayme never imports
it), and any value whose type declares the array API or DLPack (JAX, CuPy,
`array_api_strict`), is measured as an ndarray is:
- **bytes** are `numel * element_size`, wherever the memory is, and `device` names it
  (torch's `cuda:0`, or DLPack's device type and index);
- **values** (`fits`, `min`, `max`, `ranges`, `distinct`, `constant`, `axes`, replicas)
  are read through an ndarray over the same memory (`Tensor.numpy()`, `from_dlpack`), for
  memory on the CPU only. An array on a device is never copied to the host nor
  synchronised: its values are not read, `values` says `skipped: device`, and `fits` is
  its own dtype. A dtype numpy has not (`bfloat16`) keeps torch's name and is
  `skipped: dtype`;
- **views** are a tensor's `_base`, and the buffer is its storage
  (`untyped_storage().nbytes()`). torch keeps a base's Python object alive for its views,
  so retention is confirmed when nothing else in Python holds the base (its holders,
  measured on first use, are those views alone give it).

**numba.** A dispatcher (`@njit`) runs compiled code, which `sys.monitoring` cannot see:
its returns are never `array` facts of its own. Each call a project line makes to one is
a `kernel` record at that line, and the array its caller returns lists the kernels the
caller called (`kernel`). What happens inside a kernel is invisible.

### Arrays beside a trace (`trace-memory`)

`trace-memory = true` in `[tool.pysayme]` (or `PYSAYME_TRACE_MEMORY=1`) runs the arrays
backend in the same pytest run as the trace gate ([trace.md](trace.md)), so one run gives
both. Its facts go to `<trace-output>.arrays.jsonl` (`.pysayme/trace.jsonl.arrays.jsonl`
by default), which every xdist worker appends to and the process that saw every test
clears at the start; `pysayme churn report` reads them as it reads `churn collect`'s. They
are facts only: the trace gate judges the trace alone.

The watch's measuring (reading values, comparing replicas, writing its records) runs with
the trace paused (`trace.paused()`), so the numpy calls it makes are never recorded as the
project's and never show up as repeats. Both run on every project return, so the run is
slower than either alone.

### How the probes backend changes arrays

Each test first runs in isolated children, then as usual. See
[Probe isolation and verdicts](probes.md) for replay, thread ordering and file output.
In each child, `sys.monitoring` digests
every value project code returns, in order. A float is digested twice: in full, and in a
`decisions` digest that keeps only its dtype and shape, so a change to floats alone shows
apart from a change to an index, a count, a mask or a shape. The arrays of at least 64 kB
(`--min-bytes`) that a project function returned, as its own memory, to a project caller
are candidates. Each nested output is probed separately. Outputs that share storage
with an array found in the arguments are excluded. A test whose observed run failed
or skipped is not probed. A tensor or
another library's array on the CPU is probed through an ndarray over its memory; one on a
device is digested by its dtype, shape and device only, and never probed.

Up to six candidates a test, the largest first, each in at most two tests, are probed. A
second observed run finds the functions whose digests differ run to run; they are left
out of every comparison, and a test whose per-thread return sequences differ is skipped.
Each probe is a child of its own, in which the target's return is changed in place:
- **Whole** (`void`): filled with NaN, then zero, then a huge finite value, then a comb
  (huge every seventh element, zero between), each while the last left the run as
  observed. NaN alone is not enough: it makes every comparison false, so a threshold that
  was false anyway holds. The comb defeats a test of a peak against the median.
- **Halves** (`halves`): the first or second half along each of the first three axes,
  with the same fills.
- **Rounded** (`round`): a `float64` through `float32`, a `complex128` through
  `complex64`.

The header lists the fills used. Each verdict is what one test showed; the policy asks for
it in every test the array was probed in.

### How the process backend counts

The counters are read before each test's setup and after its teardown. They are the
whole process's, every thread's; each xdist worker writes its own.
- **Page faults** are `getrusage(RUSAGE_SELF)`'s minor and major faults, the difference
  across the test. A minor fault maps a page already in memory, as the first touch of a
  new allocation does; a major fault reads it from disk. With transparent huge pages, one
  fault maps 2 MB.
- **The resident high-water mark** is reset before the test by writing `5` to
  `/proc/self/clear_refs`, and read after it as `VmHWM` in `/proc/self/status`. Where the
  reset or the read fails (not Linux, or a locked-down `/proc`), `rss_peak` is `absent`
  and the header says so.
- **The malloc arena** is glibc's `mallinfo2()`, read through `ctypes` after the test.
  `free` over `arena` is the arena's fragmentation: memory malloc holds from the system
  but no allocation uses. Large blocks are mapped apart (`mapped`) and leave the arena:
  from 128 kB at first, a threshold glibc raises as such blocks are freed. With another C
  library, or glibc before 2.33, `malloc` is `absent`.

Each test's record also has `getrusage(RUSAGE_CHILDREN)`: `children_minor_faults` and
`children_major_faults`, the faults of the child processes that ended and were waited for
during the test, and `children_maxrss` (in bytes on Linux and macOS), the largest resident high-water mark of any child
waited for so far in the session (the kernel keeps one maximum, not one per test). A worker
still running at the end of its test is counted in the test that waits for it.

`Facts.process_tests()` joins each test's counters with the memray backend's `test`
record of the same test id, when both were loaded.

### How the gil backend counts

A heartbeat thread runs around each test (setup, call and teardown). It sleeps a tick
(`PYSAYME_GIL_TICK_MS`, 1 ms) at a time and measures how late it wakes. Waking takes the
GIL, so a wake later than the threshold (`--stall-ms`, `PYSAYME_GIL_STALL_MS`, 20 ms; the
header's `threshold`, beside its `tick`) means no thread let go of it for that long: a
long C call that never releases it, such as an object-dtype numpy operation, a regex, a
pickle, or an extension that keeps it. Each such wake is a stall of its lateness less the
tick and less the time the heartbeat itself waited runnable for a CPU (its own
`schedstat`), which is the host's limit, not the GIL's.
- **Hold or contention.** At each tick the heartbeat reads every other thread's CPU time
  (Linux's per-thread CPU clock). A stall through which two or more threads used a fifth
  of a switch interval of CPU, or ended, is contention: busy Python threads handing the
  GIL between them while the heartbeat lost the race. It is counted in `contended` and
  `contended_stalled`, and charged to no line. Any other stall is a hold.
- **Attribution.** At a hold the heartbeat reads every thread's frames
  (`sys._current_frames()`). The thread that used that CPU through it is charged. If
  none did (a call that blocked holding the GIL), every thread not parked is: not in the
  standard library's waits (`threading`, `queue`, `selectors`, an idle pool worker) and
  not blocked in a syscall other than `futex` (a read, a sleep), those in project or test
  code alone if any are. Each is charged at its innermost
  project frame, else its innermost test frame, else its innermost frame (`project:
  false`). The thread that held the GIL is still on the line that made the call, or
  just past it.
- **Forks.** The heartbeat stops before a fork and starts again after it in the parent, so
  no process forks with it alive.
- **Without a GIL** (`sys._is_gil_enabled()` false on a free-threaded build) no heartbeat
  runs: the record says so and every count but `wall`, `cpu` and `parallelism` is
  `absent`, as is the header's exactness. `gil_enabled` is read at the test's start and
  end, so a test that imported an extension that turned the GIL on says so.

How far threads run in parallel: every sample interval (`--sample-ms`,
`PYSAYME_GIL_SAMPLE_MS`, 10 ms; the header's `sample`) the heartbeat reads, for each other
Python thread, the CPU it used and the time it waited runnable for a CPU since the last
sample (`/proc/self/task/<tid>/schedstat`), the syscall it is blocked in
(`/proc/self/task/<tid>/syscall`) and its innermost frame (`sys._current_frames()`). The
files are read through libc with the GIL held, so a sample hands the GIL to no thread.
- **Running**: the CPU it used.
- **Queued**: the time it was runnable with no CPU free. It is the host's limit, not the
  GIL's.
- **Parked**: the rest of the sample, when its innermost frame is in a standard-library
  wait (as for holds) or it is blocked in a syscall other than `futex` (a sleep, a read, a
  `select`): it waits with the GIL released.
- **Waiting for the GIL**: the rest of the sample, when it is not parked and another
  thread ran in the sample. Charged to its innermost project frame, else its innermost
  test frame, else its innermost frame (`gil_wait_site`), as holds are.
- **Serialized**: a sample in which two or more threads ran or waited for the GIL, and at
  most about one thread's worth of CPU was used. `serialized / wall` is the share of the
  test spent so.
- `cpu` is `time.process_time()` over the test: every thread of the process, native ones
  (BLAS, a pool of C threads) and the heartbeat included. `python_cpu` is the Python
  threads' own, from their per-thread clocks. `parallelism` is `cpu / wall`: about 1 when
  the threads take turns, up to the CPU count when they run at once.

Limits:
- It names the line, not the C function that held the GIL.
- Stall times are `sampled`: a hold is seen only when the heartbeat is due to wake, and
  one shorter than the threshold is invisible.
- With several busy Python threads, a wake late by up to the switch interval times the
  threads is normal contention; the threshold keeps it out, and the CPU test classes the
  rest as contention. A hold followed by another thread running before the heartbeat
  wakes is classed as contention too, and a blocking hold followed by one is charged to
  that other thread.
- An overloaded host that does not schedule the thread holding the GIL looks like a hold
  by that thread, so on such a host busy Python threads can show a short stall as a hold:
  a small share of their time, against the whole of a real hold.
- Each tick wakes a thread that takes the GIL: a CPU-bound test hands it to the heartbeat
  once a switch interval, and every test has a thread wake per tick.

Limits of the samples:
- The sampler needs the GIL to run. Under heavy contention it wakes late and samples
  fewer times; the thread-seconds stay whole (each sample spans the time since the last),
  but each is classed by where the thread stood at the sample's end.
- Waiting for the GIL and waiting on any other `futex` (a `threading.Lock` acquired
  outside the standard library's waits, a C library's mutex) look the same: both are
  counted as waiting. A thread in a C call that releases the GIL and blocks is parked only
  when its syscall or frame says so.
- A thread that ended between two samples loses its last part-sample. Under heavy
  contention samples are long, so short-lived threads' `running` and `gil_waiting` are
  lower bounds: compare `running` with `python_cpu` to see how much was lost.
- [The py-spy sampler](#the-py-spy-sampler) reads the same states from outside the
  process, without these biases.

### The py-spy sampler

`churn collect --backend gil --sampler py-spy` (the default is `--sampler heartbeat`)
reads every thread from outside the test process, so no sample waits for the GIL. It
needs `pip install 'pysayme[gil]'` (py-spy) and ptrace.

- **Record.** py-spy starts pytest itself: `py-spy record --idle --threads --nonblocking
  --full-filenames --rate R --format chrometrace -- python -m pytest -p pysayme.pyspy
  ...`, R being `1000 / --sample-ms`. Beside it, `churn collect` reads each thread of the
  pytest process every `--sample-ms` from `/proc/<pid>/task/<tid>/schedstat` (CPU and
  runnable time) and `.../syscall` (the blocking syscall). The plugin `pysayme.pyspy`
  writes each test's start and end on the monotonic clock, its CPU time and outcome.
- **Classes.** Each interval between two `/proc` samples inside one test is classed as
  the heartbeat classes its samples: `running`, `queued`, `parked`, `gil_waiting`,
  `serialized`; `python_cpu` sums the threads' CPU. Only threads py-spy saw run Python
  count; native threads (BLAS pools) do not.
- **Stacks.** A waiting thread is charged to the line py-spy saw it on
  (`gil_wait_site`), and a stack in a standard-library wait makes it parked. py-spy's
  trace has its own clock: the plugin sleeps in `pysayme_pyspy_mark` at the session's
  start and end, and the offset that fits both marks (`clock_offset`) places py-spy's
  stacks on the monotonic clock, to within a sample interval.
- **Why this shape.** py-spy knows, per sample, which thread holds the GIL and which
  are idle, but `record` writes neither: `--gil` and `--idle` only filter samples, and
  `--gil` leaves holder changes out of the chrometrace timeline. `py-spy dump --json`
  has both flags but is one process per sample, much slower than the sample interval,
  and must attach to a running pid. Chrometrace is the one `record` format with times,
  so it gives the stacks, and `/proc` gives the states.
- **Records.** A `run` header with `sampler: "py-spy"`, `rate`, `sample` and
  `clock_offset`; a `gil` record per test; `gil_wait_site` records. The heartbeat-only
  fields (`stalls`, `stalled`, `max_stall`, `contended`, `contended_stalled`, `ticks`)
  are `absent`, and no `gil_site` record is written: without the GIL holder per sample
  there is no hold to charge. `gil_waiting` and `serialized` are `sampled`, at the
  sampler's rate, but unbiased by the GIL.
- **Ptrace.** py-spy reads the memory of the process it started, and `churn collect` reads
  its grandchild's `syscall`; both are allowed with `kernel.yama.ptrace_scope` 0 or 1.
  `churn collect` exits 2, naming the cause and the fix, when the scope is 3, when it is 2
  without `CAP_SYS_PTRACE`, or when py-spy cannot read a short probe process (a seccomp
  profile, a container without `CAP_SYS_PTRACE`). Missing py-spy also exits 2.
- **One process.** Only the pytest process is sampled: no xdist (`-n` other than 0 exits
  2, in the arguments or in `addopts`) and no worker processes. `--stall-ms` and
  `--no-children` have no effect.
- **Progress.** py-spy's own output streams; `churn collect` prints a line as recording
  and parsing start and end, with their elapsed time.

Use the heartbeat for holds (`gil_site`), xdist, worker processes, or where ptrace is not
allowed. Use py-spy for how long threads wait for the GIL under heavy contention, where the
heartbeat samples late and classes each long sample by where threads stood at its end.
`churn report` names each sampler of the facts it reads. `churn diff` and `churn gate`
exit 2 for two files from different samplers: the deltas would be the samplers'
difference, not a change.

### What the GIL costs

Run the same tests twice with the gil backend: once with the GIL, once on a free-threaded
build without it. `churn report` given both files, in either order, prints each test's
wall time in each.

```bash
pysayme churn collect --backend gil --python 3.14 --facts gil.jsonl -- tests
pysayme churn collect --backend gil --python 3.14t --facts nogil.jsonl -- tests
pysayme churn report gil.jsonl nogil.jsonl
```

`--python` takes a version or a path:
- **A version** uv provides (`3.14t`, `3.14`; uv must be on `PATH`, or the run stops and
  says how to install it). Its environment is `.pysayme/venv-<version>` under the
  directory of the project's `pyproject.toml` (keep `.pysayme/` out of version control),
  made with `uv venv --python <version>`. Into it go the project, editable, with every
  extra its `[project]` table names (`uv pip install -e '.[a,b]'`; nothing when it has no
  `[project]` table, so the tests import it from the working directory), and pysayme's
  own requirements. pysayme runs from its own source, put first on `PYTHONPATH`. A
  marker written after a complete install lets later runs reuse the environment; delete
  the directory to rebuild it. uv's own output shows the progress of each step.
- **A path** to an interpreter is used as it is; nothing is installed.

The comparison is the same Python version, with and without a GIL, when both sides are
given `--python` (`3.14` and `3.14t`). Each file's header names its Python (`python`:
`version` and `executable`) and whether it is a free-threaded build (`free_threaded`).

The GIL is forced off. When `--python` names a free-threaded build (a version ending in
`t`; any other version or path is asked for `sysconfig`'s `Py_GIL_DISABLED`), `churn
collect` runs it with `PYTHON_GIL=0`, over any value in its own environment, and says so
on stderr. An extension module that does not declare free-threaded support then cannot
turn the GIL back on when imported: it runs without the GIL and may misbehave, and a test
that fails for it is listed apart as failed. A GIL build is given no `PYTHON_GIL`; it
inherits the caller's. Each `gil` record still reads `gil_enabled` at its test's start and
end. With `PYTHON_GIL=0` the GIL should stay off; a test that ran with it on (one that
sets the variable itself, or a build that ignores it) says so and is listed apart.

The loader keeps a free-threaded build's `gil` records apart (`Facts.gil_free`), so the
two runs' records of one test are not merged; `policy.gil_cost(facts, rules)` joins them
by test id. The report's section ("what the GIL costs") ranks the `gil-top` tests by wall
time saved without the GIL: each with its time in both, their ratio, and, from the GIL
run, the thread time spent waiting for it and the serialized share. Tests that ran in one
run only, failed in either, or ran with the GIL on are listed apart with why.
The stall and wait sections read the GIL run's records alone. It is advice: no gate reads
it.

Limits:
- Wall time includes everything a test does; a test that waits on I/O or sleeps saves
  nothing, and one that runs a single thread can run slower without the GIL.
- Each side is one run. Run-to-run noise (`--repeat`) is not used by this comparison.
- A free-threaded build needs every compiled dependency built for it (`cp314t` wheels).

### How the copies backend sees a copy

`sys.monitoring` watches the calls project lines make (not tests', main thread only) to
`ndarray.astype`, `ndarray.copy`, `numpy.copy`, `numpy.ascontiguousarray`,
`numpy.asfortranarray`, `numpy.asarray`, `numpy.asanyarray` and `numpy.array`. Each is seen
at `CALL`, where the line and the first argument (a method's array) are read, and at
`C_RETURN`. `C_RETURN` carries no return value, so:
- **Bytes** are what `tracemalloc`, to which numpy reports its buffers, says the call left
  held: the new buffer, and the array object's own few hundred bytes. A call that left
  under 1 kB held copied nothing (`none`), as `asarray` of an array of its dtype does.
- **From** is the first argument's dtype, or its type (`list`, `float`) if it is no array.
- **To** is read from the call's own source, through the positions CPython keeps for each
  instruction. Its `dtype` argument, by keyword or in the place the callable takes it
  (first for `astype`, second for the functions), is evaluated again in the calling frame
  when it is a plain name, attribute or constant (`np.float32`, `"i2"`, `x.dtype`). With
  no `dtype` argument, a call on an array keeps its dtype. Anything else is `?`.

torch's calls are watched too: `Tensor.to`, `.clone`, `.contiguous`, `.cpu`, `.cuda`,
`.numpy`, `.double`, `.float`, `.half`, and `torch.from_numpy`, `torch.as_tensor` and
`torch.tensor`. `tracemalloc` cannot see torch's allocator, so their bytes are worked
out at the call (`bytes_from: "shape"`): whether it copies at all (`.to` the dtype and
device a tensor has returns it as it is; `.contiguous()` of a contiguous tensor too;
`.numpy()` and `from_numpy` share memory), the dtype and device it asks for (its
arguments, evaluated again as the `dtype` argument above is), and `numel` times the target's
element size. `direction` is `h2d` (host to device), `d2h`, `d2d` or `same`. A call made
through a bound method kept in a variable is not seen.

`tracemalloc` runs through the whole session, guarded as the survey guards it: a test
that starts, measures and stops it itself sees its own numbers, and what it did is
written as a `tracemalloc` record.

The line key is the memray backend's, so `Facts.copy_lines()` joins each line with the heap
volume memray charged to it, when both were loaded.

### Interrupted collections

If pytest or an xdist worker dies during a test, `churn collect` exits 2 and names
the interrupted test when available. A signal such as `SIGKILL` alone does not
establish the cause. On Linux with cgroup v2, the collector reports an out-of-memory
kill when the `oom_kill` counter in `memory.events` increases during the run.
This counter covers the cgroup and may include other processes.

Each pytest process records the active test and saves completed results in a
temporary journal. If the collector survives, it recovers completed measurements
to `--facts` and marks the run headers with `partial: true`. With `--append` and
an existing file, it prints the path of a separate partial file. A run with no
results produces no facts file. An interrupted repeat stops without computing noise.

Use `churn report` to inspect partial facts. Collect again before running
`churn diff`, `churn gate` or `churn verdicts`, which require complete runs.
External py-spy sampling also requires a readable capture.

### Worker processes

The `tracemalloc`, memray, `arrays`, `copies`, `process` and `gil` backends follow the
processes a test starts: a torch `DataLoader`'s workers, a `multiprocessing` pool, a
`ProcessPoolExecutor`, a `subprocess` running Python (`pysayme.workers`). The probes
backend runs its own isolated children and does not follow workers.
- **Spawned** (the `spawn` and `forkserver` start methods, `subprocess`): while a test runs,
  `PYSAYME_CHILD` names the backend, the facts file and the test, and `PYTHONPATH` starts
  with `pysayme/_child`, whose `sitecustomize.py` (the bootstrap `trace-children` uses)
  starts the backend before the child imports anything else.
- **Forked** (the `fork` start method, `DataLoader`'s default on Linux): an
  `os.register_at_fork` hook starts the collection in the child from the parent's watch as
  it was at the fork, its records dropped. memray cannot start a second tracker in a
  forked child, so the test's tracker follows the fork (memray's `follow_fork`), and the
  child's capture, as far as it got by the end of the test, is folded into facts of their
  own after the test.

Each worker appends, as it exits, its own `run` header, its backend's records scoped to the
test that started it, and a `process` record naming its `parent` pid. `Facts.workers`
holds those records, apart from the tests' own. `churn collect` counts them.

Limits:
- A worker writes as it exits normally, or through `multiprocessing`'s finalizers (its
  workers leave through `os._exit`). One that is killed (`Pool.terminate`, which `with
  Pool(...)` calls on exit, a `DataLoader` worker killed after a timeout) or calls
  `os._exit` itself writes nothing.
- A persistent worker (`persistent_workers=True`, a pool kept by a fixture) is scoped to
  the test that started it, though it works for later tests too.
- Every spawned Python interpreter imports pysayme and its backend first, which adds
  their import time to each. A worker whose interpreter cannot import pysayme runs
  unmeasured.
- The arrays backend watches all Python threads in each worker. The copies and survey
  watches see the worker's main thread only. A worker's GIL heartbeat runs for its lifetime.
- memray prints `Invalid record type` for a forked child's capture cut off by the end of
  the test; what was read is kept.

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

## Comparing runs

`churn.measures(facts)` flattens loaded facts into `(key, metric) -> number`. The key
names the kind and the thing, with the names the facts use. For line measures, comparisons
match the path, hash of the stripped source and context such as the dependency or copy
operation. Repeated identical lines pair in line-number order. Moving a line preserves
the match. Inserting or deleting one of several identical lines can change the pairing.

| Key | Metrics |
|---|---|
| `function <func>` | `calls`, `excess_max`, `over_max`, `all_calls`, `input`, `excess_total`, `self_volume`, `inclusive_volume` |
| `site <line> -> <dependency line>` | `volume`, `allocations`, `mapped`, `outlived` |
| `test <id>` | memray's `volume`, `mapped`, `allocations`, `peak`, `outlived` |
| `array <func>[<position>] <dtype>` | `calls`, `bytes_max` |
| `replica <func>[<position>] <- <func>` | `count` |
| `retain <func><where>` | `drag` |
| `process <id>` | `minor_faults`, `major_faults`, `rss_growth` |
| `copy <line> <callable> <from>-><to>` | `calls`, `copied` |
| `gil <id>` | `stalls`, `stalled`, `max_stall`, `contended_stalled`, `gil_waiting`, `serialized` |
| `gil_site <line>` | `count`, `stalled`, `max_stall`, over every test |
| `gil_wait_site <line>` | `samples`, `waited`, over every test |

Probe verdicts are no measure: they are yes or no per test, not sizes.

`churn diff` writes one `delta` record per measure:
- `a` and `b`: its value in each run, None where it is absent;
- `delta`: `b - a`, an absent value counting 0;
- `ratio`: `b / a`, None without both values or with `a` 0;
- `noise`: the larger spread either file recorded for it, None if neither measured noise;
- `within_noise` indicates whether `|delta| <= noise`, or None without an estimate.
- `baseline_max` gives the maximum of a varying baseline. When both sides vary,
  `after_noise` gives the later run's spread separately.

`churn collect --repeat N` writes the noise. A `noise_run` record says how many runs and
measures there were. A `noise` record per measure that differed between runs gives its
least and greatest value and their spread; a run without the measure counts as 0. A
measure with no `noise` record held still, so its noise is 0.

```python
from pysayme import churn

for row in churn.diff(churn.load("a.jsonl"), churn.load("b.jsonl")):
    if row["metric"] == "volume" and row["delta"] > 64 << 20 and not row["within_noise"]:
        print(row["key"], row["delta"])
```

### A regression gate

`churn diff` reports and exits 0. `churn gate` judges the same deltas with the policy and
exits 1 on a regression, so a CI job can fail on one:

```
pysayme churn collect --repeat 2 --backend memray --facts main.jsonl -- tests   # on main
pysayme churn collect --backend memray --facts pr.jsonl -- tests                # on the PR
pysayme churn gate main.jsonl pr.jsonl --policy gate.toml
pysayme churn diff main.jsonl pr.jsonl --out d.jsonl && pysayme churn gate --deltas d.jsonl
```

For Memray, only functions and tests measured in both runs can fail the gate.
A new helper, renamed function or rewritten line stays visible in `churn diff`.
If a change adds work, the gate can still catch growth in a shared caller or test.
Keep test IDs stable so there is a baseline to compare.

Memray collection flags tests with allocations from multiple thread IDs
in any one capture across the selected runs. The `allocating_threads`
field counts these IDs per capture. Scheduling can change how much
memory is held at once. Consider increasing `--repeat` for those tests
before using their peaks as a baseline.

When a test peak fails the gate, check for overlapping allocations in
worker threads. A baseline with zero observed spread can still miss an
overlap. Increase `churn collect --repeat N` on both revisions and compare
the new facts. Alternatively, collect just the failing tests again with
the same Memray settings. If the original baseline may have missed an
overlap, run the collection command on the **baseline revision**.

```sh
pysayme churn collect --backend memray --facts baseline-retry.jsonl -- tests/test_work.py::test_threads
pysayme churn gate a.jsonl b.jsonl --confirm-baseline baseline-retry.jsonl
```

The gate compares the candidate peak with the maximum across each
baseline retry’s saved runs, using the same ratio, byte floor and noise
rules as the original comparison. Supply `--confirm-baseline` once per
additional baseline file. A peak clears if it is within limits for any retry.
Each file must include all failing tests.

```sh
pysayme churn gate a.jsonl b.jsonl --confirm-baseline retry1.jsonl --confirm-baseline retry2.jsonl
```

To check whether the candidate peak recurs, collect on the **candidate revision**.

```sh
pysayme churn collect --backend memray --facts retry.jsonl -- tests/test_work.py::test_threads
pysayme churn gate a.jsonl b.jsonl --confirm-peaks retry.jsonl
```

With `--confirm-peaks`, a failing test peak must exceed the same policy
limits against the original baseline in both candidate runs. The gate
lists peaks that did not recur. You can supply both confirmation options.
Either check can clear a peak. Other metrics retain their original verdicts.
Each retry must cover every originally failing peak. A missing or untracked
failing test or incomplete retry returns exit 2.
Use these options with two facts files. The gate never executes tests itself.

Allocation sites help explain failures. Python can charge an arena mapping to
different import lines across runs, moving both `mapped` and `outlived` bytes.
The gate shows the largest related site increase outside noise for a failing
test metric or function volume when available. Site totals span all tests.
Site deltas include the owning `func` and recorded `tests` from the later run.
Other backends still judge their own comparable measures, including GIL lines.

The gate measures growth from the **highest observed baseline value**. For example,
a peak five bytes above that maximum misses the default byte floor, even when the
first baseline run used much less memory. The raw `delta` and `ratio` still compare
the first runs. Regenerate older saved deltas with `churn diff` to include the
baseline maximum. Without that field the gate uses the original noise check.

Import-time `function ...:<module>` rows remain available in the diff. The gate
skips them because a cold bytecode cache can add compilation work to imports.

The gate applies these checks in `policy.regressions`.

- Both runs contain the key and metric. Memray allocation sites are diagnostic only.
- The measure grew (`delta > 0`).
- Growth above the baseline maximum exceeds the later run’s spread, if measured.
- Growth meets `gate-ratio`. Growth from a measured zero meets any ratio.
- Growth reaches at least `gate-min-bytes`, `gate-min-count` for a metric that counts
  (`calls`, `all_calls`, `allocations`, `count`, `minor_faults`, `major_faults`,
  `stalls`, `samples`), or `gate-min-seconds` for one in seconds (`stalled`,
  `max_stall`, `contended_stalled`, `gil_waiting`, `serialized`, `waited`).

`gate-metrics` sets a `ratio` and `floor` per metric. The metrics in `gate-ignore` never
fail; by default these are `calls`, `all_calls` and `input`, which are what the tests asked
of the code, not what it cost. `--ratio`, `--min-bytes`, `--min-count` and
`--min-seconds` override the policy file. Each regression is printed with both values,
its growth, the noise and the limits it passed.

```toml
gate-ratio = 1.1               # least growth ratio
gate-min-bytes = 1048576       # least growth in bytes
gate-min-count = 1000          # least growth of a count
gate-min-seconds = 0.1         # least growth of a time
gate-ignore = ["calls", "all_calls", "input"]

[gate-metrics]
volume = {ratio = 1.05, floor = 16777216}
major_faults = {floor = 1}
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
arrays-min-bytes = 1048576     # returned arrays: least bytes named
arrays-top = 10                # returned arrays: rows per section; 0 for all
arrays-retain-ratio = 4        # retention: least buffer-to-views ratio named
probes-min-bytes = 65536       # probes: least bytes an array named holds
probes-top = 10                # probes: rows per section; 0 for all
process-by = "rss_growth"      # tests: rss_growth, minor_faults, major_faults or arena_grown
process-top = 10               # tests: rows; 0 for all
copies-min-bytes = 16777216    # copies: least bytes a line's copies left held
copies-top = 10                # copies: lines; 0 for all
gil-min-ms = 20                # GIL stalls and waits: least time a test or line is named for
gil-top = 10                   # GIL stalls and waits: tests and lines; 0 for all
gate-ratio = 1.1               # churn gate: see "A regression gate"
gate-min-bytes = 1048576
gate-min-count = 1000
gate-min-seconds = 0.1
memory-min-bytes = 4096        # verdicts: least bytes a narrowing, replica or broadcast holds
broadcast-calls = 2            # verdicts: returns a broadcast must hold at
alphabet-distinct = 256        # verdicts: most distinct values a float alphabet holds
alphabet-reuse = 8             # verdicts: least times each of them recurs in a return
narrow-sizes = 2               # verdicts: element counts a fixed integer range holds at
notes-top = 10                 # verdicts: rows per note; 0 for all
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
- **Temporary allocation candidates** compare a function's own memray allocation volume with
  its maximum observed tracemalloc excess. A high ratio means much memory was allocated
  relative to the function's largest observed excess and can indicate repeated temporary
  allocations. It is a per-function signal, not proof that every allocation was temporary;
  the largest memray site is shown for investigation. This section requires both memray
  and tracemalloc facts. Functions without a positive comparable peak are omitted.
- **Untracked tests** are named.

The returned-array rules, each over arrays of at least `arrays-min-bytes`, largest first:
- **Narrower dtype:** every return's values fit a narrower dtype, and not every return's
  dtype was one the function was handed.
- **Broadcast made real:** every return was constant along an axis, or everywhere.
- **Replicas:** a return repeated a live array another call returned, in other memory.
- **Retained buffers:** views that were found to be the only holders of a buffer at least
  `arrays-retain-ratio` times their size.

The probe rules, each over arrays of at least `probes-min-bytes`, largest first, and
only where something project code returned after the array could have changed:
- **Changed nothing:** under every fill, every value returned downstream and the outcome
  were the same, in every test the array was probed in.
- **Half unread:** the same, for one half along an axis.
- **Precision the tests do not ask for:** rounded, every non-float value downstream and
  the outcome were the same in every test. The tests are the only oracle here, so this may
  be their blind spot rather than the code's waste.

The process rule names the `process-top` tests with the most `process-by`, where it was
measured: `rss_growth` is the high-water mark over the resident set at the test's start.
Each is printed with memray's volume and peak for the same test, where loaded.

The copies rule names the `copies-top` project lines whose copies and conversions left
the most bytes held over the run, at least `copies-min-bytes`, each with its three largest
callable and dtype pairs and memray's volume at the line where loaded.

The cost of the GIL (`gil_cost`, [What the GIL costs](#what-the-gil-costs)) ranks the
`gil-top` tests by wall time saved without the GIL.

The GIL rules name the `gil-top` tests and the `gil-top` lines with the most time held,
at least `gil-min-ms`, longest first. A line is ranked over every test, with the test that
stalled most there and its source; one outside the project is marked. The tests run
without a GIL are counted. The same settings name the tests whose threads spent the most
thread time waiting for the GIL, each with its threads, `parallelism` and serialized share,
and the lines they waited on.

These are advice: `churn report` exits 0 whatever they find.

### Verdicts: findings a gate fails on

`policy.verdict(facts, rules)` turns the arrays, copies and probes backends' facts into findings
keyed for `[tool.pysayme.allow]`. It returns `(found, occurred, notes)`: key to message,
every key that held at any size, and the advice. `pysayme churn verdicts FACTS...` judges
them against the allowlist (`gate.check_facts(cfg, facts, rules)` is the API): a new key
fails, an entry is stale when its key held nowhere in the facts, and an entry needs a
reason. Only the keys of the backends loaded are judged, so a `void:` entry is not stale
in a run that had no probes. It prints the new findings (`--all`: every finding), what to
do about them, the allowlist's problems and the notes, as `pysayme check` does. It exits 0
when the verdicts pass, 1 when they fail, and 2 when the files hold no arrays, copies or probes
facts or a probe died. Facts do not record deselected tests, so a stale entry always fails: collect the
facts from the full test run. `churn report` prints findings as advice and exits 2 if a probe died.

| Key | Finding |
|---|---|
| `array:line -> dtype` | a measured `numpy.array` copy with the same resolved dtype and at least `memory-min-bytes` in total. Consider `numpy.asarray` if sharing storage is safe. Unknown and structured dtypes are excluded. |
| `astype:line -> dtype` | a measured `ndarray.astype` copy with identical resolved source and destination dtypes, at least `memory-min-bytes` in total. Use `copy=False` only when aliasing is safe. Unknown and structured dtypes are excluded. |
| `narrow:func[i] -> stored:narrowest` | a return held wider than every return's values need, when the width is proved the code's: a `complex128` exact as `complex64`; a complex array with no imaginary part in two or more tests; an integer array whose range is fixed, at `narrow-sizes` element counts or more; a float array of at most `alphabet-distinct` values, each recurring at least `alphabet-reuse` times in every return |
| `replica:func -> earlier` | a return holding the values of a live array another function returned, in other memory |
| `broadcast:func[i] -> axis a` | every slice along the axis equal, at `broadcast-calls` returns or more, and not along every axis |
| `retain:func<where>` | a view found to be the only holder of a buffer at least `arrays-retain-ratio` times the views of it, whatever its size |
| `void:func[i]` | the probes' arrays that changed nothing, at least `probes-min-bytes` |
| `partial:func[i] -> axis a first half` | the same, for a half |

The notes name the narrowings left unproved, and why; constant arrays; a function's
replicas of its own live returns; views of a large buffer never found alone; the
`precision:` advice; and the tests two observed runs disagreed on.

An integer narrowing (to bool too) is a finding when its range is fixed: the largest
magnitude at the largest element count in `ranges` is no larger than at the smallest,
over at least `narrow-sizes` counts (at least 2). An index or a count, which grows with
its input, stays a note ("range grows with size"). When `ranges_dropped` is not 0, the
largest magnitude of the overall `min` and `max` must also be no larger than some kept
count's, or a return past the cap grew it ("range grows past the sizes kept"). Facts
without `ranges` keep the integer narrowing a note ("no range per size in the facts"),
and so do those of one count ("seen at one size"). Recurrence in a float alphabet is
bounded below by the fewest elements a return held (at most the distinct sample) over the
most distinct values any return held, so the smallest return must repeat each value
`alphabet-reuse` times.

## Not built yet

- **`--backend ops`:** per project line, the aten ops run, host/device crossings with a
  content hash, the syncs a line forces, `float64` on a device, device outputs never read.
- **`--backend cuda`:** `torch.profiler` per test and line: kernels, memcpy, sync waits,
  idle gaps, cuFFT's plan cache.
- **JAX and XLA:** compile events, implicit transfers, `memory_analysis()` and
  `cost_analysis()`, torch dynamo's graph breaks and recompiles.
- **The XLA floor itself:** `peak --floor` checks which functions would lower; nothing
  lowers them or reads XLA's temporary bytes.
- **`churn export`:** pprof sample types for `pprof`, speedscope or Pyroscope.
- **Device memory:** CuPy and JAX arrays, torch's CUDA caching allocator, their pools.
- **Judgements:** static memory checks (`COPY`, `FRESH`, `ROUNDTRIP`, `CHAIN`, `WIDEN`);
  the trace gate judging `trace-memory` facts.
