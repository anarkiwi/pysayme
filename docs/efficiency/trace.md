# Tracing repeated computation

pysayme's static checks find code that duplicates other code. A function can also be
called twice on the same input, and then the work is done twice whether or not any line
of it is copied. The trace gate finds that by running the project's tests and recording
what they compute. It is opt-in: a trace digests every traced array in full and slows the
run it measures.

When a monitoring slot is available, `check --trace` and `trace report` also
list unwrapped project functions called directly from project or test code
more than once across the run. The list ranks candidates for `trace-pure`
by inclusive seconds. Nested calls overlap. Check that each function is
pure in its arguments before adding it. Call counts alone cannot establish
that inputs match and never fail the gate.

## Discover test helpers and resource costs

Run `pytest -p pysayme.discovery` on representative tests. This separate advisory
pass uses cProfile in the pytest thread of each worker. The controller writes
`.pysayme/discovery.json`, sorted by inclusive seconds, with call counts and
the test IDs active during those calls. It profiles test helpers and fixtures,
Path text and byte reads, AST parsing, subprocess creation and executor setup
and shutdown. The report includes repeated operations, even within one test.

Use the most expensive helpers as candidates for `trace-pure` after checking
that their results depend only on their arguments. The survey fingerprints
arguments to Path.read_text, Path.read_bytes and ast.parse. Each repeated
argument group has its own `fingerprint` in JSON. Unsupported arguments are
skipped. Files at the same absolute path can change between calls. For other
operations `fingerprint` is null and calls are grouped by name.
Setup and teardown are charged to the test running them. Nested timings
overlap, and the survey excludes work in other threads and child processes.
Run separately from other profilers that need cProfile's monitoring slot.

## Targeted replay

With pytest 8.2 or newer, replay selected test cases under one elapsed deadline.

```python
from pysayme.target import targeted_trace

report = targeted_trace(
    ["tests/test_draw.py::test_left[8]", "tests/test_draw.py::test_right[8]"],
    cwd=".",
    seconds=120,
)
if report["complete"]:
    print(report["cross_tests"])
else:
    print(report["diagnostics"])
```

The first serial pytest run discovers shared test helpers and resource calls.
The second traces ordinary synchronous module functions called by several
selected tests and the standard primitives. Review the JSON-compatible
`discovery`, `helpers` and `cross_tests` fields together. Matching arguments
alone cannot establish that a helper is pure. Decorated fixtures, local
functions, methods and generators are outside automatic helper selection.

Pass root-relative pytest node IDs for individual cases. Both runs execute
the tests, including setup, teardown and any external side effects.
Each subprocess uses a temporary output directory under `cwd`, sets
`PYTEASTRAINER_CHILD=1`, and disables the static gate, pytest-cov and xdist.
Project addopts and PYTEST_ADDOPTS are cleared. Use `pytest_args` for project
options and `-o` overrides. Omit options for the disabled plugins and any
additional selectors. Skips, failures and timeouts produce an incomplete
report. A timeout kills the replay process group. Any successful discovery
results remain available if the second stage fails.

## Use

Turn it on in `pyproject.toml`, or per run:

```toml
[tool.pysayme]
trace = true
```

```
pytest                          # with trace = true: a full run traces and is judged
pytest --pysayme-trace          # trace this run whatever the config says
pysayme check --trace           # static check, then the tests traced in a subprocess
```

Under pytest, tracing follows the gate: it runs on a full run of a project with a
`[tool.pysayme]` table, or with `--pysayme`, and never with `--no-pysayme`; then
`trace = true` or `--pysayme-trace` turns it on. Tracing starts in `pytest_configure`,
before test modules are imported. At the end of the session the process that saw every
test (the xdist controller, or the only process) reads every trace file, judges it against
the allowlist, prints a `pysayme trace` section in the terminal summary and fails the
session's exit status. It writes progress lines to stderr. pysayme's own static gate item
is not traced.

`pysayme check --trace` (or `check` with `trace = true`) runs the static check and then
`python -m pytest --pysayme-trace-only ... <trace-pytest-args>` in the pyproject's
directory, streaming its output to stderr. Trace findings print with the static findings
and trace allowlist problems with the other problems; `check` exits 1 if either fails, 1
if any traced test failed or errored (up to 20 are named), and 2 if pytest wrote no
judgement (its output's tail is printed). `--pysayme-trace-only` traces even with
`--no-pysayme` in `addopts`, does not collect the static gate item, and writes the
judgement as JSON to `--pysayme-trace-result PATH`: the result, the tests passed, failed
and errored, and `counts`, the [summary](../workflow.md)'s number of each kind.

## Findings and the allowlist

A duplicate group is the calls in one test (one scope) with the same op, the same
parameters and identical input bytes. Unkeyable calls, calls on constant input, and calls
with no project frame on the stack (a library's own work) are never part of one. A group of
n calls holds n - 1 repeats; a repeat on at least `trace-min-bytes` (4096) bytes of input
is a finding.

### Attribution: the shared function

A repeat is keyed at the deepest project function *invocation* that it and the call it
repeats were both made under: the place where "call once and reuse" belongs.

```
repeat:<path>:<qualname> -> <op>
```

`<path>` is relative to the pyproject's directory, and `<qualname>` is the function's
qualified name (`test_x.<locals>.helper`, `Model.fit`), not a line, so an entry does not go
stale when unrelated lines move. Forwarders are skipped. If `g` calls `h` twice and `h`
runs the op, the key names `g`; if `g` loops calling `h`, it names `g` too; if a test calls
`f` twice, it names the test.

Invocations are told apart exactly, not by frame address or line: while a trace is entered
it holds a `sys.monitoring` tool id, and each start of a project function (`PY_START`)
gives that invocation a new serial, so a test looping over `g()` from one line is two
invocations of `g` under one of the test. Library code stops reporting after its first
start. Each recorded call keeps its project frames, at most 16 (innermost first), as
`(function, line, serial)`. A generator keeps its serial across resumes. Spawned children
number their invocations the same way.

In a group of more than two calls, the calls hang in the tree of the invocations they were
made under. At each invocation, the branches below it did the same work: the first (by
function and call path, never by time or file order) is the original and each other is one
repeat keyed by that invocation's function. Calls that share no invocation (two pool jobs
repeating each other's work, two processes) fall back to the innermost project function
of the repeating call. If no `sys.monitoring` tool id is free, every repeat falls back to
that key, and a notice says so once.

Every pysayme watcher (this trace, the peak survey and focus, the facts backends) takes its
tool id from one registry (`trace.watch`, over `trace.claim_tool` and `trace.release_tool`),
so any of them run together in one process, each on its own id. Ids 3 and 4 (assigned to no
one) are taken first, then 2 and 5 (the profiler's and the optimizer's); 0 and 1 never, so
pdb and coverage can still register.

Findings with one key are folded across tests. Each line names the shared function, the
op, the innermost functions that made the repeated calls when they differ from it, the
repeated calls, the tests, the repeated time (also as a share of all traced time;
information only), the largest measured result, up to three call paths and the key:

```
src/app/pipeline.py:run repeats numpy:convolve on identical input (made in src/app/dsp.py:smooth): 3 repeated calls in 2 tests (12.3 ms, 4.1% of traced time; information only), largest result holds 8.0 MiB via src/app/dsp.py:8<src/app/pipeline.py:12<tests/test_run.py:5 | ... [repeat:src/app/pipeline.py:run -> numpy:convolve]
```

Reusing a result can extend the lifetime of its buffers. The trace records
`result_bytes` for the distinct backing buffers of NumPy arrays and byte
buffers returned directly or in tuples, lists and dictionaries. Two views
of one array count its whole buffer once. A group reports the largest
single result across calls. Some inputs may already hold that memory, so
the figure cannot predict a change in peak usage. It excludes Python object
overhead and unrecognized storage. Older traces omit the measurement.

The shared function is where to compute once and reuse the result, or cache it. A
deliberate repeat goes in `[tool.pysayme.allow]` with a reason, as other keys do:

```toml
[tool.pysayme.allow]
"repeat:src/app/pipeline.py:run -> numpy:convolve" = "each sensor smooths its own copy"
```

- an unallowed finding fails;
- an allowed `repeat:` key that did not repeat at all in the traced run (at any size, test
  driven or not) is stale and fails, so the list only shrinks. A partial run, one that
  deselected tests (`-k`, `-m`, a pytest-split group), may not have run the test that
  makes the repeat, so there it is a notice instead; a full run still judges it;
- an entry without a reason fails, `until` works as for other keys, and a `claim` on a
  `repeat:` key is an error.

Pass or fail never depends on time: timings vary between machines, so they are reported
and never compared. The static gate ignores `repeat:` entries, and a run that did not trace
does not judge them.

### Test-driven repeats

A repeat whose shared function is in a file matching `test-paths` (a test that calls `f()`
directly and again through a wrapper, or twice to check determinism) is test-driven: the
test, not the library, did the work twice. It is left out of the gate and counted in a
notice with its most frequent keys. `trace-tests = true` gates them as well.

### Notices

Notices never fail a run:

- test-driven repeats left out, with seconds spent on the extra calls, as above;
- many repeats: up to 10 keys whose repeats are under `trace-min-bytes` but number at least
  100, most first, with their time share (a small solve repeated thousands of times can
  cost more than one large one); a key whose shared function is test code is left out of
  it too, unless `trace-tests = true`;
- the fallback to innermost keys, when `sys.monitoring` had no free tool id;
- the shared and siblings sections of the report (below).

### Keeping CI cost down

A trace digests every traced array, so it need not cover every test. `trace-pytest-args`
names the tests `pysayme check --trace` runs: paths, or a marker for representative or slow
tests, such as `trace-pytest-args = ["-m", "traced"]` with that marker registered and set on
the tests that exercise the main pipelines. A plain `pytest` run with `trace = true` traces
every test it runs; select tests on its command line, or leave `trace` off and use
`--pysayme-trace` on the CI job that should trace.

## What it records

While a trace is entered it wraps the numpy and scipy primitives that cost something
(`pysayme.trace.PRIMITIVES`: convolutions and correlations, the FFTs, resampling, filters,
order statistics such as `median` and `sort`, `einsum`, `ndimage` filters including `gaussian_filter1d` and others) and
the functions the settings name. For each call it keeps the op, a key for each argument,
the nearest three project frames, the project frames with their invocation serials, the
process and the wall time. A traced call made inside a keyable traced call on the same thread belongs
to the outer call. Calls inside an unkeyable operation remain visible. Only
keyable calls contribute to the report's total traced time. pysayme's own files are never project frames.

A test is the unit. Collection has a scope of its own (`collect:<module>`), so work done
at import is not one pseudo-run with everything else, and each instance of a module-,
class-, package- or session-scoped fixture has one too
(`fixture:<scope node>::<name>[<param index>]`), so its work is not counted toward
whichever test needed it first. Under xdist both carry the worker (`@gw<N>`): every worker
collects every module and sets up its own session fixtures, and each of those is one run,
not a repeat of another worker's, so the verdict does not depend on `-n`.

### The key

A call is keyed by its signature, with defaults applied, so `fft(x, 8)`, `fft(x, n=8)` and
`fft(a=x, n=8)` are one op. (`fft(x)` on an array of length 8 is not unified with them:
`n=None` and `n=8` differ as written.) Each argument is keyed by its name and value:

- numeric scalars by value and strings and bytes by digest, including short
  values and dictionary keys;
- a function by module, qualified name and what it does, with the values its closure and
  defaults hold, so `lambda v: v * k` made with two values of `k` is two calls;
- exported NumPy dispatchers, ufuncs and their bound methods by verified
  module and name;
- an array by a BLAKE2b digest of its dtype, shape and bytes. Masked arrays
  include the mask, fill value and hard-mask flag. Supported pandas frames
  and series include typed data, axes, labels and names. Unsupported index
  or extension types and opaque object values make a call unkeyable;
- a logger by name and a date, time or datetime by its value;
- a partial by its function and bound arguments, a method by its function and receiver;
- lists and tuples by position, sets and frozensets by unordered membership.
  Container subclasses and dataclasses include stored attributes and slots;
- dictionaries by keys and values in insertion order. A defaultdict includes
  its factory and a ChainMap includes its layers. UserDict uses its stored
  data. Other mappings, including `os.environ`, are unkeyable without
  enumerating their contents;
- an ordinary project instance by its class, stored attributes and slots. Standard bases `abc.ABC`, `typing.Generic` and `typing.Protocol` are supported. Cycles and state nested beyond six levels are unkeyable.

Sibling examples show only differing fields. Digests allow equality
comparisons across calls. They do not protect predictable values from
guessing. Keep trace files private and regenerate older traces to remove
previously recorded strings and use consistent keys.

Corresponding NumPy and SciPy FFTs can share a duplicate group. For example,
`numpy.fft.rfft(a=x)` and `scipy.fft.rfft(x, norm="backward")` match when
both return the same dtype. The trace normalizes the input argument name,
treats the default normalization as `"backward"` and omits an empty SciPy
plan. Transform names, sizes, axes, input digests and output precision still
distinguish calls. Mixed groups name both operations. Older trace files
without result dtype information keep the libraries separate.

An argument that has no value to read (an opaque library object, an object
array, a device tensor whose `__array__` cannot copy to the host) makes the whole call
**unkeyable**: it is counted, and left out of duplicates and siblings, so it can neither
hide a repeat nor invent one. The gate and report group excluded calls by
operation and the path and type of the first value that failed to key, such as
`self.lock (_thread.lock)`, and show a sample call site. The JSON report includes these groups in `unkeyable_calls`
and the project function candidates in `projects`.

Arguments are keyed *before* the call, so a function that overwrites its input is keyed by
what it was given, and the hashing is not part of the call's time. `out`, `overwrite_*`,
`workers` and `check_finite` change where a result goes or how it is computed, not what it
is, so they are not part of the key (`trace-ignore` adds more) and
`fft(x, overwrite_x=True)` and `fft(x)` are one repeated call. A constant array (zeros, a
DC level) repeats by coincidence and is left out. Nothing the key does can raise into the
traced code: a failure to key makes the call unkeyable, and a failure to record is counted
in `Trace.errors`.

## The report

The trace files stay in `trace-output` after the run. The full report reads them:

```
python -m pysayme.trace report .pysayme/trace.jsonl --top 25 [--json]
```

| Section | Meaning |
|---|---|
| duplicates | the same op, parameters and input bytes more than once in a run, ranked by the time of every call after the first, with that time's share of all traced time |
| shared | duplicates made under more than one `Trace.tag`; set `trace.tag` to the consumer that is running (a sensor, a pass) and work several consumers repeat shows as one row |
| siblings | the same op on the same input bytes under different parameters, such as one signal transformed at two sizes; not mergeable as they stand, but one lower-level product may feed both |
| library calls seen but not traced | direct calls from project code to unwrapped public NumPy and SciPy functions, ranked by total elapsed time |

The last section (`untraced` in JSON) uses `sys.monitoring` when a tool ID
is available. It includes ordinary synchronous Python functions and NumPy
builtins, ufuncs and array function dispatchers. It excludes calls inside
traced operations. These inclusive times can overlap other work, including
callbacks. The trace records counts and time only for these calls. They
cannot produce duplicate findings. Review the expensive ones for possible
additions to `trace-primitives`.

Each duplicate row names the call path, innermost first: `a.py:9<b.py:4<c.py:7`. `report` takes
several files, and reads each file's `.gw<N>` and `.child-<pid>` companions.

Around any code:

```python
from pysayme import trace

with trace.Trace() as t:
    work()
t.dump("trace.jsonl")
```

## Settings

The `trace-*` keys of `[tool.pysayme]` (see
[configuration.md](../configuration.md#efficiency)). An environment variable overrides
each recording key, which is also how a traced process hands its settings to the
interpreters it spawns.

| Key | Variable | Meaning |
|---|---|---|
| `trace-pure` | `PYSAYME_TRACE_PURE` | `module:function` to record: functions that are pure in their arguments (comma separated in the variable) |
| `trace-primitives` | `PYSAYME_TRACE_PRIMITIVES` | more `module:function` to record, beside the built-in list; any function works, not only project code |
| `trace-forwarders` | `PYSAYME_TRACE_FORWARDERS` | file names of project modules that only forward to a primitive; a call site and a key skip them and name their caller |
| `trace-ignore` | `PYSAYME_TRACE_IGNORE` | more argument names to leave out of every key |
| `trace-output` | `PYSAYME_TRACE_OUTPUT` | the trace file, relative to the pyproject's directory; `.pysayme/trace.jsonl` |
| `trace-children` | `PYSAYME_TRACE_CHILDREN` | trace the interpreters a traced process spawns; `true` (`0` turns it off) |
| `trace-memory` | `PYSAYME_TRACE_MEMORY` | also run the arrays backend beside the trace and write its facts to `<trace-output>.arrays.jsonl`; `false` (`1` turns it on). Facts only: nothing in them is judged |

A `trace-pure` or `trace-primitives` name that does not resolve stops the run with an
error, so a mistyped entry cannot silently trace nothing. A built-in primitive that is not
installed is skipped. A name is wrapped when its module is imported: while a trace is
entered an import hook wraps what a module holds as soon as it has loaded, and does not
count a library's import-time work as a call (importing project code is counted: that is
what the `collect:` scopes are). A spawned interpreter therefore needs no project on its
path when it starts, and sees the scipy its job imports later. The hook changes no loader:
each load goes through a stand-in for that one load, so nothing is left on a shared loader
(a builtin importer, pytest's assertion rewriter) when the trace ends.

A name must be a function. A name may be a method: `pkg.mod:Class.method` replaces it on
its class (a static or class method stays one; an inherited method is put on the subclass
named and removed again; a `property` or `cached_property` is refused). Its `self` is
keyed by what it holds, including ordinary project instance attributes, so a method of an object the
key cannot state is unkeyable. A function memoised with `functools.lru_cache` is recorded
beneath its cache: a hit does no work and is not a call.

The run clears the files it writes (`file`, `file.gw<N>`, `file.child-<pid>`, and nothing
else that shares the name) when it starts, so a second run does not double the first.

## Spawned interpreters and threads

Threads are traced independently. A worker process is a fresh interpreter, so a traced
process (with `trace-children`, the default) puts `pysayme/_child`, which holds only a
`sitecustomize.py`, on `PYTHONPATH` and sets `PYSAYME_TRACE_CHILD_OUTPUT`; any Python it
then starts, including a `ProcessPoolExecutor` under the `spawn` or `forkserver` start
method (the default on Linux from Python 3.14), starts a trace before it imports the
project. A process forked from a traced interpreter, as a forkserver's workers are, traces
on into a file of its own and writes it as it exits, through `os._exit` too. The child
loads `pysayme/trace.py` without the rest of pysayme, and imports numpy and not pytest.
Each child writes `output.child-<pid>` (as an absolute path, whatever its working
directory) every 1000 calls or 5 seconds and when it exits, so a worker that is killed
loses little. A child does not read the `pyproject.toml` of its own working directory, and
names functions relative to the parent's project.

Tracing never makes another program fail. A child that cannot trace (no numpy, a fault)
runs untraced and prints nothing, unless `PYSAYME_TRACE_DEBUG` is set. Set
`trace-children = false` to leave every subprocess alone. A child takes the scope and tag
the parent had when it was started. For jobs submitted to a `ThreadPoolExecutor`
or a traced `ProcessPoolExecutor`, each submission carries its own scope and tag.
This includes jobs submitted by `map`. The worker restores its context even when
the job raises. Other pools and worker initializers keep their startup context. A
`sitecustomize` the tracer shadows still runs.

Under xdist each worker writes `output.gw<N>` and writes everything it holds in
`pytest_sessionfinish`, before xdist reports the worker finished, so the controller reads
complete files. Workers also hand the controller how many tests they deselected, so a
pytest-split group run with `-n` is judged as the partial run it is.

### Sharded CI

Each shard (a pytest-split group) can trace and gate on its own: a repeat is judged within
one test or fixture instance, and every test runs in exactly one shard. Only the staleness
of `repeat:` allowlist entries needs the whole suite, so a shard reports an entry it did
not see as a notice. Run one unsplit traced job, or keep the full run that already gates
on the static checks, to catch entries that no longer match.

## Numba kernels

`PYSAYME_TRACE_NO_JIT=1`, or `pysayme.trace.no_jit()` before the project is imported, sets
`NUMBA_DISABLE_JIT` and replaces `numba.njit` and `numba.jit` so each kernel is the plain
function behind a recorder: a kernel run twice on the same bytes is seen, and the numpy
calls inside it are the kernel's, not separate ops. A kernel is named by its module and
qualified name. `vectorize`, `guvectorize`, `stencil` and `cfunc` are not replaced, and a
kernel that was compiled before `no_jit()` ran is not recorded: entering a trace warns of
any it finds.

Kernels run at interpreter speed in this mode. Counts are meaningful and times are not: a
kernel's share of the traced time is not its jitted cost, least of all for
`parallel=True` kernels, whose `prange` runs serially.

## Limits

- It sees the wrapped primitives, the named functions and numba kernels. Work in other
  compiled extensions is invisible.
- A repeat is found only if a test makes it; the static passes find what no run reaches.
- Equal bytes are not always equal work to remove: whether two calls may merge depends on
  the project's own rules, such as bit-exact outputs, which the trace cannot know. That is
  what an allowlist reason records.
- Arrays are digested in full, so a trace is a measurement run and never a default.
- While a module executes under a trace, its `__loader__` is a stand-in, so
  `isinstance(__loader__, SourceFileLoader)` is false at import time (and `pkg_resources`'
  type-keyed provider lookup falls back to its default). `importlib.resources`,
  `pkgutil.get_data` and `__loader__.get_source` still work, and the real loader is back on
  `__loader__` and `__spec__.loader` once the module has loaded.

## Comparing work across tests

```
python -m pysayme.trace report .pysayme/trace.jsonl --cross-tests --top 25
python -m pysayme.trace report .pysayme/trace.jsonl --cross-tests --json > groups.json
```

Run on traces from one suite execution. Add expensive pure test helpers to
`trace-pure` to include work such as seeded data generation. The advisory
report compares calls across test and fixture scopes, excluding collection,
unkeyable calls and constant arrays. The pytest gate still operates within each
scope. Each row names its consumers and ranks by total recorded time. Inspect
their call paths and fixture lifetimes before sharing mutable data.

JSON includes all rows in `cross_tests`. Each row carries `op`, `scopes`,
`sites`, `count`, input `nbytes`, total `seconds`, `saving_s`, `argument` and
`variants`. An exact group has a null argument. Its estimated saving retains
the most expensive scope's work, excluding any savings within that scope.
Related calls have identical array inputs and differ in a single argument's
scalar fields. These groups have zero estimated saving. For instance, two
different seeds may be essential to independent statistical checks. Groups
can overlap, so avoid summing their durations. Older traces support only
exact grouping. Analyze them separately from new traces.

For exact matches, `fixture_scope` suggests class, module or session based
on the consumers' pytest node IDs. Check worker boundaries and fixture
dependencies before sharing. Related groups have a null scope suggestion.

## Comparing test parameters

`from pysayme.fingerprint import fingerprint` exposes the same function as
`from pysayme import fingerprint_value`. Pass a value to obtain a type-aware
hex digest or `None` when unsupported. Skip comparisons involving `None`.
Supported values include Python scalars, paths, lists, tuples, sets, dictionaries,
enums, dataclasses and simple NumPy arrays and scalars. Array order follows
logical indices. Dictionary insertion order is preserved. Set order is ignored.
Python functions include bytecode, constants, defaults and closure values.
External globals and runtime state are outside the key. Compare functions
only in matching interpreter versions and environments.
The function does not fall back to object representations. Use it for
advisory comparisons within a version, never as proof of equivalent behavior.
