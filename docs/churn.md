# Memory churn: measurements a consumer can judge

Status: step 1 is built: the facts layer for the `tracemalloc` backend, and the default
policy that `pysayme peak` now prints through (see "Step 1, as built"). The memray
backend, pprof export and `diff` are proposals still. Their feasibility was checked on two
sigmfalyzer test files (below).

## The problem

Every memory check in pysayme so far ends in a decision of ours:
- a byte floor (`trace-min-bytes`, `--min-bytes`);
- a ratio (`trace-retain-ratio`, 4);
- a share (`ONCE`, one half);
- a ranking (`--by ratio`);
- an exclusion (a first call at a size, a call that imported).

These choices suit sigmfalyzer's tests on a 4-core container. A consumer with a 2 GB
worker limit, a latency budget sensitive to allocator pressure, or a GPU port would choose
differently. Today they cannot: the measurements behind each decision are thrown away once
the decision is made.

Peak is also only one face of memory use. Churn is the memory a call allocates and frees
on its way, and the peak understates it. On `hops.comb`, the line `hops.py:265` peaks at
58 MB at its high-water mark, but over the run it allocates 381 MB in 244 allocations,
6.5 times what the peak sees. The peak says "fits"; the churn says "allocator and
page-fault traffic".

## The proposal: facts, then policy

The work splits into three layers. Only the last one makes decisions.

1. **Collect.** A backend watches the test suite. There are two backends, below. Each
   says which metrics it measures exactly, which it bounds, and which it cannot see.
2. **Facts.** A versioned, mergeable record file holds measurements, keyed stably, with no
   thresholds applied beyond a stated recording floor. Provenance (first call at its size,
   imported a module, test drove `tracemalloc`) is recorded as flags, not used to filter.
3. **Policy.** Our current findings and rankings become one policy over the facts, shipped
   as the default and written against the same public reader a consumer would use. A
   consumer can replace it, tune it, or skip it and read the facts directly. Exit codes
   come only from a policy.

The existing traced records (`narrow:`, `replica:`, `broadcast:`, `retain:`) already work
this way: the trace writes records, and `memory.judge` decides. This proposal extends that
split to peak and churn, and publishes the record format.

## What is measured

### Scopes

Each metric is reported at these scopes, the same keys at every one:

| Scope | Key |
|---|---|
| run | tool and schema version, platform, library versions |
| test | pytest node id |
| function | `path:qualname`, bucketed by input size (below) |
| line | `path:lineno#hash`: the project line that allocated (innermost project frame) |
| dependency line | `dist==version:path:lineno` under a project line: where inside numpy, SciPy or matplotlib |

A line key carries a short hash of the stripped source line. Two runs can then be compared
across edits that move lines without changing them.

### Metrics

| Metric | Meaning | Unit |
|---|---|---|
| `volume` | bytes allocated, freed or not | bytes |
| `allocations` | number of allocations | count |
| `peak` | highest live bytes above the call's start | bytes |
| `kept` | live bytes above the start after return, less the result and the dying frame's arrays | bytes |
| `input`, `result` | array bytes handed in (fields and containers included) and returned | bytes |
| `lifetime` | of each allocation: freed within the same line, the same call, a later call, or never in the run | bytes per class |
| `byte_seconds` | live bytes integrated over the call's duration (optional; costs a clock read per event) | byte·s |

Derived ratios are left to the consumer, but the reader provides them, named:
- **amplification** is `volume / input`;
- **recycling** is `volume / peak`;
- **pressure** is `allocations / call`, alongside the mean allocation size;
- **scaling** is the log-log slope of `peak` or `volume` against `input`, across a
  function's size buckets. It tells O(n) memory from O(n²).

### Provenance flags (facts, not filters)

- `first_at_size`: the first call of the function at this input size in its process;
- `imported`: `sys.modules` grew during the call;
- `within`: the callee the peak was reached inside;
- `tracemalloc`: what the test did to `tracemalloc` (start, stop, reset), if anything;
- `backend`: the array library of the inputs (numpy, `array_api_strict`, ...).

Our "one-time cost" rule becomes a policy over these: `first_at_size`, a later call at the
same size with less `peak`, and `kept` at least half the difference. A consumer who wants
first calls counted, because their service handles one request per process, keeps them.

### Distributions, not maxima

Today the survey keeps one call per function: the worst. The facts layer keeps
distributions instead:
- per function, per input-size bucket (powers of two), a histogram of each metric;
- each histogram has power-of-√2 bins, so it costs about 64 integers per metric and merges
  exactly across xdist workers and across runs;
- an exact count, sum and maximum with the test that set it.

A consumer picks the percentile that matters to them: the maximum for a memory limit, the
median for throughput. Raw per-call events are an option, sampled up to N per function.

## Backends

| Metric | `tracemalloc` + `sys.monitoring` (built: `peak`) | memray (optional extra) |
|---|---|---|
| `peak` per call | exact (per-call `reset_peak`) | not per call: memray has no call boundaries |
| `kept` | exact | not per call |
| `volume`, `allocations` | lower bound only, from line or C-call deltas (not built) | exact, per line and dependency line |
| `lifetime` | no | exact (frees are recorded by address) |
| line and dependency line | at the high-water mark only | every allocation |
| per test | yes | yes, from the test frame in each stack |
| native (C, C++) stacks | no | optional |
| overhead, 2 test files | +80% (9.1 s to 16.7 s) | +30% (9.1 s to 11.9 s), 2.4 MB capture |

The two are complementary, and both write the same keys. Running both means two passes,
since both hook the allocators.

A note on what `sys.monitoring` cannot do. Its `C_RETURN` event does not carry the return
value, so the bytes of each numpy call's result cannot be read there. Volume from that
backend has to come from `tracemalloc` deltas, as a lower bound.

### Feasibility on sigmfalyzer

memray was run over `tests/test_hops.py` and `tests/test_filterbank.py` (33 tests). The
capture was attributed by walking each allocation's stack:
- to its innermost project frame;
- to the dependency frame beneath it;
- to the test frame above it.

No timing was needed.

| Line | Volume | Allocations | What it shows |
|---|---|---|---|
| `hops.py:265` (`comb`) | 381 MB | 244 | churn far above the 58 MB the peak sees at that line |
| `transforms.py:92` (`_run`) | 268 MB | 12 373 | 243 MB of it inside `scipy/fft/_duccfft/basic.py:31` |
| `hops.py:264` (`comb`) | 193 MB | 132 | the phase grid, rebuilt per block |
| `cache.py:75` (`_imports`) | 45 MB | 4 646 | `ast.parse` of source on every call: churn with no peak worth ranking |
| `recording.py:593` (`span`) | 45 MB | 174 | the `complex128` block before its cast |

The `cache._imports` row is the case this proposal is for. Its peak is small (11 MB), and
it ranks ninth in the survey by ratio with no hint of why. The churn view says why: 4 646
allocations under `ast.parse`, on 173 calls over the 1 MB floor. Whether that matters is a
call for its owner, and today the report gives them the peak but not the churn.

## Interfaces

Built so far: collection is `pysayme peak --facts` (the `tracemalloc` backend only), and
`pysayme churn report FACTS...` takes `--policy`. The default policy is advice, as `peak`
is: `report` exits 0 whatever it finds, 2 when it is given no facts. The rest of this
section is proposed.

```bash
pysayme churn collect --backend tracemalloc -- -n 4 tests
```

```bash
pysayme churn collect --backend memray -- -n 4 tests
```

```bash
pysayme churn report --policy default
```

```bash
pysayme churn export --pprof churn.pb.gz
```

```bash
pysayme churn diff base.jsonl head.jsonl
```

- **collect** writes `churn.jsonl`: one `run` header (schema version, backend, what each
  metric's exactness is, the recording floor used), then the records.
- **report** applies a policy and prints findings; only it can fail a build.
- **export** writes pprof, with sample types `alloc_space`, `alloc_objects`, `peak_space`
  and `kept_space`. That opens the facts to existing tools (`pprof`, speedscope, Pyroscope)
  that know nothing of pysayme.
- **diff** gives per-key deltas between two runs, as facts. A CI job applies its own
  thresholds to them.

For notebooks there is a Python reader:

```python
from pysayme import churn

facts = churn.load("churn.jsonl")
rows = facts.functions(metric="volume", percentile=95)  # list of dicts, or .frame() for pandas
```

A policy is a short TOML file for the common cases. Our default reproduces today's
behaviour; a consumer's own might read:

```toml
[[rule]]
metric = "peak"
percentile = 100
min = "1 GiB"              # a memory limit, not a ranking
include-first-calls = true # one request per process

[[rule]]
metric = "amplification"
percentile = 50
min = 50                   # allocator pressure: 50x the input, per call
```

Anything the TOML cannot express is written in Python against `churn.load`.

## What changes in what exists

- `peak`'s survey writes facts records. `ranked`, `once` and the guard's notices become the
  default policy, unchanged in output.
- The traced memory records get a documented, versioned schema, under the same header.
- The thresholds in `config.py` move into the default policy. They stay settable where
  they are, for compatibility.

## Step 1, as built

### The facts file

`pysayme peak --facts PATH` keeps the survey's facts (`pysayme.churn`). Each process that
watched tests appends its records to the file, starting with a header, so one file can
hold several xdist workers. `churn.load` takes any number of such files and merges them.

| Record | Holds |
|---|---|
| `run` | schema version (1), tool version, Python, numpy and SciPy versions, the backend (`tracemalloc`), the recording floor, the caps, and per metric whether the backend measures it (`exact`) or cannot (`absent`: volume, allocations, lifetime, byte-seconds) |
| `function` | one function in one process: its calls over the floor, the call records the caps dropped, and per input-size bucket (powers of two of the input's bytes) a histogram of `excess`, `over`, `kept`, `input` and `result` |
| `call` | one call over the floor: `test`, `excess`, `over`, `given`, `made`, `kept`, `within`, `imported`, `first_at_size`, and for a first call `later` (the least excess a later call with an input at least as large held, in any call over the floor or not) |
| `tracemalloc` | a test that drove `tracemalloc` itself, and what it did |

The histograms use power-of-√2 bins, signed, with the exact count, sum, minimum and
maximum and the test that set the maximum. Two histograms merge exactly.

`Facts.functions(metric, percentile)` gives, per function:
- the metric at that percentile over every input size, and its exact maximum;
- the scaling exponent: the least-squares log-log slope of the metric against the input,
  across input-size buckets;
- `amplification` and `recycling`, which are None with this backend, since it cannot
  measure volume.

`Facts.events()` gives the call records.

Every call over the floor goes into the histograms. Not every call keeps a record. Per
function and process, the survey keeps:
- every first call at an input size, up to 64 of them, among the first 1 024 sizes;
- every call that imported a module, up to 64;
- of the rest, the call with the most `over`, and per power of two of `over`, the call
  with the most `over` for its size.

That is enough for the default policy's ranking at any `min-bytes` that is a power of two;
at any other value the best call may be missed by up to a factor of two. A call the first
two caps could not hold joins the rest and is counted in `dropped`. The header states the
caps.

The focus record also carries a stable key for each line it names, `path:lineno#hash`, the
hash being of the stripped source line.

### The default policy

`pysayme.policy` reads loaded facts and nothing else. Its rules are the prototype's:
- **ranking**, by ratio or bytes, at least `min-bytes` over, callers folded under the
  callee their peak was reached in;
- **one-time costs** of first calls and of imports, left out;
- **notes** naming the tests that drove `tracemalloc` themselves.

Its settings come from a TOML file (`--policy`), overridden by the command line:

```toml
min-bytes = 1048576
by = "ratio"               # or "bytes"
top = 10                   # 0: all
include-first-calls = false
include-imports = false
```

`pysayme churn report FACTS... [--policy FILE] [--top N] [--by ...] [--min-bytes N]`
prints the policy's ranking and notes from saved facts, without running a test.

### Equivalence on sigmfalyzer

The 40-file run was repeated three ways:
- with the prototype's code (commit `ea0d309`), twice, plus its saved survey once;
- with the facts layer, twice, `--top 12 --no-focus` each time.

`churn report` on the saved facts printed what `peak` printed, line for line.

- **The ranking matches** in every run: the same twelve functions, in the same order,
  each with the same test. Bytes differ by a few kB, and once by 1.5 MB
  (`energy_figure.draw`, 256.5 MB to 258.0 MB). The prototype's own two runs differ the
  same way.
- **The one-time costs do not match from run to run**, in either version. The prototype
  found 67, 66 and 68 functions; the facts layer found 73 and 72. The functions that come
  and go are those whose first call's verdict depends on which tests share an xdist
  worker. A first call is compared only with later calls in its own process, and
  `matched.sliced`'s largest one-time cost moves between 189 and 239 MB for the same
  reason.
- **Single process, one file at a time,** where placement cannot vary, old and new agree
  on every function's one-time costs. This was checked on `tests/test_ocusync.py`, and on
  `tests/test_survey.py` with the garbage collector on and off. Three functions in the first
  count one call more over the floor (21 against 20). The survey now charges its own
  bookkeeping, done while a returning call's locals are still alive, to that call's peak.
  That puts a call within a few kB of the 1 MB floor over it.
- **Single process, all 40 files,** the ranking by ratio has the same top twelve, and
  every row both versions rank shows the same count of calls, and the same test but one. Five
  functions the prototype ranked are now listed under a callee instead: `periodogram`
  under `spectrogram`, `moving` under `running`, `coherence` under `moving`, `differences`
  under `_comb`, `step_entropy` under `bincount`. That is the bookkeeping fix again. The
  prototype's own records, made while the callee's locals were alive, raised the caller a
  few kB over the callee's peak and so made it the caller's own. The ranking by bytes
  swaps its top three: `matched.profiles` measured 471 MB in the prototype's run and
  488 MB in this one, the figure the third iteration's table records. The one-time costs
  differ by eight functions (63 against 67). They follow cache fills that land in a
  different call. For example, the prototype charged a 7.6 MB fill to `samples_of`'s single
  call and ranked it; the new run charges it to `recording.metadata` (inside `_stamp`),
  as a first call that kept half of it, and the policy leaves it out. Run alone, each file
  agrees, so the moves come from history: what an earlier test left in, or let go from, a
  cache that a later call refills. The likeliest cause, not proven: the two surveys
  allocate differently, so the garbage collector frees objects at different moments. That
  changes when an object's finalizer runs, which call refills the cache, and with it the
  one-time list. The rules did not change.

The facts file for the run is 4.6 MB: 562 functions, 966 function records (one per
function and worker), 6 796 call records and 1 399 calls dropped by the caps. The
prototype's survey records were 0.6 MB. The survey took 4 min 40 s and 4 min 58 s, against
5 min 8 s for the prototype's.

## Risks and open questions

- **Capture size.** 2.4 MB for 33 tests extrapolates to roughly 100 MB for the 1 563-test
  run. Aggregating in-process, keeping histograms and dropping raw records, is the default
  for that reason. Raw capture stays an option.
- **Stability.** Volume and allocation counts repeat well from run to run. Peaks move with
  garbage-collection timing and with xdist's assignment of tests to workers. The header
  should carry a noise estimate: one test file run twice, the spread per key.
- **Small allocations.** memray without `trace_python_allocators` sees only allocations
  that reach `malloc`, which is every array buffer but not pymalloc's small objects. That
  floor is stated in the header, not hidden.
- **What "input" means.** For a call handed no arrays (a path, a count), `input` is 0 and
  amplification is undefined. The facts say so (`input: 0`); the policy decides what to
  do, where today we divide by 64 kB.

## Effort

1. Facts schema, reader and header; the peak survey writing it; the default policy
   reproducing today's `peak` output. Built (see "Step 1, as built").
2. The memray backend (optional dependency), stack attribution, lifetimes, per-test
   scopes: a few days, most of it mapping memray's records to the same keys.
3. pprof export and `diff`: a day or two each.
4. A rerun on sigmfalyzer, comparing the default policy's output with today's (it should
   match) and reporting the churn view's top lines: a day.
