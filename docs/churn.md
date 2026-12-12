# Memory churn: measurements a consumer can judge

Status: steps 1 and 2 are built. Step 1 is the facts layer for the `tracemalloc` backend,
and the default policy that `pysayme peak` now prints through (see "Step 1, as built").
Step 2 is the memray backend: every allocation's line, dependency line, test and lifetime,
in the same facts file, with a churn section in the default policy (see "Step 2, as
built"). pprof export and `diff` are proposals still.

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

Built so far: `pysayme churn collect` (both backends; `pysayme peak --facts` too), and
`pysayme churn report FACTS...`, which takes `--policy`. The default policy is advice, as
`peak` is: `report` exits 0 whatever it finds, 2 when it is given no facts. `export` and
`diff` are proposed.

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

## Step 2, as built

### Collecting

```bash
pip install 'pysayme[churn]'      # memray, Linux and macOS
pysayme churn collect --backend memray --facts f.jsonl -- -n 4 tests
pysayme churn collect --backend tracemalloc --append --facts f.jsonl -- -n 4 tests
pysayme churn report f.jsonl
```

`collect` runs pytest with a plugin: `pysayme.allocs` for memray, the peak survey for
`tracemalloc`. Without `--append` it starts the file afresh. The memray plugin starts one
`memray.Tracker` per test. When the test is done, it reads the capture back, folds it into
the records below, and deletes it (`--keep-captures` keeps it). `--native` records native
stacks too. Each xdist worker appends its own records, under a lock; the controller
writes nothing.

### Records (schema 2)

| Record | Holds |
|---|---|
| `run` | as in step 1, with `backend: memray`, and per metric whether it is measured. Exact: `volume`, `mapped`, `allocations`, `lifetime`, `outlived`. Per test: `peak`. Absent: `over`, `kept`, `input`, `result`, `byte_seconds` |
| `site` | one project line, and the dependency line beneath it (`within`, empty when the project line allocated itself), in one process. Holds its function, heap `volume`, `mapped` bytes, `allocations`, bytes `freed` and `outlived` within each test, a size histogram, a lifetime histogram and the eight tests that allocated the most there (the rest summed under `...`) |
| `volume` | one function in one process: bytes and allocations of its own (`self`) and with its callees (`inclusive`) |
| `test` | one test: whether it was tracked (and why not), its volume, mapped bytes, allocations, memray's peak for it, and the bytes it left allocated |
| `totals` | (`tracemalloc` backend, new in schema 2) one function in one process, over every call, over the floor or not: calls, input bytes, excess |

Schema 1 files still load.

The details of each record:

- **Attribution.** An allocation is charged to the innermost frame of its stack that is
  the project's and no test. The frame beneath it, if not the project's, is the dependency
  line. An allocation with a test frame and no project frame goes to `(test)`; one with
  neither goes to `(other)`. Functions are named as `co_qualname` would name them:
  `Class.method`, `outer.<locals>.inner`, a generator expression under its function. A
  standard library file is named from the library directory on (`ast.py:50`), a
  dependency from its package directory on.
- **Lifetime.** Measured on an allocation clock: the bytes the process allocated between
  an allocation and its free. It does not depend on the machine's speed, and it reads as
  "how much else was allocated while this was alive". A short lifetime with a large volume
  is a buffer made and dropped over and over. An allocation not freed by the end of its
  test is `outlived`.
- **Exactness.** Volume and allocations are memray's, so exact for every allocation that
  reaches the allocator: every array buffer. Python's small objects (pymalloc) are not
  seen, since `trace_python_allocators` is off. A `realloc` is seen as the free of its old
  block and a new allocation. Stacks are cut at 64 frames, the innermost kept.
- **Joining backends.** `Facts.functions()` joins the memray `volume` records with the
  `tracemalloc` survey's `totals`, of the same tests. That gives `amplification`, inclusive
  volume over every call's input bytes, and `recycling`, inclusive volume over every call's
  excess summed: how many times the function's peak was allocated and freed again. Both
  are raw facts.

### The default policy's churn section

- **Lines**, ranked by `churn-by` (`volume`, `allocations`, `outlived`, `mapped`). Only
  lines that allocated at least `churn-min-bytes` (16 MB) of heap volume over the run are
  ranked, `churn-top` (10) of them. Lines in tests and outside the project are left out
  unless `include-test-lines`. Each line is printed with its dependency line, mean size,
  median lifetime, the share freed within its test, and the test that allocated most there.
- **Functions**, ranked by `churn-functions-by`: their own volume (`self`, the default),
  with callees (`inclusive`), or for their inputs (`amplification`). Amplification counts
  each call as handed at least `churn-input-floor` (64 kB). Without that floor, a function
  handed a path, a count or a generator divides by nearly nothing; the first joined run
  ranked such functions first, at ratios of tens of millions. Even floored, `amplification`
  puts first the drivers that read their own data (`lte.sweep`, handed a path), which is
  why it is not the default. Inclusive volume puts first the dispatch wrappers that every
  call passes through (`parallel._here`), which is why that is not the default either.
- **Untracked tests** are named: a test where memray could not start, for instance
  because a tracker was already active.

```toml
churn-by = "outlived"
churn-functions-by = "amplification"
churn-input-floor = 1048576
churn-min-bytes = 1048576
churn-top = 20
include-test-lines = true
```

### On sigmfalyzer

The same 40 files, 1 563 tests, `-n 4`.

| Pass | Wall time | Facts |
|---|---|---|
| plain pytest | 3 min 30 s | |
| memray backend | 3 min 30 s | 20.2 MB: 14 610 sites, 1 316 functions, 1 563 tests |
| `tracemalloc` backend, appended | 4 min 15 s | +5.2 MB (564 functions) |

memray's cost was lost in the run-to-run noise at this scale: the plain run shared the
machine with other work for part of its time, so it is no proof of zero overhead. The
two-file check above measured +30%. The `tracemalloc` pass costs about a fifth more.

Every test was tracked. They allocated 372 GB of heap between them:
- 328 GB at project lines;
- 42 GB in test code;
- 2 GB with no frame of either;
- 1.6 GB mapped.

5.0 GB outlived the test that allocated it.

The lines that allocated the most:

| Line | Volume | Allocations | Median lifetime | What it shows |
|---|---|---|---|---|
| `transforms.py:92` -> `scipy/fft/_duccfft/basic.py:31` (`_run`) | 39.9 GB | 1 367 331 | 3 kB | FFT scratch, made and dropped per transform |
| `boxer/level.py:78` (`row_levels`) | 19.2 GB | 38 511 | 93 kB | 0.5 MB each, alive while 93 kB else is allocated |
| `matched.py:131` (`sliced`) | 11.6 GB | 6 170 | 46 kB | |
| `synth.py:52` (`noise`) | 8.9 GB | 4 802 | 0.1 MB | test signals; 33.6 MB outlived its test |
| `lora.py:638` (`_frames`) | 6.6 GB | 9 856 | 0.7 MB | |

The functions that allocated the most themselves, with the joined ratios:

| Function | Own | Inputs | Peaks summed | Calls |
|---|---|---|---|---|
| `transforms._run` | 44.5 GB | 1.2x | 1.7x | 67 110 |
| `matched.sliced` | 26.5 GB | 9.2x | 1.5x | 2 103 |
| `boxer.level.row_levels` | 22.0 GB | 89.7x | 14.3x | 79 |
| `matched._iq_profile` | 18.4 GB | 3.1x | 1.7x | 586 |
| `boxer.coarse.frame_power` | 14.2 GB | 14.3x | 1.4x | 2 323 |
| `synth.noise` | 8.9 GB | 128x | 1.0x | 1 065 |
| `bt._unanimous` | 7.8 GB | 74x | 14.8x | 100 |

The ratios separate two kinds of high volume:
- **High volume, ratios near 1.** `transforms._run` churns because it is called 67 110
  times, each call about the size of its input.
- **High ratios.** `row_levels` and `bt._unanimous` allocate their own peak fourteen times
  over, per call. That is a loop rebuilding a buffer it could keep, and neither shows in
  the peak ranking.

Ranked by `outlived`, one line stands apart: `matched.py:103` (`_layout`), 1.8 GB in 1 538
allocations, none freed within its test. That reads as a cache with no bound, which no
peak view shows. Next come `bt.py:290` (`header_null`, 210 MB) and `bt_payload.py:260`
(`_pool`, 134 MB in four 33.6 MB allocations).

The feasibility run's motivating case holds at scale. `cache.py:75` (`_imports`)
allocated 283 MB in 27 218 allocations under `ast.py:50`, the `ast.parse` of source on
every call, with a peak of 11 MB.

The peak sections, from the appended `tracemalloc` facts, read as in step 1 (the same top
functions; 69 functions' one-time costs left out).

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
   scopes. Built (see "Step 2, as built").
3. pprof export and `diff`: a day or two each.
4. A rerun on sigmfalyzer, comparing the default policy's output with today's (it should
   match) and reporting the churn view's top lines. Done (see "Equivalence on
   sigmfalyzer" and "On sigmfalyzer").
