# Redundant and excessive memory: survey and design

Status: research note, proposal and prototype. The static checks (proposal 1), the traced
width, replica, structure and retention checks (proposal 2), the per-invocation peak
(proposal 3) and the precision probe (proposal 4, as part of `pysayme sensitivity`) are
built and were run on `tactira/sigmfalyzer`; see
[Prototype](#prototype-on-tactirasigmfalyzer). The XLA floor has its coverage check only:
none of sigmfalyzer's top functions would lower, so the lowering is not built.

pysayme finds code that is written twice (static duplicates) and work that is done twice
(the trace gate). This note covers a third kind of bloat: **memory that is held but does
not need to be**. That means storage wider than its values need, intermediate arrays an
optimizer would never create, copies nobody mutates, the same bytes held twice, and
accumulators that grow quadratically. Agent-written numpy code has these problems more
often than duplicates, because each statement looks reasonable on its own:
`flags = (x > 0).astype(np.int64)` holds one bit of information in 64.

The note surveys the open-source tools and research, reports measurements of the
approaches that look promising (including transcoding to compilers with stronger
optimizers), and proposes checks that keep pysayme's contract: a finding names its fix,
an allowlist entry carries a reason, and the list only shrinks.

## Taxonomy

| Class | Example | What decides it |
|---|---|---|
| **Width**: integer or bool storage wider than its values | `labels` in `int64` whose values are 0..199 | the values (exact) |
| **Precision**: float storage more precise than the result needs | `float64` signal whose tests pass in `float32` | the tests' tolerances (a judgement) |
| **Temporaries**: full-size intermediates an optimizer would fuse away | `c = x - m; sq = c * c; s = sq / n` | data flow (exact) |
| **Copies**: a copy of something never mutated, or a same-dtype `astype` | `seg = x[i:j].copy()` that is only read | data flow (exact) |
| **Replicas**: two live arrays holding identical bytes | a cache and its caller both keep the decoded block | the values (exact) |
| **Growth**: accumulation that copies on every step | `acc = np.concatenate([acc, part])` in a loop | the loop shape (exact) |
| **Representation**: a dense or boxed form of sparse or homogeneous data | a 99%-zero dense matrix; a list of 10^6 floats; 10^5 instances without `__slots__` | the values and their counts |
| **Retention**: a large array kept alive after its last use | `self._raw = raw` with `_raw` never read again | liveness (exact, interprocedural) |

The exact classes can be gated like duplicates. Precision cannot: whether `float32` is
enough is a property of the application, and the best a tool can measure is whether the
project's own tests notice. That makes precision advice, not a gate, or a gate only behind
an explicit opt-in.

Measured memory, unlike time, is deterministic for given inputs, so byte counts can decide
a gate where pysayme deliberately never lets timings decide one.

## Survey

### Python memory profilers

| Tool | What it measures | Takeaway for pysayme |
|---|---|---|
| `tracemalloc` (stdlib) | Python and numpy allocations, with stacks. numpy reports its data buffers to tracemalloc under its own domain | free and already in the interpreter: enough to measure per-invocation peak inside the existing trace |
| [Memray](https://bloomberg.github.io/memray/temporary_allocations.html) | every allocation, native included; high-water mark; *temporary allocations* (freed within N other allocations) | its temporary-allocation report is the dynamic form of the temporaries class; [pytest-memray](https://pytest-memray.readthedocs.io/en/latest/usage.html) already gates per-test budgets (`limit_memory`), so pysayme should not rebuild budgets |
| [Scalene](https://www.usenix.org/conference/osdi23/presentation/berger) (OSDI '23) | CPU, GPU and memory by line; **copy volume** (bytes copied between Python and native, or CPU and GPU); leak detection | copy volume is the dynamic signal for the copies class; it is a sampling profiler, so it attributes to lines and not to a repeatable key |
| Fil, Pympler, guppy3, objgraph | peak memory; object sizes; object graphs | interactive. Pympler's `asizeof` is useful for boxed containers (the representation class) |

All of these say *how much* and *where*. None says *what to do instead* or turns a finding
into a failing test, which is the gap pysayme fills for duplicates.

### Linters

[Ruff's `PERF` rules](https://github.com/astral-sh/ruff), ported from
[perflint](https://pypi.org/project/perflint/), and refurb flag CPU anti-patterns such as
`list()` on something already iterable. slotscheck checks that `__slots__` are correct, not
whether they are missing. None of them knows array provenance, so none can tell
`np.array(a)` on an ndarray (a copy) from `np.array(rows)` (a construction). pysayme's
`vectorize` provenance (`ARRAY`, `ELEM`, `PYSEQ`) already makes that distinction.

### Bloat research (managed languages)

- **Copy profiling.** "Go with the flow" (Xu, Arnold, Mitchell, Rountev, Sevitsky, PLDI
  2009) summarizes a run as chains of copies and reports long chains that produce little.
  It is the research ancestor of Scalene's copy volume.
- **Low-utility data structures.** [Xu et al., PLDI 2010](https://bibtex.github.io/PLDI-2010-XuMARSS.html)
  compares the cost of building a structure with how much of it reaches the output, using
  abstract dynamic thin slicing. Retention and partly-used structures belong here.
- **Mitchell and Sevitsky's "health"** work measures the share of a heap that is payload
  rather than headers, pointers and collection overhead. That is the representation class,
  and in Python it is the boxed-float list and the per-instance `__dict__`.
- **Collection selection.** [Chameleon](https://csaws.cs.technion.ac.il/~yahave/papers/pldi09.pdf)
  (Shacham, Vechev, Yahav, PLDI 2009) traces how each collection is used and suggests a
  different implementation through rules. Brainy (PLDI 2011) and
  [Darwinian data structure selection](https://arxiv.org/pdf/1706.03232) learn or search
  for the choice. The rules-from-trace design fits pysayme: the trace already sees every
  primitive call and its arguments.
- **Object replicas.** [OJXPerf](https://arxiv.org/pdf/2203.12712) (ICSE 2022) finds Java
  objects of one type, from one allocation context, with identical contents, and reports up
  to 11% less memory once they are shared. pysayme already digests every traced array, so
  the Python version is nearly free (see "Replicas" below).
- **Value redundancy in binaries.** RedSpy (ASPLOS 2017; redundant values, including
  approximately equal floats), [LoadSpy](https://arxiv.org/pdf/1902.05462) (ICSE 2019;
  redundant loads), DeadSpy (CGO 2012; dead writes) and
  [ZeroSpy](https://sc20.supercomputing.org/proceedings/tech_paper/tech_paper_pages/pap278.html)
  (SC 2020; zeros caused by the wrong data structure or useless computation). They
  instrument machine code, which is too fine-grained for Python, but the questions they ask
  translate to array level: is this array mostly zeros, are its values much narrower than its
  type, is it written and never read.

### Precision and width tuning

The survey to start from is Cherubin and Agosta, ["Tools for Reduced Precision
Computation: A Survey"](https://www.doi.org/10.1145/3381039) (ACM Computing Surveys 2020).
It concludes that the dynamic tools are mature and the static ones, and their integration
into mainstream compilers, lag behind.

| Approach | Tools | How it decides |
|---|---|---|
| Search on a test oracle | [Precimonious](https://www.davidhbailey.com/dhbpapers/precimonious.pdf), HiFPTuner, CRAFT | lower the precision of variables, rerun, keep a change if the output stays within a tolerance (delta debugging on the program's types) |
| Error sensitivity | ADAPT (automatic differentiation); [FloatSmith](https://github.com/crafthpc/floatsmith) = CRAFT + TypeForge + ADAPT | estimate how much each variable contributes to output error, and search only where it is low |
| Static range and error analysis | [TAFFO](https://github.com/TAFFO-org/TAFFO) (LLVM plugins: value-range analysis, then float to fixed point); FPTuner, Daisy; [Bitwise](https://groups.csail.mit.edu/cag/bitwise) (Stephenson, Babb, Amarasinghe, PLDI 2000) | propagate value ranges, and error bounds, through the data flow. Bitwise reports arrays shrunk by up to 93% |
| Emulation | Verificarlo's [VPREC backend](https://www.github.com/interflop/interflop-backend-vprec); [pychop](https://arxiv.org/abs/2504.07835v1) for numpy, JAX and PyTorch | compute in `float64`, round every result to a narrower format, and see whether the program still behaves |
| Value profiling | Calder et al. (value profiling); Brooks and Martonosi (narrow-width operands); `pandas.to_numeric(downcast=...)` | record what values actually occur and pick the narrowest type that holds them |

Two lessons carry over. First, every practical tuner for real programs is dynamic and
judges against an oracle, and in pysayme that oracle is the project's test suite. Second,
width (integers and bools) is decided exactly by the values seen. Precision is decided by an
oracle, so it only ever produces a claim of the form "the tests do not notice".

### Transcoding to stronger optimizers

The idea: lower a project function into a compiler that does whole-function memory
optimization, and read off what the optimizer removed. Python has several such compilers.

| Target | What its optimizer does to memory | What it reports |
|---|---|---|
| **XLA via JAX** | fuses elementwise chains and reductions, assigns buffers by liveness, aliases inputs to outputs | `jit(f).lower(...).compile().memory_analysis()` gives argument, output, alias and **temporary** bytes ([docs](https://docs.jax.dev/en/latest/device_memory_profiling.html)); `.as_text()` gives the optimized HLO, whose op metadata keeps source file and line |
| **Numba** (parfors) | fuses array-expression loops, hoists allocations out of loops | `parallel_diagnostics(level=4)` prints per source line which loops fused and which allocations were hoisted; `inspect_llvm()` shows the remaining allocation calls |
| **Pythran** | forward substitution, then expression templates (lazy elementwise evaluation, no temporaries) | `pythran -P` prints the optimized *Python*, so the diff against the source shows which named temporaries were folded away |
| **DaCe** | data-centric IR (SDFG), with explicit memory passes: `ArrayElimination`, `TransientReuse` ([passes](https://spcldace.readthedocs.io/en/main/source/dace.transformation.passes.html)) | its passes can report the memory they save; only for functions written as `@dace.program` |
| **Pyccel, Codon, LPython, Cython** | translate to Fortran, C or LLVM; Pyccel can place arrays on the stack (`@stack_array`) | the generated code; LLVM remarks (`-Rpass=sroa|dse|licm|memcpyopt`) |
| **MLIR bufferization** | in-place analysis, buffer hoisting, promotion to the stack | pass output on IR; no maintained numpy frontend |
| **Dias** ([SIGMOD 2024](https://arxiv.org/abs/2303.16146)) | rewrites pandas source with rules checked at runtime | the rewritten cell; the same "dynamic, source-to-source, checked" pattern pysayme would use |

One limit applies to all of them: **compilers do not narrow array storage**. Removing a
temporary, a copy or an allocation inside a loop is local. Changing an argument's dtype
crosses the function's interface, so no optimizer does it unless it owns the whole program
and has a value-range analysis (TAFFO, Bitwise, high-level synthesis tools). LLVM's
`float2int` and demanded-bits analyses narrow registers, not arrays in memory. Transcoding
is therefore the right tool for temporaries, copies and allocation placement, and the wrong
tool for width and precision. Those need value profiling and an oracle.

## Measurements

Kernels written the way agents write them (each step a named intermediate), with
n = 10^6 `float64` values. Scripts are in the appendix. The environment was Python 3.13,
numpy 2.5, JAX 0.12 (CPU), Numba 0.68 and Pythran 0.19.

```python
def energy(x):
    centered = x - x.mean()
    sq = centered * centered
    scaled = sq / x.shape[0]
    return scaled.sum()
```

| Version of `energy` | Extra peak (tracemalloc) |
|---|---|
| as written (three named intermediates) | **24.0 MB** |
| one expression `((x - x.mean()) ** 2 / n).sum()` | 8.0 MB |
| in place (`c = x - m; c *= c; c /= n`) | 8.0 MB |
| `np.var(x)` | 8.0 MB |
| XLA, same function traced through `jax.numpy` | **0 bytes** of temporaries (3 fusions; the only buffers are the 8 MB argument and an 8-byte result) |

- **numpy's own temporary elision already rescues the one-expression form**, because an
  unnamed intermediate with a reference count of one is reused in place. Binding every
  step to a name defeats elision and triples the peak. That is a static finding, decided by
  the AST and provenance alone.
- **XLA gives a floor.** Measured peak minus XLA's temporary bytes is memory the program
  holds that a whole-function optimizer would not. Here it is 24 MB against 0.
- **Numba** fuses the three elementwise loops and the reduction into one loop (its level-4
  report names each fused line). In its optimized LLVM, three array allocations remain
  without `parallel=True` and two with it, so it is a weaker floor than XLA.
- **Pythran `-P`** folds `energy` into one expression (`sum(square(x - mean(x)) / n)`),
  which shows which named temporaries are removable. In a windowed loop
  (`seg = x[i:i+w].copy(); out.append((seg * seg).mean())`) it keeps the `.copy()`. It cannot
  prove the copy removable, so it is no help for the copies class.

Value profiling, on 10^6 elements, using reductions over arrays the trace already reads in
full to digest them:

| Array | Stored as | Narrowest exact type | Bytes | Probe cost |
|---|---|---|---|---|
| `(x > 0).astype(np.int64)` | `int64` | `bool` | 8.0 MB to 1.0 MB | 0.6 ms |
| `rng.integers(0, 200, n)` | `int64` | `uint8` | 8.0 MB to 1.0 MB | 0.6 ms |
| `np.bincount(...).astype(float)` | `float64` | `uint16` (integral) | 8x smaller | 0.1 ms |
| `standard_normal(n)` | `float64` | `float64` (not exact in `float32`) | none | 7 ms |

Precision probe (the Precimonious and VPREC idea, at the function boundary): `energy`
recomputed from `float32` inputs agrees with the `float64` result within `rtol=1e-6` but
not within `1e-9`. Whether `float64` is excessive therefore depends on the tolerance the test
asserts, which is the only honest answer a tool can give.

## Proposal

Each check gets a key, an allowlist entry with a reason, and staleness handling, like
`repeat:`. They are listed cheapest and most exact first.

### 1. Static: copies, growth and defeated elision (`mem:`; gate)

Built on `vectorize`'s array provenance, project code only, with no dependencies:

- `copy`: `.copy()`, `np.array(A)`, `np.copy(A)` or `A.astype(A.dtype)` of an `ARRAY` when
  neither the copy nor its source is written afterwards in the function (no augmented
  assignment, no subscript store, not passed to a callee whose parameter is written, not
  returned while the source is also returned or stored). Fix: drop it, or use `np.asarray`
  or `astype(..., copy=False)`.
- `roundtrip`: `np.array(A.tolist())`, `np.array(list(A))`, `np.fromiter(A)`. Fix: `A` or
  `A.astype(...)`.
- `grow`: `acc = np.concatenate/append/vstack/hstack([acc, ...])` or `acc = acc + [..]`
  with `acc` carried around a loop. This is quadratic, and `advise` has no array form of it
  (`STRCAT` covers strings). Fix: collect the parts in a list and concatenate once, or
  preallocate.
- `chain`: two or more consecutive statements, each binding a full-size `ARRAY` from an
  elementwise op on the last one, with every intermediate used exactly once. Fix: one
  expression (numpy then elides the temporaries), in-place ops, or the library function when
  the chain spells one (the `energy` chain is `np.var`, which the duplicate index may already
  know).
- `widen`: `astype(np.int64|np.float64)` of a bool comparison, `np.zeros(n)` used only as a
  mask or counter. These are flagged only when the stored values are provably narrower.

Key: `mem:<path>:<qualname> -> <kind>`, as `repeat:` keys a function and not a line.

### 2. Trace: width, replicas and sparsity (`narrow:`, `replica:`; gate)

The trace already digests every array argument of every recorded call in full. Collecting
a value profile at the same point costs a few reductions: min, max, integrality, exact
`float32` round-trip (lazily, only when the cheaper tests pass) and the share of zeros.

- **Width.** For each project function, per argument and per return value of at least
  `trace-min-bytes`, keep the union of what every traced call saw. If every observation of an
  integer or integral-float array fits a narrower type, report
  `narrow:<path>:<qualname>:<name> -> <dtype>` (`-> bool`, `-> uint8`). The key names the
  function that *produces* the array (return values, by recording project returns
  through the existing `sys.monitoring` hook), because that is where the `astype` belongs.
  Exact, so it gates, with the usual caveat that the tests define the inputs seen. An
  allowlist reason says that production data is wider ("labels exceed 255 in deployment"),
  and that reason is the documentation the code was missing.
- **Replicas.** Keep a weak map from digest to live arrays (ndarrays support weakrefs).
  When a digest arrives for an array that is neither the same object nor sharing memory
  (`np.shares_memory`) with a live array of the same digest, two copies of the same bytes are
  alive at once. Report it at the deepest project function both were made under, with the
  same attribution as repeats: `replica:<path>:<qualname> -> <op>`. Replicas and repeats
  often come together: work done twice usually also stores its result twice.
- **Sparsity** (ZeroSpy's question, at array level). An array over a size threshold that is
  more than 90% zeros in every observation is advice to use `scipy.sparse`, a mask or
  indices. Notice only: dense is often right for speed.

### 3. Trace: per-invocation peak and the floor (advice)

Inside the trace, use `tracemalloc` to record each project invocation's peak above its
entry level. numpy reports its buffers, so no allocator hooks are needed. Attribute the
peak with the invocation serials the trace already keeps. In the report, rank functions by
the largest ratio of peak to the bytes of their arguments and result. That is a
deterministic, input-relative measure of "holds more than it consumes or produces".

Optionally (`pysayme advise --memory --floor xla`, behind an extra such as
`pysayme[xla]`, never in the gate), take each top-ranked function that the static
provenance shows is numpy-only, translate it to `jax.numpy` by rewriting import aliases,
and refuse anything else (in-place assignment, Python control flow on values, object
arrays). Lower it with the shapes and dtypes the trace observed, and print measured peak
next to XLA's argument, output and temporary bytes. HLO metadata maps each fusion back to
its source lines, so the advice can say which lines' intermediates the optimizer removed.
A translation that fails, or a result that disagrees with numpy on the traced input, is
skipped, never reported. Numba's fusion report (`parallel_diagnostics`) is the lighter
fallback when JAX is not installed.

This stays advice: the floor is a lower bound for a different execution model, not
something numpy code can always reach.

### 4. Precision probe (advice, or an opt-in gate)

For a project function that returns `float64` arrays of at least `trace-min-bytes`, rerun
the tests that called it with that function's return values rounded through `float32` (or
`bfloat16` via pychop). This is VPREC at the function boundary, and Precimonious's search
with the test suite as oracle. A function whose rounding leaves every test passing gets
`precision:<path>:<qualname> -> float32`. That means either the precision is more than
anything checks, or the tests do not check precision. Both are worth knowing, and neither
is a fact about the application, so the default is advice. Cost is one test rerun per
candidate, so candidates come from the value and peak profiles above, largest first, with a
budget.

### Not proposed

- Generic LLVM transcoding (Python to C to `clang -O2 -Rpass=...`). LLVM's memory passes
  (SROA, DSE, MemCpyOpt, LICM) remove scalars and stack temporaries, and the expensive
  memory in numpy code lives in heap arrays behind library calls these passes do not see.
  The array-level compilers above already contain this, at the right level.
- TAFFO or FloatSmith on generated C. Both need C sources with annotations, and the
  precision probe asks the same question at a fraction of the cost.
- Per-test memory budgets. pytest-memray already gates them.

## Prototype on tactira/sigmfalyzer

### What is built

- `pysayme memory` (and `check --memory`, `memory = true`): `src/pysayme/memory.py`. It
  checks `COPY`, `ROUNDTRIP` and `WIDEN`, plus `CHAIN` as `likely` (`--likely`): the
  source cannot say how large an intermediate is. A `COPY` is reported only when neither
  the copy nor anything it may alias (views, containers) is written, returned, stored or
  handed to a non-numpy callee, and its source is never written. A `WIDEN` is reported
  only when the mask is never written afterwards. `GROW` stays with `vectorize`.
- `trace-memory = true` (`REDUNDANCY_MEMORY=1`), with `trace`: a `sys.monitoring`
  `PY_RETURN` hook on project code profiles every returned array of at least 4096 bytes
  (alone or in a returned tuple):
  - `_fits` finds the narrowest exact dtype: smaller ints or bool for integers, `float32`
    for a `float64` that round-trips (a 1024-element sample first), the real part's type
    for a complex array with a zero imaginary part, `complex64` for a `complex128` that
    round-trips.
  - The narrowest is joined across every call with `numpy.promote_types`.
  - A return whose dtype one of the function's array arguments already had is the
    caller's width and is not profiled. Without this, every pass-through helper
    (`asarray`, `fftshift`) took the blame for its input.
  - Each returned array is digested and compared with the live returned arrays (held by
    weak reference) that have the same digest. A match that shares no memory
    (`np.may_share_memory`) is a replica.
  - Records go into the trace files as `kind` lines (`trace.read_memory`), and
    `memory.judge` turns them into `narrow:` and `replica:` keys. These sit beside
    `repeat:` keys in `check_trace`, with the same allowlist, reasons and staleness. They
    are judged only by a run that profiled memory.
- Tests: `tests/test_memory.py` (26 cases).

### Static results

`pysayme memory` over the `sigmfalyzer` root (143 files) takes 3.7 s and finds nothing,
even with `--likely`. Before the refinements below it reported four findings, all false:

- A `float` mask that was then written as a float array, which is now excluded.
- `CHAIN`s of scalars that provenance called arrays because `np.round` was involved.
  Chains must now read an array parameter, or a name derived from one.
- Two `CHAIN`s of small arrays.

Its 14 `.copy()` calls on arrays are all snapshots that are written or leave the
function. This is the acceptance bar `vectorize` set: a mature numpy codebase comes out
clean. The static checks earn their place on agent-written code, not on code like this.

### Traced results

40 test files (1563 tests, `-m "not slow and not gpu and not decoder"`, `-n 4`) all pass
under the trace with memory profiling, in 5 min 31 s. On a 4-file subset the run took
25 s untraced, 33 s traced, and 58 s traced with memory profiling. The gate found 112
`repeat:`, 39 `narrow:` and 47 `replica:` keys at 4096 bytes and over.

**Widths (39).** The largest true finding has one root cause. `recording.span` defaults
to `complex128`, but the capture data (ci16 or cf32 scaled) round-trips exactly through
`complex64`:

```
sigmfalyzer/recording.py:block returns complex128 arrays whose values fit complex64 exactly in
every traced call (3244 calls in 98 tests, up to 51.3 MB; 25.7 MB less as complex64)
[narrow:sigmfalyzer/recording.py:block -> complex128:complex64]
```

Its consumers confirm it. `boxer.level.spectrogram_power` and `lora._searched` begin
with `np.asarray(x, np.complex64)`, so each block is read wide and then narrowed again.
`windows._measure`, `windows._scan`, `lora._more` and the `floors` reader report the same
`complex128:complex64` from the same source.

| Class | Count | Examples | Verdict |
|---|---|---|---|
| Data read or built wider than it is | 13 | `recording.span`/`block` (25.7 MB), `windows._scan[1]`, `windows._measure[1]`, `lora._more`, the `floors` reader; `bt.header_null` and `bt._unanimous` (bits in `int16`); `sync.dsss_scramble` (0/1 chips in `int64`); `synth._symbols_at` (symbol levels); `lora._nibbles`; `bt_header._tables[1]` and `sequences.ocusync_hop_grid` (tables) | true (the two tables likely) |
| Complex arrays with a zero imaginary part | 3 | `wifi._subchannel[3]`, `transient.block_moments[0]`, `coherent._held` | likely true; check the inputs |
| Index and count arrays whose range scales with the input | 15 | `matched._layout[0]` (39 MB as `int32`), `lora._flank_hits`, `batched._cut[0]`, `filterbank.response[0]`, `detect._component`, `reductions.moving`/`running`, `bits.from_bits`, `bits.popcount`, `boxer.coarse.batcher_pairs` | false: the tests' sizes bound them, not the code |
| Float grids exact in `float32` because the test rates are | 7 | `pools.Grid.centres`, `channelizer.Plan.centres_hz`, `channels.selection`, `lte._hypotheses`, `receiver.spectrum[0]`, `floors.floor_shape[0]`, `transient.basis[2]` | false: another rate breaks exactness |
| A forwarder handed a Python list | 1 | `backend.asarray` (16.8 MB) | misattributed: the width is set by whoever built the list, which `_given` cannot see |

**Replicas (47).** Most are the same function returning the same bytes twice while both
results are alive (`transforms.fftshift`, 95 times, up to 13.1 MB; `sync._unit`, 256
times). That is the storage side of a `repeat:`, so those keys belong in one finding with
the repeat. The replicas between two different functions are new information:

| Replica | Up to | Cause |
|---|---|---|
| `lora._searched -> recording._mapped` | 25.7 MB | `span` divides by a scale of 1 into a new array, a byte-for-byte copy of the memmap |
| `dsp.mixed -> recording.span` | 16.8 MB | mixing by a zero offset multiplies by a phasor of ones |
| `matched.sliced -> transforms._run` | 4.0 MB | a slice with no shift and no resize gathers a copy of the spectrum |
| `filterbank._turned -> filterbank._centred` | 2.1 MB | a turn by zero |
| `regen.amplifier.amplified -> regen.amplifier.late`, `regen.core.spanned -> regen.core.wander` | 0.1 MB | an identity stage that copies |

Each is an identity case (scale 1, offset 0, no shift) that computes a full copy instead
of returning its input. A traced run is what finds these: no source line is wrong, and
only the values say the operation was the identity.

### What the first iteration taught

1. **Width findings need a range argument, not just tests.** More than half the `narrow:` findings (23 of 39)
   are index, count or grid arrays whose exactness comes from the test parameters, or are misattributed. Two
   changes would remove them:
   - Narrow integers only when the range is plausibly a property of the code, for example
     the same narrowest across tests with different input sizes. Equivalently, require
     that the narrowest did not grow with `value.size` across calls.
   - Never offer `float32` for a grid whose exactness depends on a rate. Offer it only for
     data arrays: those that reached a primitive as signal input.

   Alternatively gate only the `complex128:complex64`, `complex:float` and `int:bool`
   classes, which were true in every case here, and report the rest as advice.
2. **Self-replicas are repeats.** Fold `replica:f -> f` into the `repeat:` finding for the
   same function, and keep `replica:` keys for two different producers. Those were all
   true here, and all were the identity-case copy.
3. **The `_given` rule is essential.** It stops pass-through helpers taking the blame for
   widths and copies that came from their caller.
4. **Cost.** Memory profiling roughly doubles a trace's overhead, because every returned
   array is digested and its range read. The digest could be shared with the call
   recorder when the same array is also a primitive's input.

### Second iteration: the next steps, rerun

The three changes the first run called for are built.

1. **A narrowing is gated only with a proof** (`memory._proof`). Anything else is listed
   in a notice and never fails. The proofs:
   - **structural**: a `complex128` that round-trips through `complex64` (the data's
     format), or a complex array with no imaginary part in at least two tests;
   - **fixed range**: an integer narrowing, to bool included, that holds across returns of
     at least two sizes, with the largest magnitude at the largest size no greater than at
     the smallest. An index or a count grows with its input; a symbol alphabet or a bin
     number does not;
   - **alphabet**: a `float64` to `float32` narrowing whose array holds at most 256 distinct
     values, each recurring at least 8 times on average (counted on the first 65536
     elements). A grid of distinct frequencies is exact only at the tests' rates and fails
     the recurrence test.
2. **Self-replicas are a notice beside the repeats.** A function that returns the same
   values twice while both are alive computed them twice. They are listed as the storage
   side of repeated computation, and `replica:` keys name two different functions only.
3. **Replicas compare by value, with no digest.** A returned array is compared with the
   live returned arrays of its dtype and shape (the newest 32), a 1024-element sample
   first. This costs nothing when no array of the same shape is alive. It also compares a
   held array as it is now, where a digest taken at its return went stale if it was
   written afterwards.

Building it also fixed a deadlock: profiling calls `np.unique`, a traced primitive, so
`Trace.profile` now marks itself as inside a traced call.

Rerun on the same 40 files: 1563 tests pass in 4 min 17 s (5 min 31 s before; the digest
was most of the memory profiling's cost).

| | First run | Second run |
|---|---|---|
| `narrow:` findings | 39 (16 true) | 13 (11 true, 1 likely, 1 misattributed) |
| narrowings in the notice | 0 | 26 |
| `replica:` findings | 47 (most same-function) | 14, all between two functions |
| same-function replicas in the notice | 0 | 31 |

The 13 `narrow:` findings left:

| Finding | Proof | Up to | Verdict |
|---|---|---|---|
| `recording.span`, `recording.block` `complex128:complex64` | structural | 51.3 MB | true: one root cause, the default `dtype` of `span` |
| `windows._scan[1]`, `windows._measure[1]`, `lora._more`, the `floors` reader, `complex128:complex64` | structural | 2.1 MB | true: the same root cause downstream |
| `sequences.ocusync_hop_grid` `complex128:complex64` | structural | 8.3 kB | true: a table exact in single precision |
| `wifi._subchannel[3]` `complex128:float32` | structural (5 tests) | 0.2 MB | likely true |
| `synth._symbols_at` `float64:float32` | alphabet | 2.1 MB | true: modulation levels |
| `lte._hypotheses` `float64:float32` | alphabet | 0.2 MB | true: ±1 SSS sequences |
| `channels.selection` `float64:float32` | alphabet | 53.2 kB | true: a 0/1 indicator built with `.astype(float)` (bool or `float32` would do) |
| `lora._flank_hits[1]` `int64:uint16` | fixed range | 18.5 MB | likely true: a bin number, bounded by the transform size, not by the input |
| `backend.asarray` `float64:float32` | alphabet | 33.6 MB | misattributed: a forwarder handed a Python list, which `_given` cannot see |

Every index and count array of the first run is now in the notice ("range grows with
size"), and so is every frequency grid ("many distinct values"). Four true findings of
the first run moved to the notice with them: `bt.header_null`, `bt._unanimous`,
`sync.dsss_scramble` and `lora._nibbles`. Their tests return them at one size only,
which is the price of asking for evidence. A test at a second size promotes them.

The `replica:` findings are the first run's cross-function ones (`lora._searched ->
recording._mapped` at 25.7 MB, `filterbank._turned -> filterbank._centred`,
`matched.sliced -> transforms._run`, the `regen` identity stages), plus three more:
- `moments.unit_power -> analysis._block`: normalising a block already at unit power
  copies it.
- `floors.chunk_least` and `leastcache.kept_least`: a cache that returns copies to protect
  what it holds. That is deliberate, and an allowlist reason says so.
- `transforms.ifftshift` and `wifi._subchannel`: reported in both directions.

What remains:
- The forwarder case: a width set by a list built in project code and passed through a
  helper. Fixing it would mean recording `np.asarray` of a list at its project call site.
- A pair of functions holding each other's values is reported under both keys.
- A one-size test suite hides true integer narrowings. A notice line names them, so a
  second test size is the fix.

### Third iteration: what a linter cannot see

The second iteration left three open items: a forwarder handed a Python list, a pair of
replicas reported both ways, and one-size test suites. All three are bookkeeping that a
static linter such as perflint could also do. This iteration adds checks that need the
program to run, because they are about how values are **used** (demand) rather than how
they are written:

- whether anything downstream reads an array at all;
- whether it reads all of it;
- how many of its bits any decision depends on;
- what it keeps alive;
- where its memory peaks, down to the line inside a dependency.

It also closes a gap a linter should catch and pysayme did not: copies of fresh arrays.

#### Counterfactual sensitivity (`pysayme sensitivity`; `void:`, `partial:`, `precision:`)

Each test is run in forked children. One child observes the test. Then, for each large
array a project function returns to a project caller, other children run the test again
with that array changed in place as it returns. Every value project code returns afterwards
is digested, and the test's outcome is recorded; the observed run is the baseline.

- `void:` nothing changed under any fill: the computation is dead in that test.
- `partial:` nothing changed with one half (along some axis) filled: that half is never
  read.
- `precision:` with the array rounded through `float32` (or `complex64`), every non-float
  value downstream held: indices, masks, counts, shapes, decisions, and the outcome. This
  is advice, never gated. The tests are its only oracle.

This is value-flow profiling in the spirit of DeadSpy and RedSpy, the lag/drag/void heap
profiles of Röjemo and Runciman, and the Precimonious search with the test suite as
oracle. It is applied at the function boundary, where a fix can be named. The children are
forked after collection and after module fixtures are set up, so a probe never reaches the
parent or another probe. A test whose two observed runs disagree is left out, and so is
any digest the two runs disagree on.

The first build filled with NaN only. That flagged `lora._Reader.own_rate` as void:
- its array feeds `_stands`, which compares the peak power to the median;
- NaN makes the comparison false, which was also the observed answer;
- flipping `_stands` changes the decoded frame, so the array is read.

A region now counts as unread only if four fills all leave the run unchanged: NaN, zero,
a huge finite value, and a comb. The comb is huge every 7th element and zero between; it
is there because any constant fill fails a peak-over-median detector whatever the data.

Run on the same 40 files: 1563 tests pass in 49 min 40 s (about 12× the untraced time),
with 745 arrays probed.

| Finding | Verdict |
|---|---|
| `void: wifi._subchannel[0]` | true: one caller unpacks `_, weight, turn, spin` and drops the gather it computed |
| `void: windows._measure[1]` (2.1 MB) | true in the tests: the segment is held for reuse, but no test's plan falls inside it, so it is re-read from the recording every time. Either the reuse never fires or the tests miss it |
| `partial: cyclo.alpha_profile[0]`, `[2]` | true: `cycle_peaks` reads positive cycle frequencies only, so the negative half (`fftfreq` order) is computed and never read |
| `partial: estimators._contrast`, `cyclic_matrix[1]` | true: the same, in the estimator path |
| `partial: channelizer.Cells.frequency_hz` | true waste, but the region is the tests' choice. `fm` reads the matrix only at detected cells, and the tests' signals sit in the lower channels. Computing the offset at the gathered cells would fix it |

The precision advice lists 117 arrays, 103 of them in two or more tests. It is led by
complex128 data whose source is complex64 on disk (`recording.block`, `matched.channel`,
`sequences.Bank.spectra` at 157 MB). These agree with the `narrow:` findings, and extend
them to computed arrays (FFTs, filters, running sums) that a value check alone cannot
narrow.

#### Structure (`broadcast:`, with `trace-memory`)

A returned array whose every slice along some axis is equal, in at least two returns, is a
materialized broadcast. One whose every element is equal is a constant, and is a notice:
it may be a buffer the caller fills. On the 40 files there are no broadcasts. The constant
notice found two things:
- `copies._noise[1]`, an `np.full(n, scatter)` of a scalar;
- `wifi._subchannel[3]`, constant only because every test passes `left == 0`, which
  corrects the second iteration's "likely true" narrowing of it.

#### Copies of fresh arrays (`FRESH`, static)

The `COPY` rule needed the copy to be only read. A copy of an array that was just made,
which nothing else holds, is redundant wherever the copy goes, written or returned:
`x.astype(f).copy()`, `np.copy(a * b)`, `x[mask].copy()`, `np.copy(np.concatenate(...))`.
It was never reported, and a copy of a method call's result on a receiver of unknown kind
was not examined at all. `FRESH` covers:
- arithmetic and comparisons on arrays;
- gathers with an index array;
- allocating methods, and `astype`/`flatten` on any receiver;
- numpy constructors, ufuncs and FFTs.

Two cases are handled apart:
- a copy of `np.asarray(x, dtype)` is `likely`, since it is a view when the dtype already
  matches;
- a copy of a transpose is left alone, since it lays the array out contiguously.

The read-only `COPY` rule now also checks the root of a copied view (`x[:4].reshape(...)`).
On sigmfalyzer, `FRESH` finds:
- `lora._hamming`: `bit[:, [3, 2, 1, 0]].copy()` copies a fresh gather, true;
- `detect.noise`: `np.asarray(power_db, dtype=np.float32).copy()`, likely.

#### Retention (`retain:`, with `trace-memory`)

A view keeps its whole base alive. A returned array is a candidate when its buffer is at
least 4× its size (2× and 4 kB since the fourth iteration; the gate is a ratio, below); the array may be returned alone, in a tuple, or inside a dict or an
object's fields. Candidates are held by weak reference and checked every 64 project
returns, at each scope change and at dump. A buffer is confirmed when every reference to it
is a candidate view's (`sys.getrefcount`), and the views together are at most a quarter of
it. Any other holder, such as a name or a container, leaves it unconfirmed, which keeps
the check conservative. Confirmed candidates are findings; the rest go to a notice.

The first run reported one key per list position (`cut[0]` to `cut[18]`). It also reported
32 small windows that between them read a fair share of their buffer. List members now
share one name (`[*]`), and the ratio is taken over all of a buffer's live candidate views.
One finding is confirmed: `ocusync_reference.reference_read['lit_power']`, a 3.8 kB slice
of a 16 kB spectrum stored in a dict, which is real but small. The notice lists twelve
candidates whose buffer something else still held at every check, led by
`lora._Block.take`, 2.1 MB views of a 62 MB block.

#### Per-invocation peak, by line (`pysayme peak`; advice)

(Since this section was written, the survey records facts and a separate default policy
ranks them: see [churn.md](churn.md), "Step 1, as built".)

The peak runs as its own plugin, not inside `trace`. The trace digests the inputs of every
primitive call, and that would count in every peak. There are two passes.

1. **Survey.** `tracemalloc` and `sys.monitoring` give each project call its excess: the
   most memory held above what was held at its start. A nested call keeps its own peak
   (`reset_peak` at entry), and its parent folds in the peak it had reached and each
   child's. Per function, the survey keeps the call with the most "over", the excess beyond
   the larger of its array inputs and its result, with its test. A call whose peak was
   reached inside a callee is that callee's peak, and is listed under it ("also the peak
   of") rather than ranked apart.
2. **Focus.** For each top function, its test is rerun with every call watched while the
   function runs.
   - At each new high-water mark a 25-frame snapshot is taken. The last one names the live
     blocks by project line, and by the line inside the dependency that allocated them.
   - The peak inside each C call is charged to the line that made the call: memory a numpy,
     SciPy or LAPACK routine allocates and frees before it returns, which no snapshot
     sees. When a C call (a dispatcher, a class) has a call inside it that reached most of
     its peak, the inner call takes the charge. A C wrapper of Python code (`lru_cache`) is
     treated as the Python call it wraps.

The first run ranked whole call chains: nine of the top 20 were one Bluetooth path, each
reporting the same peak reached deeper down. It also reported `lru_cache` wrappers as C
calls. Both are fixed as described above.

On the same 40 files the survey takes 4 min 30 s, about what the trace takes. The ten focus
runs take 31 min. The top ten:

| Call | Over its inputs and result | Where, as reported | Verdict |
|---|---|---|---|
| `matched.profiles` (and six callers, `lte.read` among them) | 488 MB | `transforms.py:92 -> scipy/fft/_duccfft/basic.py:31` 188 MB; peak inside `concatenate` at `matched.py:356` | real: a batch of spectra concatenated whole |
| `matched.sliced` (and 16 callers) | 482 MB | `matched.py:131` (`where`), `:127` (`take`), `:103` (`_layout`'s `zeros`) | true: `take`, then `taken * scale`, then `where` hold three output-sized arrays. Scaling and masking in place holds one |
| `synth.noise` (and 11 callers) | 472 MB | `synth.py:52` | true: `rng.normal(size=(n, 2)) @ [1, 1j]` builds temporaries three times the result's size; `.view(np.complex128)` of the `(n, 2)` array is free |
| `lora.Mode.nominate` | 397 MB | `lora.py:936-952`; peak inside `unique` at `:943`, `lexsort` at `:954` | real: candidate tables built whole before ranking |
| `lte.prb_of` | 285 MB | `lte.py:293 -> scipy/signal/_short_time_fft.py:1252` 164 MB, `-> numpy/lib/_arraypad_impl.py:115` 82 MB | true, inside the dependency: `welch` over the whole block materializes every segment. Averaging in chunks would hold one |
| `bt_payload.sync_statistics` (and 41 callers) | 285 MB | peak inside `absolute` at `bt_payload.py:330` | real: magnitudes of the whole correlation at once |
| `backend.uniform_filter1d` | 336 MB | `backend.py:247-255 -> array_api_strict/...` | the tests' strict array-API backend, which copies at every step |
| `boxer.energy_figure.draw` | 257 MB | `energy_figure.py:122 -> matplotlib/colors.py:844` 105 MB | true, inside the dependency: matplotlib turns the whole image into RGBA float64. Decimating to the figure's pixels first would hold far less |
| `boxer.coarse.frame_power` (and 17 callers) | 218 MB | `coarse.py:49-59` | real |
| `reductions.moving` | 201 MB | `reductions.py:50-53 -> array_api_strict/...` | the tests' strict backend again |

These are advice. Every peak is real, but whether one is worth fixing is a judgement: a
50 MB recording held as complex128 and transformed whole will peak at a few times its size.
The output names the line to look at in each case, three of them inside SciPy, matplotlib
and numpy.

#### XLA floor: coverage check only

`pysayme peak --floor` says, for each ranked function, whether rebinding numpy to
`jax.numpy` would trace it. A function traces when every call it makes is a numpy, FFT,
array-method or harmless builtin call, it writes no array in place, and no branch tests an
array's values. On sigmfalyzer, 0 of the top 10 trace (0 of 20 in the first run). The
reasons:
- calls into other project functions (most of them);
- `lru_cache` wrappers;
- in-place writes;
- branches on array values;
- `rng.normal`.

The scope set a 25% coverage bar for building the lowering. On this codebase the floor
would need inlining across project functions, which is a different tool, so the lowering is
not built. The check stays, so another codebase can be measured against the same bar.

### Fourth iteration: suggestions from another project

Another project using these checks sent five suggestions. All five are built.

#### Rank the peak by input size

A 300 MB peak on a 300 MB input is a different problem from a 300 MB peak on a 100 kB
input. The survey now keeps two calls per function:
- the one with the most `over`, ranked with `--by bytes`;
- the one with the highest `ratio`, ranked by default. The ratio is `over` divided by the
  larger of the call's array inputs and its result, with a 64 kB floor.

Measuring the input took a second pass. The first run counted only `numpy.ndarray`
arguments. Arrays from `array_api_strict` (the tests' strict backend) and arrays held in
`self` measured 0 bytes, which put the strict-backend paths at the top at 5000×. Inputs now
count:
- any array-API array (its `nbytes`, or a wrapped ndarray's);
- the members of tuples, lists and dicts, and objects' fields, two levels down, each
  array once.

A call handed no arrays at all (a path, a count, a spec) is still measured against the
64 kB floor, so its ratio ranks it by bytes. `energy_figure.draw`, `filterbank._chunk` and
`filterbank.response` are such calls.

#### Leave out costs that only happen once

The first call at an input size is held back to the end of the run. It paid a one-time
cost when both of these hold:
- a later call with an input at least as large held under half of it;
- at least half of the difference was still allocated when the first call returned.

The second condition came from the first run. Without it, 289 functions were flagged,
because a later call on different data that does less work also holds less. A cache, an
FFT plan or a lookup table stays allocated; data-dependent work does not.

Measuring "still allocated" has one catch. At the return event, the returning frame's
locals are still alive, so every scratch array looks kept. Arrays that only the frame holds
are subtracted. These are found by reference count: four references when the frame is the
only owner, and for a view, a base that only the view holds.

Imports are the other one-time cost. A call during which `sys.modules` grew, and which left
at least half its peak allocated, is left out too. That removed three entries from the
sigmfalyzer ranking: `scripts/tune-bin.py:main`, `lora.draw` and `boxer.window.figure`, the
calls that import matplotlib. The output lists what was left out, largest first:
67 functions on sigmfalyzer, led by:
- `matched.sliced`, 239 MB, which fills a per-shape layout cache;
- `registry.Context.get`, 63 MB, a registry cache.

The focus has the same problem in miniature: the test it reruns may hold the first call.
`PYSAYME_PEAK_GIVEN` passes the survey's input size. The focus prefers a call of that size
that repeats one already made in the test. Where the test made no second call, the output
says one-time costs may be in the focus.

#### Tests that drive tracemalloc themselves

While a survey or focus runs, `tracemalloc.start`, `stop`, `clear_traces` and `reset_peak`
are wrapped:
- `start()` while tracing does nothing, as in CPython, and the matching `stop()` keeps
  tracing. A test that measures its own code leaves the watch running.
- `reset_peak()` first folds the peak into the innermost open call.
- A `stop()` of tracing the test did not start, or `clear_traces()`, cannot be survived.
  The calls open at the time are dropped, and tracing restarts at the next test.

A stop the wrapper did not see, by a name bound before it was installed, is found at the
next project call. Every such test is listed with what it did. sigmfalyzer has none, so the
checks rest on the tests in `tests/test_peak.py`.

#### Tuple unpacking in the static copy check

`u, s, vh = np.linalg.svd(m)` bound names that `vectorize`'s provenance did not know were
arrays, so `s.copy()` was never examined. The memory checks now type names bound by tuple
unpacking from:
- a tuple of array expressions;
- numpy and SciPy functions that return a tuple of arrays: `svd`, `qr`, `eigh`,
  `histogram`, `meshgrid`, `nonzero`, `split`, `welch`, `stft`, `spectrogram`, `freqz`,
  `lfilter` with `zi`, filter designs without `output=`, and `np.unique` with `return_*`.

Mixed tuples name their array positions (`lstsq`, `find_peaks`). A starred target, or
unpacking an array of unknown rank, binds nothing. The parts of `np.split` and
`np.broadcast_arrays` are views of their arguments, and are aliased to them.

Writing the tests exposed an old false positive. A view's values change when its base is
written, and that was not tracked: `v = x[1:]; t = v.copy(); x[1] = 9` reported `t` as a
needless copy. Writes now flow back from a base to its views.

On sigmfalyzer, 303 more names are typed as arrays, mostly from `np.unique` with
`return_*`, `welch`, `nonzero` and tuples of expressions. No new copy finding comes of it:
the codebase does not copy these names.

#### `retain:` gated on the ratio, not the bytes

A `retain:` finding is now gated on the buffer being at least `trace-retain-ratio` (4)
times the views that alone keep it, whatever its size. `trace-min-bytes` no longer applies
to it. The trace records candidates from 2× and from buffers of 4 kB, which is the cost of
watching, not the gate. The ratio confirmed is kept and printed. The sigmfalyzer finding is
unchanged, `ocusync_reference.reference_read['lit_power']`, now reported as 28× the views
of it. The notice has 11 candidates, among them views far below the old byte floor, such
as `lte.folded[0]` (a few bytes of a 3.9 MB buffer).

#### The peak on sigmfalyzer, ranked by ratio

The survey takes 5 min. The full run with ten focus reruns takes 50 min.

| Call | Over | Ratio | Where, as reported | Verdict |
|---|---|---|---|---|
| `boxer.energy_figure.draw` | 257 MB | no array input | `energy_figure.py:122 -> matplotlib/colors.py:844` 105 MB | as before: matplotlib's RGBA float64 image |
| `waterfall._spectra` | 103 MB | 1566× | `recording.py:593` (`empty`) 51 MB, `waterfall.py:198` (`astype`) 26 MB | true: the block is read as `complex128` (51 MB) and then cast to `complex64`, both held. `recording.span` takes a `dtype`, which `block` does not pass on; reading as `complex64` holds half. The ratio is against the job's 33 kB of arrays: the block itself comes from a file |
| `filterbank._chunk` | 77 MB | no array input | `transforms.py:92 -> scipy/fft` 17 MB, `filterbank.py:207` (`zeros`) 17 MB | real |
| `hops.comb` | 117 MB | 1058× | `hops.py:264-265`, peaks inside `cos` and `sin` | true: each block's phase grid (58 MB) and its cosine, then its sine, are held at once. Writing the cosine and sine into one scratch array (`out=`), or a smaller block, halves it |
| `filterbank._centred`, `.response` | 33 MB | no array input | `filterbank.py:206-210`, `numpy/fft/_helper.py` | real |
| `lora.Mode.__init__` | 16 MB | no array input | (survey only) | 312 calls: a table built per instance |

Two rows are new to the ranking: `waterfall._spectra` and `hops.comb`. Both hold about a
thousand times their array input, and both were below the bytes ranking's top ten. Both
show what the ratio is for, and its limit: it finds calls whose memory the caller cannot
see from the size of what it handed over, which includes calls that read their data from
a file. The
strict-backend rows (`backend.uniform_filter1d`, `reductions.moving`) left the top once
their inputs were measured.

## Rollout

1. Static `mem:` kinds on the sigmfalyzer and gravity-inversion corpora (see
   `docs/validation.md`), with the same acceptance bar as `vectorize`: a mature numpy codebase
   should come out nearly clean, and every default finding should be a true positive.
2. Value profile and replicas in the trace. Measure the overhead against the current digest
   cost, which dominates a trace already.
3. Per-invocation peak in the report, then the XLA floor in `advise`.
4. Precision probe last, as advice.

## Open questions

- Should `narrow:` key on the producing function, or on the dataclass or attribute that holds
  the array? The holder is where the type is declared, when there is one.
- Arrays that cross into compiled kernels with fixed dtypes (numba signatures, C extensions)
  must not be narrowed. The trace can tell when a narrower array would have failed the
  callee's dtype check only by rerunning, so the first version should exclude arguments of
  functions that are `njit`-compiled or that call `.ctypes`.
- Replicas between a test and its fixture (a test that keeps the input it passed) are test
  driven, and should follow `trace-tests` like repeats do.

## Appendix: measurement scripts

```python
# XLA floor and numpy peak for `energy`
import tracemalloc, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
def energy(x):
    centered = x - x.mean(); sq = centered * centered; return (sq / x.shape[0]).sum()
x = np.random.default_rng(0).standard_normal(10**6)
tracemalloc.start(); base = tracemalloc.get_traced_memory()[0]; energy(x)
print("numpy extra peak", tracemalloc.get_traced_memory()[1] - base)
c = jax.jit(energy).lower(jax.ShapeDtypeStruct(x.shape, jnp.float64)).compile()
m = c.memory_analysis()
print("xla arg", m.argument_size_in_bytes, "temp", m.temp_size_in_bytes, "out", m.output_size_in_bytes)
```

```python
# Numba: fused loops and remaining allocations
import re, numba
f = numba.njit(parallel=True)(energy); f(x)
f.parallel_diagnostics(level=4)
print(len(re.findall(r"@NRT_MemInfo_alloc\w*\(", next(iter(f.inspect_llvm().values())))))
```

```python
# Value profile: narrowest exact dtype
def narrowest(a):
    if a.dtype.kind in "iu":
        lo, hi = a.min(), a.max()
        if lo >= 0 and hi <= 1:
            return np.bool_
        for t in (np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32):
            if np.iinfo(t).min <= lo and hi <= np.iinfo(t).max:
                return t
    elif a.dtype.kind == "f" and a.dtype.itemsize > 4:
        if np.isfinite(a).all() and np.array_equal(a, np.round(a)):
            return narrowest(a.astype(np.int64))
        if np.array_equal(a.astype(np.float32).astype(a.dtype), a):
            return np.float32
    return a.dtype.type
```

`pythran -P kernels.py` prints the optimized Python for functions with a
`#pythran export` line.
