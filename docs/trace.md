# Tracing repeated computation

pysayme's checks are static: they find code that duplicates other code. A function can
also be called twice on the same input, and then the work is done twice whether or not
any line of it is copied. `tools/trace_redundancy.py` finds that by running the project
and recording what it computes.

It is a development tool beside the other tools under `tools/`. It is not part of the
gate, it changes nothing in `src/pysayme`, and a trace slows the run it measures.

## Use

As a pytest plugin, one trace file for the run:

```
PYTHONPATH=tools python -m pytest -p trace_redundancy --no-cov
python tools/trace_redundancy.py report redundancy-trace.jsonl --top 25
```

The plugin clears the trace files it wrote (`file`, `file.gw<N>`, `file.child-<pid>`, and
nothing else that shares the name) when it starts, so a second run does not double the
first. Under xdist each worker writes `redundancy-trace.jsonl.<worker>`, and `report` reads the
file and every `file.*` beside it, so `-n auto` works. Around any code:

```python
import trace_redundancy

with trace_redundancy.Trace() as trace:
    work()
trace.dump("trace.jsonl")
```

`report` takes several files and `--json` for the analysed rows, so two traces can be
compared before and after a change, or a gate can read the repeated time.

## What it records

While a `Trace` is entered it wraps the numpy and scipy primitives that cost something
(`trace_redundancy.PRIMITIVES`: convolutions and correlations, the FFTs, resampling,
filters, order statistics such as `median` and `sort`, `einsum`, `ndimage` filters and
others) and the functions the settings name. For each call it keeps the op, a key for each
argument, the nearest three project frames, the process and the wall time. A traced call
made inside a traced call, on the same thread, is the outer call's work.

A run is the unit: one test under the plugin, or one `with Trace()` block. Under the plugin
collection has a scope of its own (`collect:<module>`), so work done at import is not one
pseudo-run with everything else, and a module- or session-scoped fixture has one too
(`fixture:<name>`), so its work is not counted toward whichever test needed it first.

### The key

A call is keyed by its signature, with defaults applied, so `fft(x, 8)`, `fft(x, n=8)` and
`fft(a=x, n=8)` are one op. (`fft(x)` on an array of length 8 is not unified with them:
`n=None` and `n=8` differ as written.) Each argument is keyed by its name and value:

- a scalar or string by value (a long one by a digest);
- a function by module, qualified name and what it does, with the values its closure and
  defaults hold, so `lambda v: v * k` made with two values of `k` is two calls;
- an array by a blake2b digest of its dtype, shape and bytes;
- a list, tuple, dict or dataclass by what it holds, to any depth.

An argument that has no value to read (an object with only a default `repr`, an object
array, a device tensor whose `__array__` cannot copy to the host) makes the whole call
**unkeyable**: it is counted, and left out of duplicates and siblings, so it can neither
hide a repeat nor invent one. The report states how many calls were unkeyable.

Arguments are keyed *before* the call, so a function that overwrites its input is keyed by
what it was given, and the hashing is not part of the call's time. `out`,
`overwrite_*`, `workers` and `check_finite` change where a result goes or how it is
computed, not what it is, so they are not part of the key (the `ignore` setting adds more)
and `fft(x, overwrite_x=True)` and `fft(x)` are one repeated call. A constant array (zeros, a DC level) repeats
by coincidence and is left out. Nothing the key does can raise into the traced code: a
failure to key makes the call unkeyable, and a failure to record is counted in
`Trace.errors`.

## The report

| Section | Meaning |
|---|---|
| duplicates | the same op, parameters and input bytes more than once in a run, ranked by the time of every call after the first; call once, or cache |
| shared | duplicates made under more than one `Trace.tag`; set `trace.tag` to the consumer that is running (a sensor, a pass) and work several consumers repeat shows as one row |
| siblings | the same op on the same input bytes under different parameters, such as one signal transformed at two sizes; not mergeable as they stand, but one lower-level product may feed both |

Each row names the call path, innermost first: `a.py:9<b.py:4<c.py:7`. Rows from different
tests with the same op, parameters and sites are folded, so a pattern seen in many tests
ranks above a one-off.

## Settings

`[tool.trace_redundancy]` in `pyproject.toml`. An environment variable overrides its key.
An unknown key is an error.

| Key | Variable | Meaning |
|---|---|---|
| `pure` | `REDUNDANCY_PURE` | `module:function` to record: functions that are pure in their arguments (comma separated in the variable) |
| `primitives` | `REDUNDANCY_PRIMITIVES` | more `module:function` to record, beside the built-in list; any function works, not only project code |
| `forwarders` | `REDUNDANCY_FORWARDERS` | file names of project modules that only forward to a primitive; a call site skips them and names their caller |
| `ignore` | `REDUNDANCY_IGNORE` | more argument names to leave out of every key, beside `out`, `workers`, `check_finite` and `overwrite_*` |
| `output` | `REDUNDANCY_TRACE` | the file the plugin writes; `redundancy-trace.jsonl` |
| `children` | `REDUNDANCY_CHILDREN` | trace the interpreters a traced process spawns; `true` (`0` turns it off) |

```toml
[tool.trace_redundancy]
pure = ["myproject.dsp:taps"]
primitives = ["myproject.dsp:heavy_filter"]
forwarders = ["transforms.py"]
```

Under the plugin, a `pure` or `primitives` name that does not resolve stops the run with an
error, so a mistyped entry cannot silently trace nothing. A built-in primitive that is not
installed is skipped. A name is wrapped when its module is imported: while a trace is
entered an import hook wraps what a module holds as soon as it has loaded, and does not
count a library's import-time work as a call (importing project code is counted: that is
what the plugin's `collect:` scopes are). A spawned interpreter therefore needs no project
on its path when it starts, and sees the scipy its job imports later. The hook costs a
little on every import while a trace is entered. It changes no loader: each load goes through
a stand-in for that one load, so nothing is left on a shared loader (a builtin importer,
pytest's assertion rewriter) when the trace ends, and each module is judged library or
project on its own. The plugin imports the names the settings
give after collection, which is where a mistyped one stops the run.

A name must be a function. A name may be a method: `pkg.mod:Class.method` replaces it on its class (a static or class
method stays one; an inherited method is put on the subclass named, as the static or class method it is, and
removed again; a `property` or `cached_property` is refused, as it would stop returning its value). Its
`self` is keyed by what it holds, if it is a dataclass or a container, so a method of an
object the key cannot state is counted as unkeyable.

A function memoised with `functools.lru_cache` is recorded beneath its cache: a hit does no work and is not a call, and only a miss is, so a repeat that shows
up is a miss that did the same work again (a cache that was cleared or is too small).

## Spawned interpreters and threads

Threads are traced independently. A worker process is a fresh interpreter, so a `Trace`
entered with `children=True` (the plugin's default) puts `tools/` on `PYTHONPATH` and sets
`REDUNDANCY_CHILD_OUTPUT`, and `tools/sitecustomize.py` starts a trace in any Python the
process then starts, including a `ProcessPoolExecutor` under the `spawn` start method. Each
child writes `output.child-<pid>` (as an absolute path, whatever its working directory)
every 1000 calls or 5 seconds and when it exits, so a worker that is killed loses little.
The parent's settings go to the child as `REDUNDANCY_*` variables; a child does not read the
`pyproject.toml` of its own working directory.

Tracing never makes another program fail. A child that cannot trace (no numpy, a fault)
runs untraced and prints nothing, unless `REDUNDANCY_DEBUG` is set. It does import numpy and
this module at start-up, and not pytest. Set `children = false` to leave every subprocess
alone. A child
takes the scope and tag the parent had when it was started, so a pool created once keeps
them for its life. A `sitecustomize` the tool shadows still runs.

## Numba kernels

`REDUNDANCY_NO_JIT=1`, or `trace_redundancy.no_jit()` before the project is imported, sets
`NUMBA_DISABLE_JIT` and replaces `numba.njit` and `numba.jit` so each kernel is the plain
function behind a recorder: the report then sees a kernel run twice on the same bytes, and
the numpy calls inside it are the kernel's, not separate ops. A kernel is named by its
module and qualified name. `vectorize`, `guvectorize`, `stencil` and `cfunc` are not
replaced, and a kernel that was compiled before `no_jit()` ran is not recorded: entering a
`Trace` warns of any it finds.

Kernels run at interpreter speed in this mode, so a pass can take a hundred times as long.
Counts are meaningful and times are not: a kernel's share of the traced time is not its
jitted cost, least of all for `parallel=True` kernels, whose `prange` runs serially.

## Limits

- It sees the wrapped primitives, the named functions and numba kernels. Work in other
  compiled extensions is invisible.
- A repeat is found only if a run makes it; the static passes find what no run reaches.
- Equal bytes are not always equal work to remove: whether two calls may merge depends on
  the project's own rules, such as bit-exact outputs, which the trace cannot know.
- Arrays are digested in full, so a trace is a measurement run and never a default. An
  object that is only a default `repr` cannot be keyed, so a method called on one is
  unkeyable.
- While a module executes under a trace, its `__loader__` is a stand-in, so
  `isinstance(__loader__, SourceFileLoader)` is false at import time (and `pkg_resources`'
  type-keyed provider lookup falls back to its default). `importlib.resources`,
  `pkgutil.get_data` and `__loader__.get_source` still work, and the real loader is back on
  `__loader__` and `__spec__.loader` once the module has loaded.
