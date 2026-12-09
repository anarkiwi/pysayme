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
PYTHONPATH=tools python -m pytest -p trace_redundancy -n0 --no-cov
python tools/trace_redundancy.py report redundancy-trace.jsonl --top 25
```

Run it with `-n0`: xdist workers would append to the same file. Around any code:

```python
import trace_redundancy

with trace_redundancy.Trace() as trace:
    work()
trace.dump("trace.jsonl")
```

## What it records

While a `Trace` is entered it wraps the numpy and scipy primitives that cost something
(`trace_redundancy.PRIMITIVES`: `convolve`, `correlate`, the FFTs, `resample_poly`,
`lfilter`, `welch`, `firwin` and others) and the project functions the settings name. For
each call it keeps the op, its scalar parameters, a blake2b digest of every array argument
(dtype, shape and bytes), the nearest three project frames, the process and the wall time.
Arrays are digested in full, so a trace is a measurement run and never a default.

A run is the unit: one test under the plugin, or one `with Trace()` block. A traced call
made inside a traced call is the outer call's work, not an op of its own. A constant array
(zeros, a DC level) is left out of the report, since it repeats by coincidence.

## The report

| Section | Meaning |
|---|---|
| duplicates | the same op, parameters and input bytes more than once in a run, ranked by the time of every call after the first; call once, or cache |
| shared | duplicates made under more than one `Trace.tag`; set `trace.tag` to the consumer that is running (a sensor, a pass) and work several consumers repeat shows as one row |
| siblings | the same op on the same input bytes under different parameters, such as one signal transformed at two sizes; not mergeable as they stand, but one lower-level product may feed both |

Each row names the call path, innermost first: `a.py:9<b.py:4<c.py:7`. Rows from different
tests that name the same sites are folded, so a pattern seen in many tests ranks above a
one-off.

## Settings

`[tool.trace_redundancy]` in `pyproject.toml`. An environment variable overrides its key.
An unknown key is an error.

| Key | Variable | Meaning |
|---|---|---|
| `pure` | `REDUNDANCY_PURE` | `module:function` of project functions that are pure in their arguments and not memoised; each is recorded as an op (comma separated in the variable) |
| `forwarders` | `REDUNDANCY_FORWARDERS` | file names of project modules that only forward to a primitive; a call site skips them and names their caller |
| `output` | `REDUNDANCY_TRACE` | the file the plugin appends to; `redundancy-trace.jsonl` |

```toml
[tool.trace_redundancy]
pure = ["myproject.dsp:taps"]
forwarders = ["transforms.py"]
```

## Numba kernels

`REDUNDANCY_NO_JIT=1`, or `trace_redundancy.no_jit()` before the project is imported, sets
`NUMBA_DISABLE_JIT` and replaces `numba.njit` and `numba.jit` so each kernel is the plain
function behind a recorder: the report then sees a kernel run twice on the same bytes, and
the numpy calls inside it are the kernel's, not separate ops. `vectorize` and the other
decorators are not replaced.

Kernels run at interpreter speed in this mode, so a pass can take a hundred times as long.
Counts are meaningful and times are not: a kernel's share of the traced time is not its
jitted cost.

## Limits

- It sees the wrapped primitives, the named pure functions and numba kernels. Work in
  other compiled extensions is invisible.
- A repeat is found only if a run makes it; the static passes find what no run reaches.
- Equal bytes are not always equal work to remove: whether two calls may merge depends on
  the project's own rules, such as bit-exact outputs, which the trace cannot know.
