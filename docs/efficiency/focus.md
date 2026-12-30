# Peak focus and startup costs

`pysayme peak --top 3 -- tests` surveys the suite and reruns each selected test
with detailed tracing for its ranked function. Use `--no-focus` to skip reruns.
`--focus-timeout SECONDS` bounds each rerun independently.

For functions that import expensive dependencies on demand, use
`pysayme peak --preload matplotlib.pyplot -- tests`. Repeat `--preload MODULE`
for each dependency. The survey runs unchanged. Each focus process imports
the requested modules before tracing, so their setup allocations stay out
of the focused measurement. Import time counts toward the rerun timeout.
Preloading can change initialization order and module state.

## Numba warm-up

When the target triggers Numba compilation, focus pauses detailed monitoring
until the outermost recognized compiler call returns or raises. It also stops
allocation tracing when it owns the tracer and the test has no active tracing
session. Focus measures growth separately before and after compilation and
reports the largest segment. An allocation that spans the pause counts in
the segment where it was made. The survey still ranks whole calls. A later
call at the same input size takes precedence over a segmented first call.

Compilation still counts toward the deadline. To measure a warmed kernel,
create an importable module such as `warmup.py` in the project root that
calls the dispatcher once for each signature used by the test.

```python
import numpy as np
from myproject.kernels import transform

transform(np.zeros(8, dtype=np.float64))
```

Run `pysayme peak --preload warmup -- tests`. Match argument types,
array dimensions and memory layout to the real inputs. Importing a lazily
compiled dispatcher alone does not compile its signatures. The warm-up
runs in each focus process and may change caches or other module state.

## Reading partial results

Deep tracing starts when the target function first runs in the CLI rerun.
Call sites and names for C calls are resolved when their temporary memory
qualifies for reporting. While the first call runs, each geometric increase
in traced memory publishes a sample before the full snapshot. After a call
finishes, focus saves the best completed call. Each checkpoint replaces
the previous file atomically in the CLI's temporary directory.

If a rerun times out, the report labels checkpoint details **partial focus**.
A sample gives the traced growth and the nearest project call site.
An allocation may have occurred elsewhere. A completed call includes the
usual live allocation and C peak details. The untracked RSS estimate can
include memory used by PySayMe and the Python runtime. A later call could have used more
memory.

At the deadline, the CLI requests a traceback from the focus process.
**Running at timeout** identifies the main thread's innermost Python line outside
PySayMe and its sampling calls, along with the nearest available project caller.
For a native call it shows
the Python call site. This single observation can help locate a stall even
before the first memory sample. It does not measure time spent on that line.
The rerun uses SIGUSR2 when available and allows up to one additional second
for the dump. If startup is incomplete, the signal is reserved or blocked,
or the stack is unavailable, the CLI still reports the survey and any checkpoint.

## Startup and normal work

The default ranking excludes project module bodies (`<module>`), project calls
during module initialization, and peaks observed inside recognized Numba,
Torch Dynamo, Torch Inductor and JAX compiler entry points. The survey records
`startup` as `import` or `jit` on affected calls. A larger peak reached by
the same caller after compilation can still qualify. A function named
`compile` outside the recognized compiler modules is ordinary project code.

For startup analysis, set `include-imports = true` in the [memory policy](memory.md).
Set `include-first-calls = true` too to include initial cache and planning costs.
Older facts can still identify module bodies by name. Detecting compilation
requires collecting fresh facts. Native compiler work with no recognized
Python entry point can still be attributed to the caller.

Memray collection also separates allocations under project module bodies
and recognized JIT compiler frames into `<module>` and `<jit>` buckets.
They count toward test totals. Set `include-imports = true` to rank these
buckets alongside ordinary allocation sites.
