# `vectorize` and `advise`

`pysayme vectorize` fails on pure-Python loops over numpy arrays that one numpy call
replaces. A finding names the call, an allowlist entry carries a reason, and the list
only shrinks, as for duplicates. `pysayme advise` ranks every loop worth refactoring,
vectorizable or not, and never fails. Both are static: they parse project code, need no
dependency index, and run nothing. See [workflow.md](../workflow.md) for where each runs.

A hand-written `for i in range(len(x)): acc += x[i] * y[i]` re-implements `numpy.dot`
as a copy re-implements a dependency function, but there is no library body to compare
it with. The loop is recognised by what it does: a provenance pass finds the arrays, a
legality pass proves the body is a pure expression of same-index reads, and the same
walk translates it to the numpy form shown in the finding.

## Use

```toml
[tool.pysayme]
vectorize = true          # check and the pytest item also gate on vectorize findings
```

```
pysayme vectorize [roots]           # vectorize findings alone; exit 1 on a new one
pysayme vectorize --likely          # also the unproved tier
pysayme check --vectorize           # duplicates and vectorize, one allowlist
pytest --pysayme-vectorize          # the same, in the plugin's gate item
pysayme advise [roots]              # ranked advice; exit 0
pysayme advise --profile out.prof   # ranked by measured time
```

## Scope

- Every function, method and nested function is its own scope, named by qualname; the
  module body is the scope `<module>`.
- A file that imports no module of `array-libs` is skipped.
- A function decorated by anything from `numba` or `cython`, or by a decorator named
  `jit`, `njit`, `vectorize`, `guvectorize`, `stencil` or `cfunc`, is skipped.
- Files matching a `vectorize-exclude` glob are skipped. The default leaves out tests
  (`tests/*`, `*/tests/*`, `test_*.py`, `*/test_*.py`, `conftest.py`): a test oracle is
  naive on purpose.

## Provenance

Each scope gives every local name one kind, or none:

| Kind | Meaning |
|---|---|
| `array` | an ndarray |
| `elem` | one element of an array |
| `listed` | a list or tuple made from an array (`A.tolist()`, `list(A)`, `sorted(A)`, `tuple(A)`) |

`array` comes from:
- a parameter annotated `ndarray`, `NDArray[...]` or `ArrayLike`, with or without
  `| None`, string annotations included (`list[np.ndarray]` is not one);
- a call whose resolved name starts with a module in `array-libs` (import aliases
  followed), unless it is a scalar-returning name (`sum`, `mean`, `argmax`, `dot`,
  `norm`, a dtype constructor, ...);
- a method of an array, unless it reduces (`sum`, `max`, `item`, `tolist`, `nonzero`, ...);
- arithmetic or a comparison with an array operand; a unary operator but `not`;
- slicing or masking an array; `.T`, `.real`, `.imag`;
- a conditional expression whose branches agree.

Indexing an array with anything but a slice or mask gives `elem`, as does indexing a
`listed`. A name assigned more than once keeps a kind only when every assignment agrees;
three passes settle names defined from each other. A name with no kind never produces a
finding.

## Legality and translation

A loop is matched only if its body translates, piece by piece, into numpy. Anything
that does not translate makes the loop opaque, and it stays silent.

What iterates:
- `for v in A`, `for v in A.tolist()`, `enumerate(A)` unpacked to `(i, v)`, `zip(A, B,
  ...)` with at least one array and every operand array-like;
- `range(n)` or `range(lo, n)` with a literal `lo` and `n` a length of an array:
  `len(A)`, `A.size`, `A.shape[0]`, a name assigned one, or one of those minus a literal.

What a body expression may hold:
- constants, the element variables, loop-invariant names (not written in the loop, not
  arrays), and `math`, `cmath` or `numpy` constants (`pi`, `e`, `tau`, `inf`, `nan`);
- the index as a value, which becomes `np.arange` over the bounding array's length;
- `A[i]`, `A[i + k]`, `A[i - k]` with a literal `k`, which become
  [slices](#slices); `A[c]` with a loop-invariant `c`;
- arithmetic, bitwise and unary operators, and one comparison; `and` and `or` (to `&`
  and `|`); `x if c else y` (to `np.where`); `.real`, `.imag`;
- calls to: a `math` or `cmath` function with a numpy ufunc (`hypot`, `atan2` to
  `arctan2`, `fabs` to `abs`, `phase` to `angle`, ...); a numpy ufunc; `abs`; `min` and
  `max` of two (to `np.minimum`, `np.maximum`); `pow`; `int`, `float`, `complex`, `bool`
  of an element (to `.astype`); a module-level, undecorated function whose body is one
  `return` expression and takes no defaults, `*args`, `**kwargs` or keyword-only
  arguments, inlined up to three levels deep.

Keyword arguments, starred arguments, any other call, any other subscript, and reading a
name the loop writes are opaque. A `for` with an `else` is opaque. Since a match needs
the body to be one of the shapes below, `break`, `continue`, `return`, `try`, `with`,
I/O and stores to anything but the output are excluded too.

## Slices

A read `B[i + k]` under `for i in range(lo, len(A) - h)` touches `B[lo + k]` up to, not
including, `B[len(A) - h + k]`, and the slice printed is exactly those elements:

- Of the bounding array `A` itself the stop is counted from the end: `A[1:]`, `A[:-1]`,
  `A` when it is all of it.
- Any other array gets the absolute stop, since nothing says where it ends:
  `B[:len(A)]`, `B[1:len(A) + 1]`. A stop below a length is clamped,
  `B[:max(len(A) - 1, 0)]`, because a negative stop would count from the end of `B`
  where the loop's range is empty. Nests clamp a stop that subtracts
  (`out[:max(n - 1, 0)]`); a bare name such as `n` is taken to be a count.
- `out[i] = e` assigns the same slice of `out` (`out[1:len(A)] = ...`), so elements the
  loop never writes keep their values; `out.append(e)` becomes `out.extend(...)`, so
  what the list already held stays.

Refused, so the loop stays silent: a read that starts below zero (`A[i - 1]` from
`range(len(A))` wraps to the last element), a read of the bounding array past its end,
a nest index shifted down from a start that is not a literal, and a read of the stored
array behind the index or at a fixed position (`out[i] = out[i - 2] + 1`, `out[i] =
out[i] + out[0]`), which sees what an earlier iteration stored.

## Idioms

| Idiom | Shape | Numpy form, as the finding shows it |
|---|---|---|
| `MAP` | `out.append(e)` or `out[i] = e`, one statement; `[e for v in A]`, bare or in `np.array`, `np.asarray`, `list`, `tuple`, `sorted` | the translated `e` |
| `STENCIL` | a `MAP` whose reads sit at several offsets of `i` | `x[1:] - x[:-1]` (`numpy.diff`) for a difference of offsets 0 and 1, else the expression over shifted [slices](#slices) (`numpy.convolve`) |
| `REDUCE` | `acc += e`, `*=`, `\|=`, `^=`, `&=`; `sum`, `min`, `max`, `any`, `all` of a comprehension; `len` of a filtered one; `if c: acc += ...` | `np.sum`, `np.dot` for a sum of products, `np.prod`, `np.bitwise_or.reduce`, ...; `np.count_nonzero(mask)`; `np.sum(e[mask])` |
| `SCAN` | `acc += e; out.append(acc)` (or `*=`, or `out[i] = acc`); `out[i] = out[i - 1] + e` | `np.cumsum`, `np.cumprod`, seeded with the accumulator or `out[lo - 1]` |
| `SELECT` | `if c: out.append(v)` or `.append(i)`; a filtered comprehension | `e[mask]` (`numpy.compress`); `np.flatnonzero(mask)`, shifted by a range's start |
| `ARGEXT` | `if x > best: best = x` (any of `>`, `>=`, `<`, `<=`, either side), optionally `pos = i` | `pos = int(np.argmax(e))` or `argmin` |
| `OUTER` | a perfect nest of `for` loops ([the broadcast rewrite](#nested-loops-the-broadcast-rewrite)); or an outer loop around one inner `MAP`, `REDUCE` or `STENCIL` loop and plain statements | the broadcast expression; or a hint to broadcast the outer index (`numpy.einsum`) |
| `GROW` | `x = np.append(x, ...)` (or `concatenate`, `vstack`, `hstack`) in a loop over an array or a `range`, or a `while`, when nothing else in the loop reads `x` | collect the pieces in a list, `np.concatenate` once |
| `DEMOTE` | builtin `sum`, `max`, `min`, `any`, `all`, `sorted` of an array | `A.sum()`, ..., `np.sort(A)` |
| `MAPCALL` (likely) | a comprehension over an array whose element goes through a call that does not translate, with a cast of the element among its arguments | a Python call per element: give the callee an array-valued form |
| `TOLIST` (likely) | `[int(v) for v in A]` (or `float`, `complex`, `bool`) into a list | `A.astype(int).tolist()` |

A comprehension needs one, non-async generator. A loop whose element or index never
reaches the body (it only repeats) is not a match.

## Tiers

`vectorize-confidence = "proved"`, the default, reports every idiom but `MAPCALL` and
`TOLIST`. `"likely"` (or `--likely`) adds those two, which are structure-only: whether
the callee can take an array, or whether a list is needed, is not proved. Use the
`likely` tier to look, not to gate.

## Size

A loop must be probably slow:
- a `range` over literal bounds shorter than `vectorize-min-trip` (64) is skipped;
- so is a loop over a name assigned `np.array` or `np.asarray` of a literal list shorter
  than that, or `np.zeros`, `np.ones`, `np.empty` or `np.arange` of a literal size below
  it;
- a nest whose literal bounds multiply to less than it is skipped;
- an array of unknown length counts as large.

## Nested loops: the broadcast rewrite

A perfect nest of `for` loops is rewritten inside-out, after Liu, Liu and Wang,
"Vectorizer" (arXiv 2609.08088): each loop variable becomes an axis, an array indexed by
a loop variable is sliced to that axis and expanded with `None` axes so it broadcasts,
and the body becomes one array expression. Each loop iterates `range(n)`, `range(lo, n)`
or an array. Two shapes are rewritten, to any depth:

- `for i..: for j..: out[i, j] = e` (or `out[i][j]`), the store indexed by exactly the
  loop variables in order, becomes `out[:n, :m] = e` over (i, j);
- `for k..: acc = c; for n..: acc += e; out.append(acc)` (or `*=`, or `out[k] = acc`)
  becomes `np.sum(..., axis=-1)` (or `np.prod`), with the seed `c` added (or multiplied)
  back when it is not 0 (or 1). `append` is matched under one outer loop only, and
  becomes `out.extend(...)`.

Refused, so the nest stays silent: bounds that name another loop variable or a written
name (triangular nests), subscripts using two loop variables at once (`x[i + j]`), axes
used out of order (a transpose), an element variable used as an index, and any call the
translation refuses. The rewrite builds one intermediate array with an element per
iteration of the whole nest; the finding states its shape
(`# builds an array of shape (len(a), len(b))`) so a large nest can be chunked by hand.

## Output and allowlist

```
src/m.py:10 lp STENCIL: `for i in range(len(x) - 1): out.append(x[i + 1] - x[i])` -> `out.extend(x[1:] - x[:-1])` (numpy.diff)
```

Each finding is `path:line qualname IDIOM: \`source\` -> \`numpy form\` (numpy.target)`,
and its key is `path:qualname -> numpy:target`. Findings are de-duplicated by key, so a
function has one entry per numpy callable, whatever the line:

```toml
[tool.pysayme.allow]
"src/dsp/oracle.py:magnitude -> numpy:abs" = "reference the fast path is tested against"
```

Vectorize keys go through the same gate as duplicate keys: an entry without a reason and
a stale entry fail. A run judges the whole allowlist
against what it found, so a `-> numpy:` entry is stale in a run with `vectorize` off,
and a duplicate entry is stale in `pysayme vectorize`, which finds vectorize keys only.
With both kinds of entry, gate with `vectorize = true` (or `check --vectorize`).

## Settings

| Key | Default | Meaning |
|---|---|---|
| `vectorize` | `false` | `check` and the pytest gate item also report vectorize findings |
| `vectorize-min-trip` | `64` | smallest literal loop length, array literal or nest product considered; `advise` uses it too |
| `vectorize-confidence` | `"proved"` | `"likely"` adds `MAPCALL` and `TOLIST` |
| `vectorize-exclude` | the test globs above | files `vectorize` and `advise` skip |
| `array-libs` | `["numpy", "scipy"]` | top-level modules whose calls make arrays, and one of which a file must import to be scanned |

| Command | Flags |
|---|---|
| `pysayme vectorize` | `--likely`, `--min-trip N`, `--all` (print allowlisted findings too), `--config` and roots (`--dist`, `--jobs` and `--no-introspect` are accepted and ignored) |
| `pysayme check` | `--vectorize` |
| `pytest` | `--pysayme-vectorize` |

`pysayme vectorize` exits 0 when nothing is new and no allowlist entry has a problem,
else 1.

## Not built

- Dynamic confirmation: running the rewrite against the loop to check equal output and
  measure the speed-up.
- Broadcast rewrites for triangular nests and masks.
- Bit packing (`v = (v << 1) | b` to `np.packbits`), and linear recurrences to
  `scipy.signal.lfilter` (`advise` names `lfilter` as a `JIT` option).
- `ARGEXT` as `max(range(n), key=...)` or a first-hit loop with `break`.
- Provenance from docstrings, or from project callees' returns; a call to another
  project function (other than an inlined one-expression helper) is opaque.
- `from numpy import *`, and array namespaces taken at run time (`xp = ...namespace(x)`).
- Suggestions for other array libraries: every numpy form is numpy's.
- A score threshold: a match above `vectorize-min-trip` is reported whatever its body.

## `advise`: where to concentrate manual refactoring

`vectorize` reports only what numpy provably replaces. `advise` ranks, most valuable
first, every loop where a manual change pays, and says which change. It never fails.

It uses the same scopes, skips (`vectorize-exclude`, compiled functions) and provenance
as `vectorize`, but reads every file, whether or not it imports an `array-libs` module.
A loop whose literal or estimated trip count is below `vectorize-min-trip` is not
advised. The outermost advised loop carries the advice; loops inside it are not reported
separately.

| Kind | Evidence | Suggested change |
|---|---|---|
| `VECTORIZE` | a proved `vectorize` finding on the loop | the numpy form shown |
| `JIT` | a carried name (read before it is written, or accumulated with a non-commutative operator, or read too), over a body of arithmetic, subscripts, `math`, `cmath`, numpy and cheap builtin calls | numba `@njit`, or `scipy.signal.lfilter` if linear |
| `SERIAL` | a carried name, any other body, static cost at least 50 000 | restructure: blocking, a tree reduction, hoisting |
| `PARALLEL` | nothing carried, no shared write (attribute stores, subscripts not indexed by the loop variable, mutating another collection), no `break`, `return`, `yield` or `await`, per-iteration weight at least 60 and cost at least 5 000 | a process pool |
| `CONCURRENT` | as `PARALLEL`, with I/O in the body (`open`, `print`, `time.sleep`, `requests`, `subprocess`, `socket`, `read_text`, `execute`, ...) | threads or asyncio |
| `MEMBERSHIP` | `x in L`, `L.index`, `L.count`, `L.remove` on a list or tuple inside a loop | a set or dict built once |
| `PAIRWISE` | a loop over the same collection as an enclosing one (`range(len(X))` and `range(i + 1, len(X))` count as `X`) | broadcasting, sort and sweep, a hash join, `scipy.spatial` |
| `LIST_HEAD` | `pop(0)` or `insert(0, ...)` in a loop | `collections.deque` |
| `STRCAT` | `s += ...` on a name assigned a string, in a loop | `"".join` |
| `REPEATED` | `L.sort()`, or `sorted`, `max`, `min`, `sum` of a name the loop does not store | compute it once, outside the loop |
| `GIL_THREADS` | a thread pool (`ThreadPoolExecutor`, `ThreadPool`, `multiprocessing.dummy`, `threading.Thread(target=)`, joblib `prefer="threads"`) runs a function of the same module that loops in Python and calls nothing known to release the GIL | a process pool, or the body in numpy or numba `@njit(nogil=True)` |
| `NOGIL_MISSING` | a numba `@njit` or `@jit(nopython=True)` function without `nogil=True` is submitted to a thread pool | add `nogil=True` |

`PARALLEL` and `CONCURRENT` say when the project already uses `concurrent.futures`,
`multiprocessing`, `joblib`, `numba`, `ThreadPool` or `asyncio`.

### GIL advice

Threads run Python bytecode one at a time; only code that releases the GIL runs in
parallel. `GIL_THREADS` and `NOGIL_MISSING` sit on the pool submission, name the submitted
function and the line the pool is made on, and score the function's static cost times the
number of tasks. Calls into numpy, scipy, the `array-libs`, `hashlib`, `zlib`, `bz2`,
`lzma`, sockets, subprocesses, file I/O, `time.sleep` and numba `nogil=True` functions
release the GIL; any such call in the submitted function, or in the module functions and
`self` methods it calls, silences `GIL_THREADS`. Every other callee is assumed to hold the
GIL. Only callables of the same module are followed: an imported function, or a pool made
in another function, is not seen. Under `--profile` both kinds score on cumulative time.

### Score

Cost is a static proxy:
- trip count: a literal list, tuple or set's length, a literal `range`'s, 1 000 for an
  array, 100 for anything else and for a `while`;
- weight per node: 1 per operator, subscript or attribute; 3 for a cheap builtin or
  `math` call; 30 for an `array-libs` call; 15 for another method (25 for an I/O one);
  40 for a project function without a loop, 150 for one with one; 200 for I/O; 40 for
  any other call;
- a loop costs its trip count times its head and body; nested loops multiply, and a
  comprehension costs its element times its iterable's trip count.

The algorithmic kinds cost the enclosing loops' trip counts times 100. Each kind has a
gain: how much of the cost a refactor could remove (`VECTORIZE` 3, `JIT` 2, `SERIAL` 0.3,
`PARALLEL`, `CONCURRENT`, `GIL_THREADS` and `NOGIL_MISSING` 1, `MEMBERSHIP` and
`PAIRWISE` 4, `LIST_HEAD` and `REPEATED` 2, `STRCAT` 1). The score is
`10 * log10(1 + cost * gain / 1000)`: 10 is about a thousand operations of wasted work,
and every 10 more is a factor of ten.

Limits the output states or the numbers carry: independence assumes callees are pure (a
callee that writes a global or a file is invisible); "unknown means 100" overstates
short lists; and a project that already parallelizes at a higher level sees advice there
that it has taken. The ranking says where to look first; a profiler confirms it.

### `advise --profile`: measured time instead of a guess

```
python -m cProfile -o out.prof -m pytest tests/test_hot_path.py
pysayme advise --profile out.prof
```

A pstats file records time per function. `advise` matches each function by file (equal, or
a path ending in it), name, and a definition line between its first decorator and its
`def`; the module body is matched as `<module>` at line 1. The function's time is shared
among its advised loops by their static cost, and the score is `10 * log10(1 + seconds *
share * 1e6 * gain / 1000)`. Which time depends on the kind: `PARALLEL`, `CONCURRENT`,
`SERIAL`, `GIL_THREADS` and `NOGIL_MISSING` advice uses cumulative time, since running
iterations side by side also saves the callees' time. Every other kind removes only
interpreter overhead and leaves the callees as slow as before, so it uses the function's
own time, and its note says which. Functions the profile never saw run are dropped;
`--include-unprofiled` lists them at score 0. Per-loop times need a line profiler; Scalene
output is not read. An unreadable profile exits 2.

### Flags

| Flag | Default | Meaning |
|---|---|---|
| `--top N` | `20` | items shown; 0 for all |
| `--min-score S` | `10.0` | score floor |
| `--kind K ...` | all | only these kinds, e.g. `PARALLEL JIT` |
| `--profile PATH` | | rank by a cProfile pstats file's measured time |
| `--include-unprofiled` | off | with `--profile`, also list functions it never saw run |
| `--min-trip N` | `vectorize-min-trip` | smallest trip count considered |

`--config` and roots apply too; `--dist`, `--jobs` and `--no-introspect` are accepted and
ignored.
