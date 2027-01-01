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

The numpy form printed gives what the loop gives on every input the loop runs on, or
the loop stays silent. [Equivalence](#equivalence) says how far that holds and lists
the cases where it does not.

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
- NumPy findings require an import from `array-libs`. A pandas import
  also enables the `GROW` check for repeated `pandas.concat` calls.
  The standalone command also counts unmatched `for` loops over unannotated
  parameters, including direct iteration, slices, `enumerate`, `zip` and
  `range(len(x))`. The count is informational. Annotate array parameters
  with `numpy.ndarray` to let the matcher check those loops.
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
- a parameter annotated `ndarray` or `NDArray[...]`, with or without `| None`, string
  annotations included (`list[np.ndarray]` is not one, nor is `ArrayLike`, which a
  list satisfies: `x = np.asarray(x)` makes it one);
- a call whose resolved name starts with a module in `array-libs` (import aliases
  followed), unless it is a scalar-returning name (`sum`, `mean`, `argmax`, `dot`,
  `norm`, a dtype constructor, ...);
- a method of an array, unless it reduces (`sum`, `max`, `item`, `tolist`, `nonzero`, ...);
- arithmetic or a comparison with an array operand; a unary operator but `not`;
- slicing or masking an array; `.T`, `.real`, `.imag`;
- a conditional expression whose branches agree.

Indexing an array with anything but a slice or mask gives `elem`, as does indexing a
`listed`. A name assigned more than once keeps a kind only when every assignment agrees.
[Provenance](../../src/pysayme/provenance.py) processes strongly connected groups
in dependency order. Within a cycle, each new kind triggers reconsideration of
its users. A conflicting kind becomes permanently unknown for that group.
A name with no kind never produces a
finding. A `listed` name is a list, so the numpy form reads it through `np.asarray`
(`xs * 2` would repeat the list).

## Legality and translation

A loop is matched only if its body translates, piece by piece, into numpy. Anything
that does not translate makes the loop opaque, and it stays silent.

What iterates:
- `for v in A`, `for v in A.tolist()`, `enumerate(A)` unpacked to `(i, v)` (not
  `enumerate(A, 1)` or `start=`), [`zip(A, B, ...)`](#zip) with at least one array and
  every operand array-like;
- `range(n)` or `range(lo, n)` with a literal `lo` and `n` a length of an array:
  `len(A)`, `A.size`, `A.shape[0]`, a name assigned one, or one of those minus a literal.
  A name holds a length only while it must equal it: the name is assigned once, and
  the array is a name bound once (a parameter nothing rebinds, or one assignment
  outside every loop) that nothing calls `.resize` on.

What a body expression may hold:
- constants, the element variables, loop-invariant names (not written in the loop, not
  arrays), and `math`, `cmath` or `numpy` constants (`pi`, `e`, `tau`, `inf`, `nan`);
- the index as a value, which becomes `np.arange` over the bounding array's length;
- `A[i]`, `A[i + k]`, `A[i - k]` with a literal `k`, which become
  [slices](#slices); `A[c]` with a loop-invariant `c`;
- arithmetic, bitwise and unary operators, and one comparison; `and` and `or` of
  comparisons, `not` and `bool(...)` (to `&` and `|`: of other values they return an
  operand, not a bool, and stay opaque); `not` (to `np.logical_not`); `x if c else y`
  (to `np.where`); `.real`, `.imag`;
- a test (`if c:`, a comprehension's `if c`) that is not a comparison becomes
  `c != 0`, an element's truth; it must vary with the element;
- calls to: a `math` or `cmath` function with a numpy ufunc (`hypot`, `atan2` to
  `arctan2`, `fabs` to `abs`, `pow` to `float_power`, `phase` to `angle`, ...), with as
  many arguments as the function takes; a numpy ufunc; `abs`; `min` and `max` of two;
  `pow`; `int`, `float`, `complex`, `bool` of an element (to `.astype`); a module-level,
  undecorated function whose body is one `return` expression and takes no defaults,
  `*args`, `**kwargs` or keyword-only arguments, inlined up to three levels deep.

`math` makes each argument a float and `cmath` a complex before it computes, where a
ufunc keeps an `int8`'s or `float32`'s precision and leaves the real line only for
complex input. The numpy form casts the same way: `np.sin(np.asarray(x, float))`,
`np.sqrt(np.asarray(x, complex))`, and `.astype(int)` after `floor`, `ceil` and
`trunc`. `max(a, b)` keeps `a` unless `b` beats it, which a NaN never does, so it is
`np.where(b > a, b, a)` and not `np.maximum`, which returns the NaN.

Keyword arguments, starred arguments, any other call, any other subscript, and reading a
name the loop writes are opaque. A `for` with an `else` is opaque. Since a match needs
the body to be one of the shapes below, `break`, `continue`, `return`, `try`, `with`,
I/O and stores to anything but the output are excluded too.

## Zip

`zip` stops with its shortest operand, and the numpy form reads exactly the elements
the loop pairs:

- different arrays are each cut to the others' lengths: `zip(x, y)` reads
  `x[:len(y)]` and `y[:len(x)]`; of three, `x[:min(len(y), len(z))]`;
- operands cut from one array (`A`, `A[k:]`, `A[:-h]`, `A[k:-h]` with literal bounds)
  bound the loop together, so `zip(x, x[1:])` reads `x[:-1]` and `x[1:]`, with no
  length taken;
- a slice of another array shifts the cut: `zip(x, y[1:])` reads
  `x[:max(len(y) - 1, 0)]` and `y[1:len(x) + 1]`;
- `zip(..., strict=True)` raises unless its operands are equally long, so every input
  the loop runs on has them equal and nothing is cut: `x * y`. Where the loop raises,
  after it has run its body on the common prefix, the numpy form raises too unless
  numpy broadcasts the lengths (one of them is 1); nothing is claimed there.

Any other keyword, or a `strict` that is not a literal, is opaque.

## Slices

A read `B[i + k]` under `for i in range(lo, len(A) - h)` touches `B[lo + k]` up to, not
including, `B[len(A) - h + k]`, and the slice printed is exactly those elements:

- Of the bounding array `A` itself the stop is counted from the end: `A[1:]`, `A[:-1]`,
  `A` when it is all of it.
- Any other array gets the absolute stop, since nothing says where it ends:
  `B[:len(A)]`, `B[1:len(A) + 1]`. A stop below a length is clamped,
  `B[:max(len(A) - 1, 0)]`, because a negative stop would count from the end of `B`
  where the loop's range is empty. A nest's bound is clamped unless it is a length
  (`len(A)`, `A.size`, `A.shape[k]`, a name assigned one once) or one plus a literal:
  `range(n)` with `n` below zero is empty, so its slice is `out[:max(n, 0)]`.
- `out[i] = e` assigns the same slice of `out` (`out[1:len(A)] = ...`), so elements the
  loop never writes keep their values; `out.append(e)` becomes `out.extend(...)`, so
  what the list already held stays.

Refused, so the loop stays silent: a read that starts below zero (`A[i - 1]` from
`range(len(A))` wraps to the last element), a read of the bounding array past its end,
a nest whose start is not a literal or a length (below zero it indexes from the end),
an index that is itself an array, and a read of the stored array behind the index or
at a fixed position (`out[i] = out[i - 2] + 1`, `out[i] = out[i] + out[0]`), which
sees what an earlier iteration stored.

## Stores

`out[i] = e` is rewritten only when a slice assignment does the same thing and no
store can change a later read:

- `out` is an array, or a list by every assignment in the scope (`[]`, `[0] * n`,
  `list(...)`, a comprehension). A dict takes `out[i]` too, and no slice.
- `out` does not overlap the arrays read. That holds when `out` is made in the scope
  by every assignment (`np.zeros`, `ones`, `empty`, `full`, their `_like` forms,
  `arange`, `linspace`, `np.array` or `np.copy` without `copy=`, `.copy()`, arithmetic,
  a list), or when `out` is a parameter and each array read is a parameter or made
  in the scope. A local that may be a view (`out = x`, `x[1:]`, `np.asarray(x)`,
  `x.reshape(-1)`) is refused. Two parameters are their caller's to keep apart.
- A nest reads its own output only at the indices it stores (`m[i, j] = m[i, j] * 2`).

## After the loop

A rewrite leaves behind what the loop does, or is not printed:

- An accumulator keeps its final value: a `REDUCE` and an `ARGEXT` assign it, and a
  `SCAN` adds `; acc += np.sum(e)` (or `acc *= np.prod(e)`) unless nothing can read
  `acc` afterwards. Over no elements that leaves `acc` as it was.
- The loop's variables (`i`, `v`, a nest's accumulator) are not assigned by any
  rewrite, so a loop whose variable is read afterwards is silent.

A name is read afterwards when a statement that can run after the loop reads it before
one assigns it: the rest of the block, the blocks around it, the next pass of an
enclosing loop, a nested function or lambda, a `global` or `nonlocal` name. A
comprehension's own variable is not the loop's. At module level an accumulator is
always kept, since an importer may read it; a module's loop variable is followed in
the module only.

## Idioms

| Idiom | Shape | Numpy form, as the finding shows it |
|---|---|---|
| `MAP` | `out.append(e)` or `out[i] = e`, one statement; `[e for v in A]`, bare or in `np.array`, `np.asarray`, `list`, `tuple`, `sorted` | the translated `e` |
| `STENCIL` | a `MAP` whose reads sit at several offsets of `i` | `x[1:] - x[:-1]` (`numpy.diff`) for a difference of offsets 0 and 1, else the expression over shifted [slices](#slices) (`numpy.convolve`) |
| `REDUCE` | `acc += e`, `*=`, `\|=`, `^=`, `&=`; `sum`, `min`, `max`, `any`, `all` of a comprehension; `len` of a filtered one; `if c: acc += ...` | `np.sum`, [`np.dot` or `np.sum(a * b)`](#sums-of-products) for a sum of a product of two arrays, `np.prod`, `np.bitwise_or.reduce`, ...; `if len(e): acc &= np.bitwise_and.reduce(e)`; `np.count_nonzero(mask)`, times the value added when it is not 1; `np.sum(e[mask])` |
| `SCAN` | `acc += e; out.append(acc)` (or `*=`, or `out[i] = acc`), `e` not reading `acc`; `out[i] = out[i - 1] + e` | `np.cumsum`, `np.cumprod`, seeded with the accumulator or the slice `out[lo - 1:lo]`, then [the accumulator's total](#after-the-loop) |
| `SELECT` | `if c: out.append(e)` or `.append(i)`, `e` varying with the element; a filtered comprehension | `e[mask]` (`numpy.compress`); `np.flatnonzero(mask)`, shifted by a range's start |
| `ARGEXT` | `if x > best: best = x` (any of `>`, `>=`, `<`, `<=`, either side), optionally `pos = i` | `if np.any(e > best): pos = int(np.nanargmax(e)); best = np.nanmax(e)` (`nanargmin`, `nanmin`): no update when nothing beats `best`, NaNs skipped, the first of equal extremes under `>` or `<` and the last under `>=` or `<=` |
| `OUTER` | a perfect nest of `for` loops ([the broadcast rewrite](#nested-loops-the-broadcast-rewrite)); or an outer loop around one inner `MAP`, `REDUCE` or `STENCIL` loop and plain statements | the broadcast expression; or a hint to broadcast the outer index (`numpy.einsum`) |
| `GROW` | `x = pd.concat([x, row])` in a loop when nothing else reads the intermediate frame | accumulate the pieces in order, then call `pd.concat` once and check dtypes and indexes |
| `GROW` | `x = np.append(x, ...)` (or `concatenate`, `vstack`, `hstack`) in a loop over an array or a `range`, or a `while`, when nothing else in the loop reads `x` | collect the pieces in a list, `np.concatenate` once |
| `DEMOTE` | builtin `sum`, `max`, `min`, `any`, `all`, `sorted` of an array | `A.sum()`, ..., `np.sort(A)` |
| `MAPCALL` (likely) | a comprehension over an array whose element goes through a call that does not translate, with a cast of the element among its arguments | a Python call per element: give the callee an array-valued form |
| `TOLIST` (likely) | `[int(v) for v in A]` (or `float`, `complex`, `bool`) into a list | `A.astype(int).tolist()` |

A comprehension needs one, non-async generator. A loop whose element or index never
reaches the body (it only repeats) is not a match.

## Sums of products

`acc += a[i] * b[i]` and `sum(v * w for v, w in zip(a, b))` are a dot product, and
their finding's key is `numpy:dot` whichever form is printed. Of two bool arrays
`np.dot` is whether any product holds, where the loop counts them, so the form is
`np.sum(a * b)` unless an operand is proved to hold no bool, and then `np.dot(a, b)`.
An operand holds no bool when it is:

- a literal number, or a true division;
- a parameter nothing rebinds, annotated with a numpy number type: `NDArray[np.float64]`,
  `np.ndarray[S, np.dtype[np.int32]]`, an abstract one (`np.integer`, `np.floating`,
  `np.number`, ...), with or without `| None`. A union of element types, `np.bool_`,
  `np.generic`, `Any` and a bare `np.ndarray` prove nothing;
- a name every binding of which assigns one of these, computed by a worklist after
  array kinds settle;
- `.astype(T)`, or `np.asarray`, `np.array`, `np.zeros`, `np.ones` or `np.empty` given
  a dtype `T`, for `T` one of `int`, `float`, `complex`, a numpy number type or its name
  as a string; `np.zeros`, `np.ones` and `np.empty` of a shape alone; `np.arange`
  without a dtype;
- arithmetic with such an operand and an array or element, or between two of them; its
  slice, element, `.real`, `.imag` or `.T`; `np.asarray` or a `math` function's ufunc
  of one (`np.sqrt(np.asarray(x, float))`).

Anything else may hold bools: a name of unknown dtype, a comparison, `not`, `bool(...)`,
a scalar parameter (`True` is an `int`), any other call.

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
name (triangular nests), a start that is not a literal or a length, subscripts using
two loop variables at once (`x[i + j]`), axes used out of order (a transpose), an
element variable used as an index, an output that is not an array or that the body
reads elsewhere than where it stores, a sum along an axis the value does not vary
along (broadcasting would count it once), an `append` of a value that does not vary
along the outer axis, a loop variable or the accumulator read after the nest, and any
call the translation refuses. The rewrite builds one intermediate array with an element per
iteration of the whole nest; the finding states its shape
(`# builds an array of shape (len(a), len(b))`) so a large nest can be chunked by hand.

## Equivalence

`tests/test_vectorize_equivalence.py` runs every form beside its loop over empty,
one-element and longer arrays, arrays of unequal length and each numeric dtype;
`tests/test_vectorize_rewrites.py` and `tests/test_vectorize_windows.py` cover
outputs that are inputs, lists, index windows and nests. A loop that raises on an input
does not run on it, and nothing is claimed there. `tools/vectorize_forms.py --apply
FILE` prints a module with each loop replaced by its numpy form, to run against the
original.

Values are equal up to floating-point rounding: `np.sum` and `np.dot` add in another
order than the loop. A list the loop builds may come back as an array, which the
finding says (`# .tolist() if a list is needed`).

Where a rewrite is known to differ, and still printed because numpy cannot say what
the loop says without the dtype or the caller:

| Case | The loop | The numpy form |
|---|---|---|
| integer width | a Python int (an accumulator's seed, the index, an element of `tolist()`) takes the element's width, or has none | reductions widen to 64 bits (`np.sum(a * b)` of `int8` arrays, where the loop's sum wraps at 8), `np.arange` is 64 bits wide, and 64 bits wrap |
| `min`, `max`, `sorted` of an array or comprehension holding a NaN | depends on where the NaN is | the NaN |
| a recurrence into a narrower output (`out[i] = out[i - 1] + x[i]`, `out` of ints, `x` of floats) | narrows every sum before the next | narrows the running sum once |
| elements of mixed type (`max(v, 1)` of a bool array) | each keeps its own type | one dtype |
| an operator the dtype lacks (`-` on bool) on an empty array, or in the branch of `x if c else y` no element takes | never applied | applied to the whole array, and raises |
| a stored parameter that overlaps a read parameter | later reads see the stores | reads before it stores |
| a name of no kind that holds an array (`[v * w for v in x]`, `w` unannotated) | one array per element | broadcast |
| arrays of two or more dimensions | iterates rows | reduces every element |

## Output and allowlist

```
src/m.py:10 lp STENCIL: `for i in range(len(x) - 1): out.append(x[i + 1] - x[i])` -> `out.extend(x[1:] - x[:-1])` (numpy.diff)
```

Each finding names its source, suggested rewrite and target. The allowlist
key is `path:qualname -> numpy:target` or `path:qualname -> pandas:concat`.
Findings are deduplicated by key, with one entry per target per function.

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
| `array-libs` | `["numpy", "scipy"]` | top-level modules whose calls make arrays and enable the NumPy checks |

| Command | Flags |
|---|---|
| `pysayme vectorize` | `--likely`, `--min-trip N`, `--all` (print allowlisted findings too), `--config` and roots (`--dist`, `--jobs` and `--no-introspect` are accepted and ignored) |
| `pysayme check` | `--vectorize` |
| `pytest` | `--pysayme-vectorize` |

`pysayme vectorize` exits 0 when nothing is new and no allowlist entry has a problem,
else 1.

## Not built

- Dynamic confirmation in a project: running the rewrite against the loop on the
  project's own inputs to check equal output and measure the speed-up.
- A proof that two arrays are equally long (one made as `np.zeros(len(a))`), which
  would spare `zip` its cuts.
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
| `MEMBERSHIP` | `x in L`, `L.index`, `L.count`, `L.remove` on a list or tuple inside a loop, comprehension or generator expression. Membership tests include fields such as `q in self.ids` when annotations or assignments identify the sequence | a set or dict built once |
| `PAIRWISE` | a loop over the same collection as an enclosing one (`range(len(X))` and `range(i + 1, len(X))` count as `X`) | broadcasting, sort and sweep, a hash join, `scipy.spatial` |
| `LIST_HEAD` | `pop(0)` or `insert(0, ...)` in a loop | `collections.deque` |
| `STRCAT` | `s += ...` on a name assigned a string, in a loop | `"".join` |
| `ARRAY_RESCAN` | full-array sums or nonzero counts inside a loop over the same input or a rectangular mask | for a fixed image, compute rectangle sums from four corners of a summed-area table |
| `MORPHOLOGY` | OpenCV dilation or erosion with an ellipse, diamond, cross or scikit-image disk | combine horizontal runs for each kernel row, preserving the anchor and border rules |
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

Without `--profile`, `advise` ranks code by static estimates. A loop formatting a
small dictionary can score highly when the size is unknown. The CLI identifies
the ranking method on stderr and writes ranked findings to stdout.
Static results put paths matching `test-paths` (including scripts and tools
under nested projects) after application code. By default each kind gets at
most half the requested results, rounded up. This limit is off for
`--top 0`, a single selected kind, or measured rankings. Set `--per-kind`
to override it.

Cost is a static proxy:
- trip count: a literal list, tuple, set or dictionary's length, a literal `range`'s, 1 000 for an
  array, 100 for anything else and for a `while`;
- weight per node: 1 per operator, subscript or attribute; 3 for a cheap builtin or
  `math` call; 30 for an `array-libs` call; 15 for another method (25 for an I/O one);
  40 for a project function without a loop, 150 for one with one; 200 for I/O; 40 for
  any other call;
- a loop costs its trip count times its head and body; nested loops multiply, and a
  comprehension costs its element times its iterable's trip count.

`ARRAY_RESCAN` charges one array pass per iteration. `MORPHOLOGY`
multiplies that by the footprint's bounding area, or the number of active
pixels for a cross. The kernel must meet `--min-trip` in those units.
Variable dimensions require a measured call. When several direct calls
match the same profile edge, one finding names the lines sharing its
total time. A shared count cannot establish the loop's trip count.
Check that the base image is stable and that the proposed rectangle
arithmetic preserves the required precision.

The other algorithmic kinds cost the enclosing loops' trip counts times 100,
except that `MEMBERSHIP` uses the initial length of a nonempty list literal.
With unknown length it charges one comparison per lookup. Each kind has a
gain: how much of the cost a refactor could remove (`VECTORIZE` 3, `JIT` 2, `SERIAL` 0.3,
`PARALLEL`, `CONCURRENT`, `GIL_THREADS` and `NOGIL_MISSING` 1, `MEMBERSHIP` and
`PAIRWISE` 4, `LIST_HEAD` and `REPEATED` 2, `STRCAT` 1). The score is
`10 * log10(1 + cost * gain / 1000)`: 10 is about a thousand operations of wasted work,
and every 10 more is a factor of ten.

Limits the output states or the numbers carry: independence assumes callees are pure (a
callee that writes a global or a file is invisible); "unknown means 100" overstates
short lists; and a project that already parallelizes at a higher level sees advice there
that it has taken. The ranking says where to look first; a profiler confirms it.

### `advise --profile` with measured function times

```
python -m cProfile -o out.prof -m pytest tests/test_hot_path.py
pysayme advise --profile out.prof
```

Repeat `--profile` to combine runs from several projects. Times, call counts
and caller edges are summed for matching definitions. Include all project
roots in the scan and use distinct source paths for each project.

Workload coverage on stderr shows how many scanned project functions the
combined profiles observed. It lists missing functions by source span, largest
first, even when they have no refactoring findings. `--top` limits this
list separately from the ranked advice. Use `--top 0` to see all omissions.
The count excludes module bodies, compiled definitions and files added by
`--include-dependency`. A long function may be worth profiling even when
its cost is unknown.

Use `--entry-point src/app.py:main` or a unique qualified name such as
`--entry-point Pipeline.run` to mark findings with no observed call path
from these functions. Repeat the flag to include several starting points.
The traversal follows the combined profile through dependencies too.
An absent path may reflect incomplete test coverage. A path in the combined
graph can join edges recorded on different runs. Missing and ambiguous
entry points are reported as errors.

For a root outside the config directory, use the same checkout that produced
the profile. PySayMe matches its absolute source filenames and displays paths
relative to the config directory.

A pstats file records time per function. `advise` matches each function by file (equal, or
a path ending in it), name, and a definition line between its first decorator and its
`def`; the module body is matched as `<module>` at line 1. For loop advice the time is shared
among its advised loops by their static cost, and the score is `10 * log10(1 + seconds *
share * 1e6 * gain / 1000)`. Which time depends on the kind: `PARALLEL`, `CONCURRENT`,
`SERIAL`, `GIL_THREADS` and `NOGIL_MISSING` advice uses cumulative time, since running
iterations side by side also saves the callees' time. Other loop advice removes only
interpreter overhead and leaves the callees as slow as before, so it uses the function's
own time, and its note says which. Functions the profile never saw run are dropped;
`--include-unprofiled` lists them at score 0. Per-loop times need a line profiler; Scalene
output is not read. An unreadable profile exits 2.

When a direct call runs once on every iteration of an unconditional outer
loop, PySayMe divides its caller-specific count by the enclosing function's
invocation count. This gives mean iterations per call. Short measured loops
below `--min-trip` skip pool advice. For a single invocation, a call in the
loop body also establishes that execution passed an earlier guard. Calls
inside nested loops cannot establish the outer count. If both loops have
independent counts and the inner loop runs on every outer pass, the ratio
gives mean inner iterations per outer iteration. Calls in a `with` body
also count on normal paths. A plain nested function
definition binds its name without executing its body in the loop. Ambiguous sites,
conditional calls and conflicting counts keep the static estimate.
When a parallel loop has a direct call observed once per iteration,
the report gives the mean time for the costliest such call. Compare
batched independent calls with serial execution and include process
startup and data transfer in the comparison.

Measured reports start with **Where the time goes**. This lists up to
five functions by self time plus direct built-in and extension work and
calls outside the scan. The largest component appears beside each total.
Including a dependency moves its time to the scanned functions that
perform the work. The largest call into an included dependency also
appears with its inclusive time, even if many helpers share the work.
Built-in and unscanned Python calls use
inclusive times, so callbacks can overlap other rows.
Use this list to locate costs even when there is no matching refactoring.
A smaller `--top` also limits this list, and `--kind` hides it.

A function can also get advice without any loop. These scores use the
measured seconds directly, with unit gain and no loop weighting.

- `DEPENDENCY` identifies a package or external file taking more than half
  the function's cumulative time in direct calls. Rerun with the suggested
  `--include-dependency PATH` to analyze the profiled Python files there
  alongside your project, including those in a Git-ignored environment.
  Relative profile paths use the config directory. Including a dependency
  preserves masked-array and sliced-result findings in its callers.
  NumPy and Numba are excluded from automatic inclusion suggestions.
- `CALL_COST` identifies functions spending more than half their cumulative
  time in direct built-ins, extensions or NumPy calls. When costs are split
  across libraries and no single dependency dominates, the majority check
  combines external calls, including compilation. The report lists up to
  three contributors and excludes compilation from the recurring cost.
- `JIT_COMPILE` separates calls to recognized Numba, JAX and PyTorch
  compiler entry points. A new specialization can trigger another compilation.
  Compare a warmed profile before estimating steady-state savings.
- `THREAD_POOL` identifies executor coordination and waiting. It names
  the submitted callables when PySayMe can resolve the pool in the caller.
  Profile the workers separately to measure their execution time.
- `MASKED_ARRAY` identifies a majority spent in direct NumPy masked-array
  or `nan*` calls. Check NaN handling and masks before sharing a validity mask.
- `SLICED_RESULT` checks a timed result used through a slice or
  multidimensional index. It follows single-use local aliases and one project
  helper through `np.asarray`, `np.asanyarray`, `np.rot90` and arithmetic with
  numeric literals. Reading `.shape` to locate a strip is allowed. An upper
  bound assigned once from `b.shape[1]` leaves the full width in `b[:, :n]`,
  while `n = b.shape[1] // 2` selects a window. A bare integer index can
  select a tuple field, so it is skipped. The minimum cumulative time is 9 ms, the time equivalent
  of the default score floor. By default, the edge must also account for
  about 0.9% of total profile time, calculated from the sum of self times.
  This keeps small slices in long runs from displacing larger findings.
  Lowering `--min-score` relaxes the share requirement. Use `--min-score 0`
  to see every slice meeting the absolute time floor.
  When several sites call the same function, the
  report gives their combined time and the number of cropped sites. Check
  the dimensions and individual costs before changing the computation.

- `REDUCED_RESULT` flags a timed result used only for scalar
  summaries such as minimum and maximum, including bounds found through
  `np.nonzero`, `np.where` or `np.argwhere`. It also recognizes OpenCV
  summaries such as `cv2.boundingRect`, `cv2.countNonZero` and `cv2.minMaxLoc`,
  including inputs passed through `cv2.dilate` or `cv2.erode` positionally
  or by `src=`. It follows one direct
  helper call, including module-level imports from another scanned file
  when the helper resolves uniquely. The same time floors as
  `SLICED_RESULT` apply. A cProfile file records time and call counts.
  It has no array byte counts. Check the actual result size and whether
  the requested summary can be computed without the full transform.

Specific findings rank ahead of `DEPENDENCY`, `ALLOCATION` and `CALL_COST`. Scores
order findings within each of those two groups. An inclusive
allocation entry is hidden when a chain of project calls leads to another
visible finding and each call takes more than half its caller's time.

To see heap traffic next to time, collect Memray facts for the same workload.

```
pysayme churn collect --backend memray --facts heap.jsonl -- tests/test_hot_path.py
pysayme advise --profile out.prof --churn heap.jsonl
```

The join uses project-relative paths and qualified function names. Inclusive
bytes sum all recorded calls and their callees. They measure allocation
volume, so adding caller and callee totals would double count. If Memray
attributes more than half of that volume directly to one dependency file,
the report includes its path and byte total across sites. A match with
no other advice gets an `ALLOCATION` entry ranked by cumulative time.
When site records are available, the entry names the largest allocation
site and its volume, grouped by project line and dependency line.

### Flags

| Flag | Default | Meaning |
|---|---|---|
| `--top N` | `20` | items shown; 0 for all |
| `--per-kind N` | half the static top list | maximum per kind, 0 for unlimited |
| `--min-score S` | `10.0` | score floor |
| `--kind K ...` | all | only these kinds, e.g. `PARALLEL JIT` |
| `--profile PATH` | | rank by cProfile pstats times (repeatable) |
| `--entry-point [PATH:]QUALNAME` | | mark functions outside profiled call paths (repeatable) |
| `--churn PATH` | | attach Memray volume from saved churn facts |
| `--include-dependency PATH` | | scan profiled files in this dependency (repeatable) |
| `--include-unprofiled` | off | with `--profile`, also list functions it never saw run |
| `--min-trip N` | `vectorize-min-trip` | smallest trip count considered |

`--config` and roots apply too; `--dist`, `--jobs` and `--no-introspect` are accepted and
ignored.

## Analysis passes

Each scope owns a pass manager. Provenance, container detection, thread-pool analysis
and vectorization share one breadth-first node sequence. Advice requests proved
findings when it reaches an eligible loop. Its own manager caches statement costs
by AST node so an inner loop can reuse the cost computed for an outer loop.

Use `@analysis` on a method whose result depends only on stable owner state and
hashable positional arguments. Request dependencies by calling other analysis
methods. Treat returned values as read-only. A recursive request for the same
pass and arguments raises an error. Failed requests can be retried. Use a new
owner for a different tree or configuration.

For diagnostics, `owner.passes.stats()` maps each pass name to its execution count
(including failed attempts), cache hits and inclusive nanoseconds. Nested timings
overlap. Results and counters live only as long as their owner.
