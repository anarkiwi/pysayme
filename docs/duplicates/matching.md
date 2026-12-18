# Design

pysayme's own detection is AST-based throughout: `ast`, normalized token hashing, and
set and cosine similarity. It uses no regular expressions.

## Dependency scope

When `dists` and `requirements` are unset, the distributions indexed are the
installed `[project]` dependencies (runtime) and extras (optional). From these
pysayme drops:
- pysayme itself;
- installed distributions that require the project, directly or through other
  installed distributions, outside their extras (`importlib.metadata` requires).
  Such a downstream package owns its copy, and pysayme reports it when run there.
  A runtime dependency is kept even when it also requires the project (a cycle);
- tooling distributions matching a `tool-dists` pattern (default: `pip`,
  `setuptools`, `wheel`, `build`, `twine`, `coverage`, `pytest`, `pytest-*`,
  `black`, `pylint`, `maturin`, `hatch*`), unless they are runtime dependencies.
  Setting `tool-dists` replaces the list.

Names from a `requirements` file lose pysayme, dependents and tooling too. Names
in `dists` lose only pysayme and dependents, and `extra-dists` are always added.
`ignore-dists` and the project's own name are always removed.

Each project file is in one of two scopes:
- **test and tool code**: a path matching a `test-paths` glob (default:
  `tests/*`, `test/*`, `*/tests/*`, `*/test/*`, `test_*.py`, `*/test_*.py`,
  `*_test.py`, `conftest.py`, `*/conftest.py`, `tools/*`, `scripts/*`,
  `benchmarks/*`, `examples/*`, `docs/*`). It is matched against every indexed
  distribution.
- **package code**: any other path. It is matched against the runtime
  dependencies, plus each optional one whose top-level modules package code
  imports (any absolute `import` in any package file, read from the AST).

Scope applies to function, constant and behaviour matches. With `dists` or
`requirements` set, or with no `[project]` dependencies, every file is matched
against every distribution.

## Narrowings and unchecked code

Every way of checking less needs a reason, as an allowlist entry does. `exclude`
and `ignore-dists` take a table, `{"tests/fixtures/*" = "generated"}` or
`{"py65" = "the test oracle, never a dependency"}`. The list form still works, so
that consumers can migrate: each entry in a list, or with an empty reason, is a
notice in `check` output, in the plugin's failure text, and as a `PysaymeWarning`
when the gate passes. `strict-reasons = true` makes these notices failures.
The list form is deprecated, and `strict-reasons` is meant to become the default.

pysayme also lists the `.py` files git tracks (or does not ignore) under the
project that no root covers and no `exclude` names, grouped by the highest
directory holding no checked file (`scripts/ (12 files)`), or by the file itself
when its directory holds checked files (`setup.py (1 file)`). This is a notice too,
unless `strict-roots = true`. The fix is a root, or an `exclude` entry with a
reason.

## Index

Indexing covers every `.py` file of each named installed distribution, except test
directories, `conftest.py` and `__main__.py`. Its `.pyi` stubs are read for
re-exports only. Distributions installed without a file list (editable installs) are
found through their top-level import packages.

Each function body is normalized as follows:
- its docstring is dropped;
- every non-builtin name becomes a single token, `v`;
- attribute names, builtins, AST node types, operators and short literals are kept.

The token stream is cut into 4-token shingles, and each shingle is hashed to 64 bits
(CRC32 token ids mixed with an FNV multiplier, vectorized in numpy). Each function
is stored as a sorted unique `uint64` array.

A function whose body only stores parameters or literals on its first argument
(`self.x = x`), after an optional `super().__init__(...)`, is not indexed: such a
body has nothing to share.

Module-level `NAME = literal` assignments are indexed as constants. Lists and sets
are canonicalized as sorted tuples. Values that carry no information are skipped
(`extract.trivial`):
- `None`, bools, and empty containers (`()`, `[]`, `{}`);
- strings under 4 characters, and strings that spell their own name once case and
  separators are ignored (`UNKNOWN = "unknown"`, `NOT_FOUND = "not-found"`);
- ints of magnitude at most 16, multiples of 1/16 of magnitude at most 16
  (`0.5`, `0.25`, `2.0`), and powers of ten (`1000`, `0.001`, `1e-9`).

A distribution's index is cached in a pickle, together with its runtime exports and
compiled callables (see below). The cache key covers the index parameters, the Python
version, and the size and mtime of every file in the distribution, so upgrading or
editing a dependency re-indexes it.

## Public names

A definition's public name is the import path a user would write. pysayme finds the
modules that export each definition in two ways, and merges them.

**Statically**, each module (and its `.pyi` stub, such as a lazy loader's
`__init__.pyi`) records its module-level imports, including those in `if` and `try`
blocks:
- `from M import name` re-exports `name`;
- `from M import *` binds what `M` exports;
- `__all__` is evaluated from literals, `X.__all__` references, `+`, `+=`,
  `.extend`, `.append`, `list(...)` and `.copy()`. Any other value, such as
  `[s for s in dir() ...]`, makes it unknown.

A module exports its `__all__`, or, when that is absent or unknown, its public bound
names, including those bound by `*` imports. `*` imports and `X.__all__` references
are resolved across modules as a fixed point, so import cycles resolve too. A
re-export counts only when the exporter exports that name.

**At runtime** (`introspect = true`), each public module of a distribution is
imported in a spawned child process. A module is public when no component of its path
is `_private`. For each name the module exports (its `__all__`, else its public
names), pysayme takes `inspect.unwrap(obj)` and finds the definition:
- functions by `__code__.co_filename` and `co_qualname`, so a `__module__` that
  names a re-exporting module does not mislead it;
- classes by their first Python method's code, else `__module__` and `__qualname__`.

The export is recorded when the definition is one of the distribution's own and is
exported under its own name. Constants are named by the static pass alone. Each import has a timeout (`runtime.IMPORT_TIMEOUT`).
A module that times out or kills its child is skipped, and a fresh child continues
with the next. Library output and warnings are discarded.

The runtime pass also records an inventory of the public callables that have no
Python source: ufuncs, builtins, and Cython or Rust functions. Each is recorded with
its public path, type name, `inspect.signature` text (when available) and the first
docstring line, under the shortest path that exports it.
`sources.compiled_callables(dists)` returns this inventory.

**Merging.** An exporter counts only when it is in the definition's own distribution
and its own top-level package. The exception is a private top-level package, such as
`_pytest`, whose definitions any package of the same distribution can export. This
keeps `pylab` or a dependent library from renaming another package's API. Each
definition is named by the shortest public module among its own module and the
modules that export it, directly or through a chain. Ties go to its own module, then
to the lexicographically first. For example, `jennings.coverage._core:call` is
reported as `jennings.coverage:call`, and `scipy.signal._peak_finding:find_peaks` as
`scipy.signal:find_peaks`.

**API modules.** A module path with no private component is not enough: pandas
exports `rsub` from `pandas.core.ops`, which users never import. A distribution's
API modules are its public top-level modules, and every public module that an API
module exports by name, followed to a fixed point. A module exports a submodule by
name when:
- its `__all__` (static, or at runtime) lists it, so `scipy.__all__` reaches
  `scipy.signal`, and `scipy.signal.__all__` reaches `scipy.signal.windows`;
- it re-exports it with the `from P import sub as sub` idiom (PEP 484), as torch
  does for `torch.nn` and `torch.fx`, even when `__all__` omits it;
- it has no `__all__` and binds it (`from . import sub`).

At runtime only `__all__` names count: other module attributes depend on what was
imported before. So `pandas.core` (not in `pandas.__all__`),
`torch.fx.experimental` (not in `torch.fx.__all__`), `sympy.polys.euclidtools`
(not in `sympy.polys.__all__`) and `torchgen.gen` (torchgen binds nothing) are not
API modules. A distribution that assigns `__all__` nowhere declares no API, and all
its public modules count, so a small package of plain modules (`py65.devices.mpu6502`)
keeps its matches. A top-level package with `__all__` in submodules but an empty
`__init__.py` loses them.

`--no-introspect` uses the static rules alone, so a package whose `__all__` is
computed (`scipy`'s) reaches fewer modules.

A definition is public when:
- its qualified name has no `_private` component;
- it is not nested in a function;
- it is not registered (see below);
- an API module exports it: its own module, when that is an API module and its
  `__all__` (else its public names) includes the name, or an exporter that is an
  API module. The definition is named by the shortest such module.

**Registration is not API.** A def or class decorated with a registry decorator,
bare (`@intrinsic`) or called (`@overload(np.sum)`, `@registry.lower_cast(...)`), is
an implementation handed to a registry, not a name users call. Such a definition is
not public, and neither is anything nested in it. A decorator is a registry
decorator when its callee's last name is in `extract.REGISTRATIONS`. These are the
numba extension API names: `overload*`, `intrinsic`, `type_callable`, `infer*`,
`lower*`, `box`, `unbox` and `register_model`. `register_jitable` is not one of them,
because its functions remain callable from Python. A bare `@overload` is
`typing.overload` on a bodiless stub, which is too small to index either way.

Only public definitions are reported unless `private = true`.

## Function matching

Two relations are reported:

- **copy**: the Jaccard similarity of the two shingle sets is at least `copy` (0.45).
- **inlined**: at least `inlined` (0.70) of a library function's shingles occur in a
  project function, and the library function has at least `min-inlined` (30) shingles.

The join over all project and library pairs is exact. It uses prefix filtering, as in
the AllPairs/PPJoin set-similarity joins:
1. Shingles are ordered by ascending document frequency over the project and the
   library together.
2. A pair can only reach Jaccard `t` if both sets' prefixes of length
   `|x| - ceil(t|x|) + 1` share a shingle.
3. A library set can only be `t`-contained in a project set if its own prefix shares
   one with the project set.

Both prefix products are sparse matrix products (scipy). A length filter removes
pairs whose sizes cannot qualify, and the surviving candidates are scored exactly
with chunked sparse row products.

A project function that calls the library function it matches (by the callee's
last name) is a wrapper, not a copy, and is not reported.

A project function is reported only when its qualifying pairs identify a single
library shape. The shape count is taken over all indexed code, private included. A
shape is a shingle set together with the free names its body references: the globals
and callees it loads but never binds. Normalization collapses those names, so this
restores the one distinction that matters for identity. Vendored or renamed copies of a
function therefore count once, while one template forwarding to different callees
counts once per callee. For example, scipy's `solve_banded`, `cho_solve`,
`cho_solve_banded` and `lu_solve` are each a two-statement unpack-and-forward wrapper
around a different private helper. A generic shape,
such as a two-line wrapper that unpacks a tuple and forwards it to a call, matches
many library functions, so it carries no evidence of copying any one of them.
`ambiguous = true` reports these matches too.

## Project self-join

With `self = true`, the project is also joined with itself by the same exact join, with
the same `copy`, `inlined` and `min-inlined` thresholds. Each reported pair names both
project locations, keyed `path:qualname -> path:qualname`:
- a copy pair is reported once, the side first by path then qualname on the left;
- an inlined pair is keyed from the inlined helper to the function that inlines it.

These pairs are dropped:
- a function paired with itself;
- a function paired with a function nested in it;
- a pair where one side calls the other, by the callee's last name, with
  `from M import f as g` resolved to `f`;
- a pair whose shared shingles are mostly a call to one project function.

For the last rule the project index records, for each function, its callees (a
call's name, or the attribute of `obj.f(...)`) with their call sites, and the
shingles that occur only in shingles overlapping a call to each. A callee counts
when both sides call it, it is defined in the project, and one side calls it at a
single site. Those calls' shingles are cut from both sides. The pair is dropped
when either side is left with fewer than `min-shingles` shingles, or when the
cut removes more than half of the shingles the two share and what is left no
longer reaches `copy` (or `inlined`). Two getters that each forward to one helper
with different arguments are dropped; two copies of a loop that both end in a
call to the same helper are kept.

Tests are held to the same rules as other code, with their own thresholds
(`[tool.pysayme.tests]`: `copy` 0.6, `inlined` 0.8, `min-shingles` 16 and
`min-inlined` 40 by default). Tests repeat their setup, and two tests of
different claims often share most of their shingles. The test thresholds apply to
a library match whose project side is under `test-paths`, and to a self pair whose
two sides are; a test that copies package code is held to the package thresholds.
The join runs at the lower of each pair of thresholds and each pair is then held
to its own. A copy pair of two `test*` functions in one module is reported with
the advice to make them one test under `pytest.mark.parametrize`.

The ambiguity rule applies as it does for library matches, counting the pairs the
rules above drop. A copy pair is reported
only when each side matches a single other project shape. Here a shape is the shingle
set alone: bodies that differ only in the callees they forward to are one repeated
template, fixed by a shared helper or `parametrize`. Library matching counts callees
because it must name the one function to call. An inlined pair is reported
only when the inlining function contains a single shape.

## Constant matching

A project constant matches when either of these holds:
- a public library constant has the same name and value;
- a public library collection of 3 or more items has the same value under any name.

Collections that are an arithmetic progression of integers (`range` values) never
match by value alone. Trivial values (see Index) never match, and a match counts
only when the library constant's distribution is in the project file's scope.

## Allowlist

Each `[tool.pysayme.allow]` value is a reason string, or a table:

```toml
"src/a.py:f -> lib.m:f" = {reason = "...", claim = "optional-extra", until = "lib>=2"}
```

Keys other than `reason`, `claim` and `until`, and claims other than those below,
are errors. Every entry needs a non-empty reason. Claims that depend on the match
are checked while the entry still matches; an entry that no longer matches is
reported as stale, as with strings.

- `downstream`: the matched distribution (found from the right side's top-level
  module) is not in `[project].dependencies`, and requires the project.
- `optional-extra`: the matched distribution is not in `[project].dependencies`.
- `reference`: one test file (under `roots`, matching `test-paths`) references
  both sides: it imports a name of the side's qualname from the side's top-level
  package, or reads it as an attribute of such an import (AST only).
- `parity`: a label for code kept identical to another implementation; only the
  reason is required.
- `until = "<requirement>"`: fails once the highest lower bound (`>=`, `==`, `~=`,
  `>`) the project declares for that distribution satisfies the requirement, so
  `until = "numpy>=2"` expires when `[project].dependencies` says `numpy>=2.0`.
  The distribution must be declared in `[project]` dependencies or extras.

A `repeat:path:qualname -> op` key is the trace gate's ([efficiency/trace.md](../efficiency/trace.md)): it takes a
reason and `until`, never a claim, and only a traced run judges it; the static gate
ignores it.

## Parallelism

Under pytest-xdist the gate item is collected on every worker but, as one test id,
runs on one. That worker's other tests keep running beside it, so the item takes a
worker's share: `jobs` defaults to the CPUs divided by the worker count
(`config.workerinput["workercount"]`, else `PYTEST_XDIST_WORKER_COUNT`), at least
1, and `child-memory` to the memory divided by the worker count and then between
that worker's children and parent. Values set in `[tool.pysayme]` are kept. The
item writes a line to stderr when it starts (roots, distributions, `jobs`,
`child-memory`, worker count) and when it ends, with tqdm progress between, so
`-s` shows it live and `-rA` after the run. Consumers that turned the plugin off
under xdist (`--no-pysayme`, `-p no:pysayme`) can turn it back on.

`jobs` (default: all CPUs) bounds every parallel stage:
- **Parsing:** one process pool parses the uncached files of all distributions, and
  the project's files, so small distributions do not run serially.
- **Introspection:** a distribution's public modules are grouped by top-level
  subpackage (`scipy.signal`, `scipy.ndimage`) and packed, largest first, onto at
  most `jobs` import children. Each child imports a shared base package once.
- **Joins:** project rows are split into chunks of about equal total shingle count,
  and each chunk's candidate products and exact overlaps run on a thread pool. The
  scipy sparse kernels release the GIL.

## Semantic ranking (`pysayme rank`)

`rank` is a research aid for duplicates written in a different shape. It does not
gate. Each function's features are:

- `sym:`: dependency-defined names and attributes it references, plus raw literals
  equal to a public dependency constant (`0x4C` → `JMP`);
- `lit:`: distinctive literals;
- `ex:`: hashes of normalized expression subtrees (4 or more nodes, commutative
  operands sorted).

Features are TF-IDF weighted. IDF is taken over every library and project function.

Each public library function is scored at call depths 0 to `--depth`, and its best
depth counts. Depth `d` adds the features of the same-distribution functions reached
through `d` unambiguous calls, so a thin entry point that delegates to private
helpers is compared by what the helpers do.

Scores are cosine similarities from chunked sparse products.

## Behavioural fingerprinting (`behaviour = true`)

The shape matcher needs a Python body on both sides, so it cannot see a project
function that recomputes a ufunc, a builtin, or a Cython or Rust callable, nor one
written in a different shape. Behaviour mode runs both sides on the same inputs and
compares outputs. It executes dependency and project code, so it is opt-in: a
release gate rather than an every-commit check. It needs the runtime pass, and turns
it on.

**Candidates.** On the library side, the runtime pass records each callable an API
module exports (see Public names), Python or compiled, under its shortest path from
an API module (one record per object). Classes, generators and coroutines are
skipped, as are operators by another name: an alias of an `operator` function, or
a Python function whose body (docstring aside) only returns one operator
expression of its parameters and literals (`return right - left`), or one call on
its parameters alone (`return op(a, b)`). Any arithmetic in a project function
matches these. Also skipped is anything whose signature cannot be
determined, that has a required keyword-only parameter, or that does not have 1 to
3 required positional parameters. A ufunc has `nin` of them. On the project side,
module-level functions and static methods of module-level classes qualify on the
same terms, read from the AST; pytest tests (`test*`) and fixtures are skipped.
A project file inside a package is imported by its dotted name, with the package's
parent on `sys.path`; a loose script is loaded from its file.

**Input kinds.** Each required parameter takes a set of kinds: bytes, 1-D float64,
complex128 or bool arrays, int, or float.
- Project parameters are read from annotations. An annotation naming no probed kind
  (`str`, a project class) excludes the function. An unannotated parameter is tried
  as a float array and as an int.
- Library parameters unite the evidence of runtime annotations, the `.pyi` stub next
  to the exporting or defining module (overloads united), and the numpydoc
  `Parameters` type line (`x : array_like`, `n : int`, `data : bytes`,
  `array_like of complex`), parsed with `ast`, `inspect` and string methods. A name
  the parser does not know (a stub's type variable) is no evidence, while a known
  unprobed type (`str`, `callable`) is. A callable none of whose evidence allows a
  probed kind is skipped.
- A library parameter without evidence is tried with every kind tuple some project
  function needs. Library probing is demand-driven: a callable runs only on the
  kind tuples that could join a project function.

**Probes.** Each kind has 4 seeded probes per probe set, with byte lengths
(0, 1, 5, 17), array lengths (7, 64, 7, 64) and ints (3, 8, 5, 12). Array
parameters of one call share a length, and scalar and bytes parameters are offset
by position, so two parameters of one kind differ. The verification set uses other
lengths, ints and seeds.

**Digests.** An output is canonicalized and hashed with BLAKE2b:
- numeric arrays and scalars by element class (bool, integer, float, complex),
  shape, and values rounded to 1e-9 of the array's largest magnitude, with NaN and
  infinities kept apart;
- bytes, str, lists and tuples recursively, with a list and a tuple kept apart;
  dicts and sets order-free, and kept apart;
- a scalar inside a list, tuple, dict or set also by origin: a numpy scalar or 0-d
  array is not a Python scalar, so `x.tolist()` (Python floats in a list) is not
  `numpy.unstack(x)` (numpy scalars in a tuple). A scalar output is compared by
  value alone, so a scalar function computed with Python arithmetic still
  matches its ufunc;
- an exception by its type name.

Anything else, or anything over the output cap, is opaque. The scale-normalised
digest first divides each numeric array of 2 or more elements by its norm, so
outputs equal up to a constant factor, or a per-input normalisation such as unit
area, also match.

A fingerprint is the tuple of digests over the probes. It distinguishes a function
only when at least two of its outputs are distinct, informative (a value, not an
exception or an opaque object) and not equal to one of the call's inputs, nor to
a float array input of 2 or more elements cut to whole numbers (`np.trunc`,
`np.floor`, `np.ceil` or `np.rint`, as floats or as int64), nor to a scalar input
as a 0-d int64 or float64 array. This rule drops constant functions,
exception-only ones, identities, and casts of an input, which any two functions
that pass an array through `int64`, or an int through `np.asarray`, share. It
compares outputs to those exact values, so an output that is the cut array
changed in any way (summed, scaled, shifted) still informs. It does not drop a
transform that maps empty input to empty output.

**Binding.** A library callable runs with its defaults. It also runs with one
keyword parameter changed at a time: a `bool` default flipped, or each other choice
of a numpydoc literal set (`{'wrap', 'reflect'}`). Ufunc keywords are machinery, not
behaviour, and are not varied. A match names the binding:
`behavelib:ramp(reverse=True)`.

**Matching.** Library fingerprints are put in dicts keyed by (kind tuple,
fingerprint), one for exact digests and one for scale digests. Each project
fingerprint is looked up there, with no pairwise comparison. Exact hits are used if
there are any, else scale hits ("up to scale"). Then:
1. A function whose body names a callable it matches is a wrapper that delegates,
   not a reimplementation, and is dropped.
2. As in shape matching, a project fingerprint shared by callables of several
   distinct names is generic: a predicate that happens to agree on four probes, or a
   reduction that `nan*` variants share. It is dropped unless `ambiguous = true`.
   One name exported at several paths (`numpy:diff`, `numpy.ma:diff`) counts once,
   reported under its shortest path.
3. Each surviving pair runs again on the verification set, and is reported only if
   the digests agree again and the project outputs still distinguish it.
4. Each verified pair runs on the shape set, built to tell apart functions that
   agree only on small, regular 1-D inputs. Its first 4 probes are of the
   parameters' own kinds: a 1200-element array, `True` for an int and
   `2.5e6 + 0.125` for a float; values a hair apart across parameters (arrays
   scaled by `1 + 1e-12` per position and holding `6 + 6e-12`, ints of 6, floats
   `0.1 + 0.2` and `0.3`); tiny magnitudes (`1.25e-7`, `np.int64(-7)`); and
   repeated values (arrays and bytes of `3, 1, 3, 2, 1, 0, 2` offset by
   position, so `list(x)` is not a function that drops duplicates). A pair is
   dropped when a probe on which both sides return a value gives different
   values, so `take(a, i)` is not `a[i][()]` (a bool index), nor is a tolerant
   equality an exact one. The next 7 probes are foreign inputs: `None`, a str
   holding `/`, a list, a 2-D array, a dict, a ragged nested list and a numpy
   scalar, offset by position. They count only when either side returns a str
   on the first 4, and then a pair is dropped unless each gives the same value
   on both sides or raises on both: `str(x)` equals `numpy.array2string(x)` on
   every array, but not on `None`. Numeric pairs skip them, because duck-typed
   copies differ from numpy in how they coerce such inputs. The last 4 are pair
   probes, the first parameter given one value and the others another, equal
   only up to a tolerance or a sequence type: `0.1 + 0.2` and `0.3`, the same
   inside lists and inside dicts, and a list and a tuple of equal elements. A
   pair is dropped when both sides return a truth value (`bool` or `np.bool_`)
   on one and the truth values differ, so a tolerant or structural equality is
   not a library function that falls back to `==` on inputs it does not know.
   Only truth values count, since copies of numeric functions differ in how they
   coerce lists and dicts. A call past `probe.EDGE_TIMEOUT`, an output that does
   not inform, or a side whose run fails proves nothing. A library callable must
   pass on every kind tuple it was verified on; when one fails, the next
   verified callable is tried.
5. With `edge-probes = true`, each verified pair also runs on the edge set: 8
   probes with ints at the wrap points (`±2**15`, `2**16`, `±2**31`, `2**32`,
   `2**63 - 1`) and `-3`, floats and arrays scaled up to `1e12` and by negative
   factors, and array lengths 1, 2, 3, 5, 33, 129, 256 and 1000. A pair is dropped
   when a probe on which both sides return a value gives different values; a
   probe on which either side raises, or runs past `probe.EDGE_TIMEOUT`, proves
   nothing, nor does a side whose run fails. This drops a 16-bit wrapping product
   that agrees with a plain product on small ints. It is opt-in because a size
   parameter given `2**31` allocates until the memory budget or the watchdog ends
   the child, which costs seconds per pair.

**Execution.** Calls run in a pool of spawned children (`runtime.Workers`, sized by
`jobs`, also used by the runtime pass), with stdio on `/dev/null`, a scratch working
directory, single-threaded BLAS, OpenMP and numba, and the Agg matplotlib backend.
Each call has `probe.CALL_TIMEOUT` (2 s, against probes of at most 64 elements),
signalled by SIGALRM and raised as a `BaseException` so library `except Exception`
blocks do not swallow it. C code that holds the interpreter past twice that is ended
by faulthandler's C watchdog thread, which exits the child. Each task also has a
parent-side deadline as a backstop. The parent restarts each child's peak resident
memory (`VmHWM`, through `/proc/<pid>/clear_refs`) when it sends a task, reads it
while it waits and again after the answer, and ends a child whose peak passes its
budget (`child-memory`, by default an even share of the machine's or cgroup's memory
between the children and the parent), so a probe that sizes an array from a
nonsense argument cannot take the machine's memory. Reading the peak rather than
sampling the present memory means a short allocation counts whether or not a sample
falls on it. A callable that times out, overruns its memory or kills its child is
skipped, and a fresh child takes the next task.

Children are reused, so a child carries the imports, memory and state of the tasks
it ran before. What a task yields must be the same from run to run:
- lane `k` of `n` runs tasks `k, k + n, ...` in order on its own child, so what a
  child has run before a task is fixed by the task list and `jobs`, not by which
  lane finishes first;
- a child whose task failed is ended, whether it was killed or answered no
  fingerprint (an unresolvable target, or a call past `CALL_TIMEOUT`, which may
  have been interrupted halfway through a lazy import and left a broken module in
  `sys.modules`);
- a task that fails on a reused child runs again on a fresh one, and the fresh
  child's verdict stands;
- a reused child already over its budget is replaced before it is given a task.

Each call gets fresh inputs, so in-place mutation cannot leak into later probes.

`tools/` holds the pool's debugging tools: `trace_workers.py` runs a pysayme
command recording every task's child, outcome, memory and result digest;
`compare_traces.py` lists the tasks whose results differ between traced runs;
`replay_child.py` reruns one child's tasks in order in one process, naming why each
fails; and `trace_figure.py` plots a phase's child memory against the budget and
one child's results.

**Caching.** Library fingerprints are cached per distribution, next to its index
and under the same key, as a dict from (path, binding, kind tuple) to fingerprint.
Entries a new project's demand adds are computed and merged in. Crashes and timeouts
are cached as such. Project fingerprints, verification and shape probes are
recomputed on every run. A change to how outputs are digested bumps
`sources.INDEX_VERSION`, so older cached fingerprints are not joined.

## Matching tools

The trace gate (`pysayme.trace`: `pytest --pysayme-trace`, `pysayme check --trace`) is the
dynamic counterpart: it traces a run for the same work done twice on the same bytes. See [efficiency/trace.md](../efficiency/trace.md).

`tools/compare_reports.py` runs two pysayme source trees on one consumer project and
lists the keys only one reports, the allowlist entries each leaves stale, and the
newer tree's narrowing and unchecked-code notices.
`tools/explain_pair.py` shows why the self-join keeps or drops one pair: sizes,
Jaccard, calls between the sides, and the shared-callee cut.
`tools/explain_behaviour.py` shows why behaviour mode keeps or drops one project
function against one library callable: each probe's inputs, both outputs, and
whether their digests agree.
