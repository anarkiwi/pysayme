# Behavioural fingerprinting

The shape matcher ([matching.md](matching.md#function-matching)) needs a Python body
on both sides, so it cannot see a project
function that recomputes a ufunc, a builtin, or a Cython or Rust callable, nor one
written in a different shape. Behaviour mode runs both sides on the same inputs and
compares outputs. It executes dependency and project code, so it is opt-in: a
release gate rather than an every-commit check (see [workflow.md](../workflow.md)).
Enable it with `behaviour = true`, `pysayme check --behaviour` or
`pytest --pysayme-behaviour`. Its findings join the gate's report and fail it like
shape matches, and take allowlist entries the same way. It needs the runtime pass
([matching.md](matching.md#public-names)), and turns it on.

Results on real projects are in
[validation.md](validation.md#behavioural-fingerprinting).

## Candidates

On the library side, the runtime pass records each callable an API module exports (see
[Public names](matching.md#public-names)), Python or compiled, under its shortest path
from an API module (one record per object). Classes, generators and coroutines are
skipped, as are operators by another name: an alias of an `operator` function, or a
Python function whose body (docstring aside) only returns one operator expression of
its parameters and literals (`return right - left`), or one call on its parameters
alone (`return op(a, b)`). Any arithmetic in a project function matches these. Also
skipped is anything whose signature cannot be determined, that has a required
keyword-only parameter, or that does not have 1 to 3 required positional parameters. A
ufunc has `nin` of them. On the project side, module-level functions and static
methods of module-level classes qualify on the same terms, read from the AST; pytest
tests (`test*`) and fixtures are skipped. A project file inside a package is imported
by its dotted name, with the package's parent on `sys.path`; a loose script is loaded
from its file.

## Input kinds

Each required parameter takes a set of kinds: bytes, 1-D float64,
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

## Probes

Each kind has 4 seeded probes per probe set, with byte lengths
(0, 1, 5, 17), array lengths (7, 64, 7, 64) and ints (3, 8, 5, 12). Array
parameters of one call share a length, and scalar and bytes parameters are offset
by position, so two parameters of one kind differ. The verification set uses other
lengths, ints and seeds.

## Digests

An output is canonicalized and hashed with BLAKE2b:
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

## Binding

A library callable runs with its defaults. It also runs with one
keyword parameter changed at a time: a `bool` default flipped, or each other choice
of a numpydoc literal set (`{'wrap', 'reflect'}`). Ufunc keywords are machinery, not
behaviour, and are not varied. A match names the binding:
`behavelib:ramp(reverse=True)`.

## Matching

Library fingerprints are put in dicts keyed by (kind tuple,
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
   the child, which makes each such pair slow.

## Execution

Calls run in a pool of spawned children (`runtime.Workers`, sized by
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

### What a child holds and what the parent trusts

A probed callable runs inside its child with everything the child's interpreter
holds, so the parent treats what a child sends as untrusted input and the child
keeps as little as it can.

Before its first task a child closes every descriptor but its result socket,
puts stdio on `/dev/null`, starts a resource tracker of its own and then becomes
the leader of a new session (`setsid`), so it has no controlling terminal and its
process group holds only what its tasks start. That replaces what
`multiprocessing` hands a spawned child or opens in it:

| descriptor | what it was | after |
| --- | --- | --- |
| 0, 1, 2 | the parent's stdio | `/dev/null` |
| result socket | one end of a socket pair: tasks in, answers out | kept |
| resource tracker pipe | the parent's tracker | closed; a pipe to the child's own tracker, started before the child leaves the parent's session (a `multiprocessing.Lock`, queue or pool under `spawn` is a named semaphore, registered with a tracker) |
| sentinel pipe, write end | readable in the parent when the child exits | closed |
| sentinel pipe, read end | tells the child its parent is gone | closed |
| `multiprocessing`'s stdin | a second `/dev/null` | closed; `sys.stdin` reads descriptor 0 |
| anything else inherited | | closed |

`multiprocessing` starts a spawned child with only the descriptors it passes, so
the parent's other files and sockets never reach it. The parent's tracker never
hears of what a child creates, and a child that is killed leaves its semaphores to
its own tracker, which unlinks them and exits when the child's end of its pipe
closes. The tracker is started before `setsid` so that it is outside the child's
process group and outlives the group's kill. Because the sentinel says nothing
once the child has closed or written to it, the parent waits for a child to leave
using a Linux pidfd or a macOS kqueue exit notification. On macOS the worker
memory budget uses sampled resident memory. A short spike between samples
can go undetected.

The result socket cannot be taken from the callable: it runs in the process that
must answer, and whatever that process knows (a descriptor number, a token) the
callable can read too. So the parent bounds what the socket can do to it instead:

- Reads and writes on the parent's end never block. A task and its answer are
  each a 4-byte length and a body, and the whole exchange (writing the task,
  reading the length, reading the body) is held to the task's one deadline, with
  the child's memory watched between reads. Killing the child is not what ends a
  read: a process the callable forked would keep the socket open.
- An answer is JSON, decoded to the values `runtime._pack` writes (None, bools,
  numbers, str, bytes, lists, tuples, sets, dicts, and the `Spec` and
  `Fingerprint` records) and nothing else. The parent never unpickles bytes from
  a child, so no answer can run code in the parent. Tasks are still pickled, by
  the parent for the child.
- An answer over `runtime.FRAME_MAX` bytes, one that ends early because the child
  exited or closed its end, one that is not such JSON, one that does not carry
  the token the parent sent with the task (an answer left over from an earlier
  task, or made up), and one whose value does not have the shape the task's
  function returns (`probe.answered`, `runtime.exported`) each fail the task like
  a timeout: no result, the child killed, the next task on a fresh child.

What remains is what running code in a reused process implies. A callable that
reads the token out of its interpreter can answer its own task with any value of
the right shape, which only changes its own fingerprint, as returning those
values would. One that leaves a thread behind can do the same to the tasks its
child runs after it, until that child is ended.

### What ending a child ends

A child is ended with SIGKILL to it and then to its process group, so the
processes a callable started (a `subprocess`, a fork, a `multiprocessing` pool)
end with the child, whether its task failed or the pool closed. The parent reaps
a child only after that kill, and before `multiprocessing` reaps a child that
died by itself the pool kills its group, so the group's id is never one the
kernel could have given to another process.

Not contained: a process that left the group before the kill. One that calls
`setsid` or `setpgid`, or is started with `start_new_session=True`, is in a
group the parent does not know and survives its child. Neither
is a child's own resource tracker in the group, by design: it exits by itself
when the child and everything holding its pipe have gone.

A child whose task failed is killed and joined. A child that is idle when the pool
closes is not at once: the parent closes its pipe, the child leaves its loop and
runs its finalizers, and only one still there after `runtime.LEAVE_S` is killed;
then its group is, as above.

Since each child leads its own session, a terminal's Ctrl-C reaches the parent
alone. A `KeyboardInterrupt` (or any exception) in the caller of `Workers.map`
halts the pool: each lane gives up the task it is on within `runtime.WATCH_S`,
that task's child and group are killed, the idle children are ended, and the
exception is raised again. A parent that is itself killed ends nothing: its idle
children leave when their sockets close, a child in a task when the task returns.

Each call gets fresh inputs, so in-place mutation cannot leak into later probes.

`tools/` holds the pool's debugging tools (see also
[workflow.md](../workflow.md#interactive-tools)): `trace_workers.py` runs a pysayme
command recording every task's child, outcome, memory and result digest;
`compare_traces.py` lists the tasks whose results differ between traced runs;
`replay_child.py` reruns one child's tasks in order in one process, naming why each
fails; and `trace_figure.py` plots a phase's child memory against the budget and
one child's results.

## Caching

Library fingerprints are cached per distribution, next to its index
and under the same key, as a dict from (path, binding, kind tuple) to fingerprint.
Entries a new project's demand adds are computed and merged in. Crashes and timeouts
are cached as such. Project fingerprints, verification and shape probes are
recomputed on every run. A change to how outputs are digested bumps
`sources.INDEX_VERSION`, so older cached fingerprints are not joined.

`tools/explain_behaviour.py` shows why behaviour mode keeps or drops one project
function against one library callable: each probe's inputs, both outputs, and whether
their digests agree.
