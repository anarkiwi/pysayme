# pysayme

Manage agentic code bloat by finding project code that duplicates functions or constants
that the project's own installed dependencies already export, or other functions of the
project, and fails a pytest test naming the function to call instead.

Clone detectors such as pylint R0801, jscpd and PMD CPD compare text. pysayme compares
normalized AST structure, so renamed copies still match, and it compares a project
with its dependencies as well as with itself.

## Install

```
pip install pysayme
```

## Use

### As a pytest gate

Add a `[tool.pysayme]` table to `pyproject.toml`:

```toml
[tool.pysayme]
roots = ["src", "tests"]

[tool.pysayme.allow]
"src/app/util.py:runs -> somelib.masks:runs" = "why this copy is deliberate"
"tools/a.py:f -> tools/b.py:g" = "why these two stay apart"
"src/app/fast.py:blend -> src/app/slow.py:blend" = {reason = "reference for tests", claim = "reference"}
"src/app/compat.py:take -> numpy:take" = {reason = "old numpy lacks it", until = "numpy>=2"}
```

A full `pytest` run (no path arguments) then includes one `pyproject.toml::pysayme`
item. The item fails if any of these hold:

- project code duplicates a public dependency function or constant;
- a project function duplicates, or is inlined in, another project function;
- an allowlist entry no longer matches (so the list only shrinks);
- an allowlist entry has no reason, or its `claim` or `until` does not hold;
- with `strict-reasons`, an `exclude` or `ignore-dists` entry has no reason;
- with `strict-roots`, a tracked `.py` file is in no root and no `exclude`;
- with `trace = true` or `--pysayme-trace`, a test repeats a costly numpy or scipy call
  on identical input bytes, keyed at the function both calls share
  (`repeat:path:qualname -> op`; see [docs/trace.md](docs/trace.md)).

Without the strict keys, those two are printed as notices (and a pytest warning).
Under pytest-xdist the item runs once, sized to one worker's share of CPUs and
memory, and writes progress to stderr (`-s` or `-rA` shows it).

| Flag | Effect |
|---|---|
| `--pysayme` | run the gate even when paths or tests are selected |
| `--pysayme-behaviour` | also gate on behavioural matches (see `behaviour`) |
| `--pysayme-trace` | also trace the run and gate on repeated computation (see `trace`) |
| `--no-pysayme` | never run it |
| `-m "not pysayme"` | deselect it |

### From the command line

```
pysayme                                   # check, using pyproject.toml
pysayme --dist numpy scipy -- src tests   # explicit dependencies and roots
pysayme check --all                       # include allowlisted matches
pysayme check --no-self                   # skip duplicates within the project
pysayme check --behaviour                 # also run functions to match by behaviour
pysayme check --trace                     # also run the tests traced for repeated work
pysayme rank --top 3                      # rank shape-independent look-alikes
```

`check` exits 1 when there are new duplicates or allowlist problems, or, with `--trace`,
new repeats or failing traced tests.

```
pysayme vectorize                         # fail on loops over ndarrays numpy would replace
pysayme advise --top 20                   # rank loops worth refactoring; never fails
pysayme advise --kind PARALLEL JIT        # only some kinds of advice
pysayme advise --profile out.prof         # rank by time measured with cProfile
```

`vectorize` is a gate: findings use the allowlist like duplicates do (`check --vectorize`,
`pytest --pysayme-vectorize`). `advise` is a research aid like `rank`: it prints, most
valuable first, the loops where a manual change pays (vectorize, spread independent
iterations over cores, JIT a scalar recurrence, or fix an O(n^2) pattern). See
[docs/vectorize.md](docs/vectorize.md).

```
pysayme peak -- -n 4 tests                 # rank calls by peak memory, name the lines (advice)
pysayme peak --facts f.jsonl -- -n 4 tests # ... and keep the facts it was judged on
pysayme peak --floor -- -n 4 tests         # ... and say which ranked calls would lower through XLA
pysayme churn collect --backend memray --facts f.jsonl -- -n 4 tests  # every allocation (pysayme[churn])
pysayme churn collect --backend arrays --append --facts f.jsonl -- -n 4 tests  # returned arrays
pysayme churn collect --backend probes --append --facts f.jsonl -- -n 4 tests  # change them, watch
pysayme churn collect --backend process --append --facts f.jsonl -- -n 4 tests # faults, RSS, arena
pysayme churn collect --backend copies --append --facts f.jsonl -- -n 4 tests  # copies, conversions
pysayme churn collect --backend arrays --no-children --facts f.jsonl -- tests  # test processes only
pysayme churn collect --backend arrays --repeat 2 --facts f.jsonl -- tests  # ... and the noise
pysayme churn report f.jsonl --policy p.toml  # judge saved facts with your own settings
pysayme churn diff a.jsonl b.jsonl         # per-measure deltas as JSON lines, noise marked
pysayme churn gate a.jsonl b.jsonl         # exit 1 on a measure that grew past the policy's limits
```

`peak` and `churn` measure memory and never fail. `peak` ranks project calls by what they
held beyond their inputs and result, for their size, leaving out one-time costs such as a
cache filled or an import. It then reruns each top call's test and names the lines live at
its peak, inside dependencies too. `churn collect --backend memray` (needs the
`pysayme[churn]` extra) records every allocation:
- the bytes each project line, and the dependency line beneath it, allocated;
- how many allocations, and how long they lived;
- what outlived its test.

`churn collect --backend arrays` measures the arrays project functions return: the
narrowest dtype that holds their values and their range at each size, the axes they
repeat along, the views that alone keep a larger buffer alive, and the arrays that repeat
the values of one still live.
`churn collect --backend probes` reruns each test in forked children, changing one returned
array at a time (filled, half filled, rounded to `float32`), and records whether anything
project code returned afterwards, or the test's outcome, changed.
`churn collect --backend process` records each test's page faults, resident high-water
mark and glibc malloc arena. `churn collect --backend copies` records the bytes numpy's
copying and converting calls (`astype`, `copy`, `asarray`, ...) left held, and the dtypes
they converted between, by project line.

The backends read torch tensors and other array-API arrays as they read numpy's, without
importing torch: values on the CPU only, nothing on a device copied or synchronised, and
no device memory measured. A numba kernel's work is put down to the line that called it.
Every backend but probes also follows the worker processes a test starts (a `DataLoader`'s,
a `multiprocessing` pool's), spawned or forked, each writing facts of its own;
`--no-children` measures the test processes alone. probes does not fork a test once
threads have started since the first one, and runs torch on one thread in each child.
`peak --floor` checks, statically,
which ranked functions would lower through XLA (`jax.numpy` under `jit`); it measures no
floor. `trace-memory = true` writes the arrays backend's facts beside a traced run.
[docs/churn.md](docs/churn.md#instruments) lists every instrument, what it records and
what it cannot see.

`churn diff` compares two facts files measure by measure, as JSON lines for a CI job's own
thresholds; `churn collect --repeat 2` records each measure's run-to-run spread, and the
diff marks the deltas within it. `churn diff` always exits 0. `churn gate` exits 1 when a
measure grew outside that noise by at least a ratio (1.1 by default) and a floor (1 MiB, or
1000 for a count), each settable per metric in the policy file.

Each backend writes a facts file. `churn report` judges the facts with the default policy, whose
settings a TOML file overrides, and `pysayme.churn.load` reads them for a policy of your
own. The arrays and probes facts also give findings keyed for the allowlist (`narrow:`,
`replica:`, `broadcast:`, `retain:`, `void:`, `partial:`); `churn report` prints them and
`pysayme.gate.check_facts` fails on new ones. See [docs/churn.md](docs/churn.md).

## Configuration

| Key | Default | Meaning |
|---|---|---|
| `roots` | `["."]` | project paths to check; git-tracked and unignored `.py` files |
| `dists` | discovered | installed distributions to check against |
| `requirements` | | requirements file(s) to take `dists` from |
| `extra-dists` | `[]` | add to the discovered `dists` |
| `ignore-dists` | `{}` | remove from the discovered `dists`: `{"dist" = "reason"}` (a list is accepted, with a notice per entry) |
| `tool-dists` | pytest, black, pylint, build, ... | `fnmatch` patterns of tooling distributions not indexed unless runtime dependencies |
| `test-paths` | `tests/*`, `test_*.py`, `tools/*`, ... | `fnmatch` globs of test and tool code, matched against every distribution |
| `exclude` | `{}` | project paths to skip: `{"glob" = "reason"}` (a list is accepted, with a notice per entry) |
| `strict-reasons` | `false` | fail on `exclude` and `ignore-dists` entries without a reason |
| `strict-roots` | `false` | fail on tracked `.py` files no root covers and no `exclude` names |
| `allow` | `{}` | `"path:qualname -> module:qualname"` (or `-> path:qualname`) keys mapped to a reason, or to `{reason, claim, until}` |
| `copy` | `0.45` | shingle Jaccard for a copy |
| `inlined` | `0.70` | share of a library function found inside a project one |
| `min-shingles`, `min-inlined` | `12`, `30` | smallest function compared, and smallest one inlined |
| `tests` | copy `0.6`, inlined `0.8`, min-shingles `16`, min-inlined `40` | `[tool.pysayme.tests]`: the four thresholds above for code under `test-paths` |
| `private` | `false` | also match private library code |
| `ambiguous` | `false` | also report matches that fit several functions |
| `self` | `true` | also match project functions against each other |
| `jobs` | all CPUs (under xdist, CPUs / workers) | worker processes and join threads |
| `child-memory` | an even share of memory (under xdist, of one worker's share) | peak resident bytes a behaviour task may reach, on a fresh child, before it is ended and its call skipped |
| `cache` | `true` | cache dependency indexes (`$PYSAYME_CACHE`, else `~/.cache/pysayme`) |
| `behaviour` | `false` | also run project functions and dependency callables (compiled ones included) on seeded probes, and report project functions that behave like one (`--behaviour`); executes dependency code, so meant as a release gate |
| `edge-probes` | `false` | with `behaviour`, also require a match to hold on integer wrap points, large magnitudes and odd lengths; slower |
| `introspect` | `true` | import dependencies' public modules in a child process to find their public names (`--no-introspect`) |
| `trace` | `false` | trace the test run and fail on a call repeated on identical input bytes (`--pysayme-trace`, `check --trace`) |
| `trace-min-bytes` | `4096` | smallest input a repeat must have to fail |
| `trace-tests` | `false` | also fail on test-driven repeats: those whose shared function is under `test-paths` |
| `trace-pure`, `trace-primitives` | `[]` | more `module:function` to record, beside the built-in numpy and scipy primitives |
| `trace-forwarders` | `[]` | file names of modules that only forward to a primitive; keys name their caller |
| `trace-ignore` | `[]` | more argument names left out of a call's key |
| `trace-children` | `true` | trace the interpreters a traced run spawns |
| `trace-memory` | `false` | also write the arrays backend's facts beside the trace (`<trace-output>.arrays.jsonl`; facts only, never judged) |
| `trace-output` | `.pysayme/trace.jsonl` | trace files, relative to `pyproject.toml` |
| `trace-pytest-args` | `[]` | pytest arguments for `check --trace` |

When `dists` and `requirements` are both unset, pysayme uses the installed
`[project]` dependencies and extras, falling back to `requirements.txt`. Package
code is then matched only against runtime dependencies and the extras it imports;
code under `test-paths` against all of them. pysayme itself, and installed
distributions that require the project, are never indexed. See
[docs/design.md](docs/design.md#dependency-scope) for scope and allowlist claims.

## Docs

- [docs/design.md](docs/design.md): how matching works
- [docs/validation.md](docs/validation.md): results on real projects
- [docs/trace.md](docs/trace.md): the trace gate: repeated computation in a test run
- [docs/releasing.md](docs/releasing.md): CI and PyPI publishing

## License

Apache-2.0
