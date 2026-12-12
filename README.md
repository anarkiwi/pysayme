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
pysayme memory                            # fail on arrays held that need not be (prototype)
pysayme sensitivity -- -n 4 tests         # rerun tests with returned arrays perturbed (prototype)
pysayme peak --floor -- -n 4 tests        # rank calls by peak memory, name the lines (advice)
pysayme peak --facts f.jsonl -- -n 4 tests # ... and keep the facts it was judged on
pysayme churn report f.jsonl --policy p.toml  # judge saved facts with another policy
pysayme churn collect --backend memray --facts f.jsonl -- -n 4 tests  # every allocation, by line (pysayme[churn])
```

`vectorize` is a gate: findings use the allowlist like duplicates do (`check --vectorize`,
`pytest --pysayme-vectorize`). `advise` is a research aid like `rank`: it prints, most
valuable first, the loops where a manual change pays (vectorize, spread independent
iterations over cores, JIT a scalar recurrence, or fix an O(n^2) pattern). See
[docs/vectorize.md](docs/vectorize.md).

`memory` (a prototype; `check --memory`) fails on:
- copies of arrays that are only read;
- copies of arrays just made, which nothing else holds (`FRESH`);
- arrays sent through a Python list and back;
- bool masks stored as `int64` or `float64`.
With `trace-memory = true`, a traced run also profiles every array a project function
returns: it fails on one stored wider than every traced value needs (`narrow:`), and on one
holding the same bytes as a live array another call returned (`replica:`), and on one
whose every slice along an axis is equal (`broadcast:`), and on a view that alone keeps a
buffer at least `trace-retain-ratio` (4) times its size alive, whatever the bytes
(`retain:`). `sensitivity` reruns each test in
forked children with an array a project function returned perturbed as it returns. It
fails on an array nothing downstream reads (`void:`) and on a half never read
(`partial:`). It also advises where rounding through `float32` changes no decision
downstream (`precision:`). `peak` is advice. It ranks project calls by the memory they
held beyond their inputs and result, for their size (`--by bytes` ranks by bytes), and
leaves out a first call's one-time cost (a cache filled, a plan made) when a later call as
large held far less. It then reruns each top call's test to name the lines that held the
peak, inside dependencies too. A test that starts, stops or resets `tracemalloc` itself is
survived where it can be and named. With `--floor` it also says whether each
function would lower through XLA. The ranking and what it leaves out are a policy over
the facts the survey records: `--facts` keeps them, and `churn report` judges them again
with other settings (`--policy`, a TOML file). `churn collect --backend memray` (with
the `pysayme[churn]` extra) adds every allocation: the bytes each project line and the
dependency line beneath it allocated, in how many allocations, how long they lived and
what outlived its test. `churn report` then ranks the lines that churn most, and the
functions that allocated the most for their inputs. See [docs/memory.md](docs/memory.md),
and [docs/churn.md](docs/churn.md) for the facts and the policy.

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
| `trace-min-bytes` | `4096` | smallest input a repeat must have to fail, and smallest array a `narrow:` or `replica:` finding holds |
| `memory` | `false` | also report arrays held that need not be (`--memory`; prototype) |
| `trace-memory` | `false` | with `trace`, also profile the arrays project functions return (`REDUNDANCY_MEMORY`; prototype) |
| `trace-retain-ratio` | `4` | how many times the views that alone keep a buffer it must be for a `retain:` finding |
| `trace-tests` | `false` | also fail on test-driven repeats: those whose shared function is under `test-paths` |
| `trace-pure`, `trace-primitives` | `[]` | more `module:function` to record, beside the built-in numpy and scipy primitives |
| `trace-forwarders` | `[]` | file names of modules that only forward to a primitive; keys name their caller |
| `trace-ignore` | `[]` | more argument names left out of a call's key |
| `trace-children` | `true` | trace the interpreters a traced run spawns |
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
