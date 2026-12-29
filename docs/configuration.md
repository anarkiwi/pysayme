# Configuration

Settings live in the `[tool.pysayme]` table of `pyproject.toml`. Command-line flags
override them for one run. [workflow.md](workflow.md) says which checks to turn on in CI.

## Shared

| Key | Default | Meaning |
|---|---|---|
| `roots` | `["."]` | files or directories, absolute or relative to the config directory, including other checkouts. Findings and exclude globs use config-relative paths. Checks git-tracked and unignored `.py` files |
| `dists` | discovered | installed distributions to check against |
| `requirements` | | requirements file(s) to take `dists` from |
| `extra-dists` | `[]` | add to the discovered `dists` |
| `ignore-dists` | `{}` | remove from the discovered `dists`: `{"dist" = "reason"}` (a list is accepted, with a notice per entry) |
| `stdlib` | `false` | also match against the standard library's Python source, by shape and by constant; behaviour mode never calls it (`check --stdlib`) |
| `tool-dists` | pytest, black, pylint, build, ... | `fnmatch` patterns of tooling distributions not indexed unless runtime dependencies |
| `test-paths` | `tests/*`, `test_*.py`, `tools/*`, ... | `fnmatch` globs of test and tool code, matched against every distribution |
| `exclude` | `{}` | project paths to skip: `{"glob" = "reason"}` (a list is accepted, with a notice per entry) |
| `strict-reasons` | `false` | fail on `exclude` and `ignore-dists` entries without a reason, and on `ignore-dists` entries that drop nothing |
| `strict-roots` | `false` | fail on tracked `.py` files no root covers and no `exclude` names. External-only scans skip the config directory audit |
| `allow` | `{}` | `"path:qualname -> module:qualname"` (or `-> path:qualname`) keys mapped to a reason, or to `{reason, claim, until}` |
| `jobs` | the CPUs this process may use: affinity, capped by a cgroup quota (under xdist, CPUs / workers) | worker processes and join threads |
| `child-memory` | an even share, between the children and the parent, of the memory this process may use: the machine's, capped by a cgroup limit (under xdist, of one worker's share) | peak resident bytes a behaviour task may reach, on a fresh child, before it is ended and its call skipped |
| `cache` | `true` | cache dependency indexes (`$PYSAYME_CACHE`, else `$XDG_CACHE_HOME/pysayme`, else `~/.cache/pysayme`) |
| `introspect` | `true` | import dependencies' public modules in a child process to find their public names (`--no-introspect`) |

When `dists` and `requirements` are both unset, pysayme uses the installed
`[project]` dependencies and extras, falling back to `requirements.txt`. Package
code is then matched only against runtime dependencies and the extras it imports;
code under `test-paths` against all of them. With no distribution to index, `check`
still matches project functions against each other (`self`) and runs `vectorize`;
it exits 2 only when both are off. pysayme itself, and installed
distributions that require the project, are never indexed. See
[duplicates/matching.md](duplicates/matching.md#dependency-scope) for scope and allowlist
claims.

## Duplicates

| Key | Default | Meaning |
|---|---|---|
| `copy` | `0.45` | shingle Jaccard for a copy |
| `inlined` | `0.70` | share of a library function found inside a project one |
| `min-shingles`, `min-inlined` | `12`, `30` | smallest function compared, and smallest one inlined |
| `shingle` | `4` | tokens per shingle |
| `tests` | copy `0.6`, inlined `0.8`, min-shingles `16`, min-inlined `40` | `[tool.pysayme.tests]`: the four thresholds above for code under `test-paths` |
| `private` | `false` | also match private library code |
| `ambiguous` | `false` | also report matches that fit several functions |
| `self` | `true` | also match project functions against each other |
| `behaviour` | `false` | also run project functions and dependency callables (compiled ones included) on seeded probes, and report project functions that behave like one (`--behaviour`); executes dependency code, so meant as a release gate |
| `edge-probes` | `false` | with `behaviour`, also require a match to hold on integer wrap points, large magnitudes and odd lengths; slower |

See [duplicates/](duplicates/README.md).

## Efficiency

| Key | Default | Meaning |
|---|---|---|
| `vectorize` | `false` | fail on loops over ndarrays that numpy replaces (`check --vectorize`, `--pysayme-vectorize`) |
| `vectorize-min-trip` | `64` | smallest literal loop length, array literal or nest size considered; `advise` uses it too |
| `vectorize-confidence` | `"proved"` | `"likely"` also reports the unproved idioms `MAPCALL` and `TOLIST` |
| `vectorize-exclude` | `tests/*`, `test_*.py`, `conftest.py`, ... | `fnmatch` globs left out of `vectorize` and `advise` |
| `array-libs` | `["numpy", "scipy"]` | modules whose calls make arrays; a file importing none is skipped by `vectorize` |
| `trace` | `false` | trace the test run and fail on a call repeated on identical input bytes (`--pysayme-trace`, `check --trace`) |
| `trace-min-bytes` | `4096` | smallest input a repeat must have to fail |
| `trace-tests` | `false` | also fail on test-driven repeats: those whose shared function is under `test-paths` |
| `trace-pure`, `trace-primitives` | `[]` | more `module:function` to record, beside the built-in numpy and scipy primitives |
| `trace-children` | `true` | trace the interpreters a traced run spawns |
| `trace-memory` | `false` | also write the arrays backend's facts beside the trace (`<trace-output>.arrays.jsonl`; facts only, never judged) |
| `trace-output` | `.pysayme/trace.jsonl` | trace files, relative to `pyproject.toml` |
| `trace-pytest-args` | `[]` | pytest arguments for `check --trace` |
| `trace-forwarders` | `[]` | file names of modules that only forward to a primitive; keys name their caller |
| `trace-ignore` | `[]` | more argument names left out of a call's key |

The memory commands (`peak`, `churn`) take their settings from a policy TOML file passed
with `--policy`, not from `[tool.pysayme]`. See
[efficiency/memory.md](efficiency/memory.md#the-default-policy).

## Command-line flags

`check`, `vectorize`, `advise` and `rank` take `--config PATH` (default `pyproject.toml`),
project roots as arguments (default `roots`), and these overrides:

| Flag | Overrides | Commands |
|---|---|---|
| `--dist D ...` | `dists` | `check`, `rank` |
| `--jobs N` | `jobs` | `check` |
| `--no-introspect` | `introspect = false` | `check`, `rank` |
| `--copy X`, `--inlined X` | `copy`, `inlined` | `check` |
| `--private` | `private = true` | `check` |
| `--no-cache` | `cache = false` | `check` |
| `--no-self` | `self = false` | `check` |
| `--behaviour`, `--vectorize`, `--trace` | `behaviour`, `vectorize`, `trace` | `check` |
| `--stdlib` | `stdlib = true` | `check` |
| `--likely` | `vectorize-confidence = "likely"` | `vectorize` |
| `--min-trip N` | `vectorize-min-trip` | `vectorize`, `advise` |
| `--all` | prints allowlisted findings too | `check`, `vectorize` |

`vectorize` and `advise` read no dependency, so they accept `--dist`, `--jobs` and
`--no-introspect` and ignore them; `rank` ignores `--jobs`.

`advise`'s own flags are in [efficiency/vectorize.md](efficiency/vectorize.md#flags),
`rank`'s in [duplicates/matching.md](duplicates/matching.md#semantic-ranking-pysayme-rank),
and `peak`'s and `churn`'s in [efficiency/memory.md](efficiency/memory.md#commands).

## pytest flags

| Flag | Effect |
|---|---|
| `--pysayme` | run the gate even when paths or tests are selected |
| `--no-pysayme` | never run it |
| `-m "not pysayme"` | deselect it |
| `--pysayme-behaviour` | also gate on behavioural matches (`behaviour`) |
| `--pysayme-vectorize` | also gate on loops numpy replaces (`vectorize`) |
| `--pysayme-trace` | also trace the run and gate on repeated computation (`trace`) |
| `--pysayme-trace-only` | trace and judge without the static gate (what `check --trace` runs) |
| `--pysayme-trace-result PATH` | with `--pysayme-trace-only`, write the judgement as JSON |

## Environment variables

| Variable | Effect |
|---|---|
| `PYSAYME_CACHE` | the dependency index cache directory (default `$XDG_CACHE_HOME/pysayme`, else `~/.cache/pysayme`) |
| `PYSAYME_TRACE_<KEY>` | overrides `trace-<key>` for `pure`, `primitives`, `forwarders`, `ignore`, `output`, `children` and `memory` ([efficiency/trace.md](efficiency/trace.md#settings)) |
| `PYSAYME_TRACE_NO_JIT=1` | run numba kernels as Python under a trace ([efficiency/trace.md](efficiency/trace.md#numba-kernels)) |
| `PYSAYME_TRACE_DEBUG` | say why a spawned interpreter is not traced, or a worker's facts not written |
| `PYSAYME_ROOTS`, `PYSAYME_EXCLUDE` | override `roots` and `exclude` for which code the memory backends count as the project's, each joined by `os.pathsep` |
| `PYSAYME_CHILDREN=0` | `churn collect --no-children` |
| `PYSAYME_GIL_STALL_MS`, `PYSAYME_GIL_SAMPLE_MS`, `PYSAYME_GIL_TICK_MS` | the gil backend's stall threshold (20), sample interval (10) and heartbeat tick (1), in milliseconds ([efficiency/memory.md](efficiency/memory.md#how-the-gil-backend-counts)) |

`churn collect --python` runs a free-threaded build with `PYTHON_GIL=0`, over any value in
the caller's environment ([efficiency/memory.md](efficiency/memory.md#what-the-gil-costs)).
