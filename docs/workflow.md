# CI or by hand: where each check runs

pysayme has two kinds of output:
- **Gates** fail a build on a new finding. Each finding has a key that an allowlist entry,
  with a reason, can accept. A stale entry also fails, so the list only shrinks. Gates
  belong in CI.
- **Advice** ranks where to look and never fails. Run it by hand while refactoring.

The cost of a gate decides which CI job runs it.

Progress bars and syntax warnings from parsing scanned files appear only
when standard error is a terminal. Redirecting standard error preserves
diagnostics such as missing distributions and failed runs.

A gate's output is one line per finding, sorted, then its allowlist problems and
notices, and it closes with a `summary:` section: the number of findings of each kind
(library duplicates, within-project duplicates, redefined constants, behaviour matches,
vectorizable loops, and the judged runs' kinds named by their key prefix such as
`repeat:`), then of each kind of allowlist problem and notice. `pysayme check`, the pytest
gate item and the `pysayme trace` section all end with it; a run with nothing to say
prints none.

```
src/a.py:12 parse duplicates lib.io:parse (lib/io.py:40) score=0.91
src/a.py:3 LIMIT = 4096 redefines lib:LIMIT (lib/__init__.py:7)

summary:
  1 library duplicate
  1 redefined constant
  1 stale allowlist entry
```

## Every check at a glance

| Check | Family | How it runs | Fails | Cost | Where |
|---|---|---|---|---|---|
| copies, inlining, constants, self-join | [duplicates](duplicates/README.md) | static; imports dependencies' public modules in a child | yes | indexes cached; warm runs take seconds | every commit |
| `vectorize` | [efficiency](efficiency/vectorize.md) | static | yes | about as cheap as parsing | every commit |
| `behaviour` | [duplicates](duplicates/behaviour.md) | runs project and dependency callables on probes | yes | slow; executes dependency code | release or scheduled job |
| trace | [efficiency](efficiency/trace.md) | runs the tests traced | yes | digests every traced array | a CI job on chosen tests |
| `churn gate` | [efficiency](efficiency/memory.md#a-regression-gate) | compares facts from two runs | yes, on regression | one measured run per side | a PR job with a baseline from `main` |
| memory verdicts (`churn verdicts`) | [efficiency](efficiency/memory.md#verdicts-findings-a-gate-fails-on) | judges saved arrays, copies and probes facts against the allowlist | yes | arrays about 2x; probes rerun tests | scheduled job |
| `rank` | duplicates | static | never | the index, then a sparse product | by hand |
| `advise`, `advise --profile` | efficiency | static, or a cProfile file | never | as cheap as parsing | by hand |
| `peak`, `peak --floor` | efficiency | runs the tests under `tracemalloc`, then focuses on the highest resident peak | never | survey plus one rerun by default | by hand |
| `churn collect`, `churn report` | efficiency | runs the tests under one backend; judges facts | never | depends on the backend | by hand |
| GIL stalls and waits (`churn collect --backend gil`) | [efficiency](efficiency/memory.md#how-the-gil-backend-counts) | runs the tests beside a heartbeat thread that samples every thread | never; `churn gate` on regression | a thread wake per millisecond; `/proc` reads per thread every 10 ms | by hand, or a scheduled job through `churn gate` |
| GIL waits from outside (`churn collect --backend gil --sampler py-spy`) | [efficiency](efficiency/memory.md#the-py-spy-sampler) | py-spy starts pytest and reads its stacks; `/proc` gives each thread's state | never; `churn gate` on regression against a py-spy baseline | py-spy reading memory and `/proc` reads per thread every 10 ms; ptrace; no xdist | by hand |
| GIL cost (`churn collect --backend gil --python 3.14t`, `churn report A B`) | [efficiency](efficiency/memory.md#what-the-gil-costs) | runs the tests on a free-threaded build and joins each test's wall time with a GIL run's | never | an environment uv makes under the project, then a second run of the tests | by hand, or a scheduled job |
| `churn diff` | efficiency | compares two facts files | never | reads two files | CI, as input to your own thresholds |
| `tools/*.py` | both | explains one finding or one run | never | one pair, function or run | by hand |

## Reports for selected tests

```sh
pysayme advise --reached-by tests/test_io.py::test_decode
pysayme check --reached-by tests/test_io.py --reached-by tests/test_parse.py
pysayme churn report saved.jsonl --reached-by tests/test_io.py
```

`check`, `advise`, `vectorize`, `rank` and `churn report` accept repeated
pytest paths or node IDs relative to the config directory. This runs pytest.
PySayMe observes Python lines during test execution, including fixtures,
in the pytest process and xdist workers. Collection and separately launched
children are outside that scope. A failed selection or test run exits 2.

Function findings require a reached function. For a local duplicate either
side may be reached. Loop and site findings require their source line to
execute. Filtering precedes ranking. Partial static checks skip stale-entry
and unchecked-file audits. With `--trace`, the trace reruns the selected tests.

For saved reports, use the same checkout and configuration that produced
the facts. The filter selects sites and functions, keeping their original
aggregate measurements. To measure only those tests, select them at collection
with `pysayme churn collect --facts subset.jsonl -- tests/test_io.py` or
`pysayme peak -- tests/test_io.py`.

## In CI

### Every commit

The pytest plugin adds one `pyproject.toml::pysayme` item to a full run. With
`vectorize = true`, the item also fails on loops that numpy replaces:

```toml
[tool.pysayme]
roots = ["src", "tests"]
vectorize = true
```

```
pytest -n auto
```

The item runs once under pytest-xdist, with one worker's share of CPUs and memory.
Dependency indexes are cached in `$PYSAYME_CACHE`, else `$XDG_CACHE_HOME/pysayme`, else
`~/.cache/pysayme`. Keep that directory between CI runs so that only changed dependencies
are reindexed. On GitHub Actions, before the step that runs the gate:

```yaml
- uses: actions/cache@v6
  with:
    path: ~/.cache/pysayme
    key: pysayme-${{ runner.os }}-${{ hashFiles('pyproject.toml', 'uv.lock') }}
    restore-keys: pysayme-${{ runner.os }}-
```

An index is keyed by its distribution's files, so a restored directory that is out of
date costs only the changed distributions. A gate run by `docker run` needs the
directory mounted from the runner (`-v "$HOME/.cache/pysayme:/root/.cache/pysayme"`)
for the same step to cache it.

### A trace job

Tracing slows every traced test, so trace a set of tests that represents the main
pipelines, not the whole suite:

```toml
[tool.pysayme]
trace-pytest-args = ["-m", "traced"]
```

```
pysayme check --trace          # the static gate, then the marked tests traced
```

Or leave `trace` off and add `--pysayme-trace` to one CI job's pytest command. See
[efficiency/trace.md](efficiency/trace.md#keeping-ci-cost-down).

### A release or scheduled job

`behaviour` runs dependency code on generated inputs, and it is slow. Run it before a
release or on a schedule:

```
pysayme check --behaviour      # or: pytest --pysayme-behaviour
```

### A memory regression job

Record a baseline on `main`, with its run-to-run noise, and keep the file as an artifact.
Compare each PR against it:

```
pysayme churn collect --repeat 2 --backend memray --facts main.jsonl -- tests  # on main
pysayme churn collect --backend memray --facts pr.jsonl -- tests               # on the PR
pysayme churn gate main.jsonl pr.jsonl --policy gate.toml
```

`churn gate` exits 1 when growth above a shared measure’s baseline maximum meets
both limits and exceeds any noise measured on the PR.
Memray judges functions and tests. Allocation lines help explain failures. To
apply thresholds of your own, run `churn diff` and read its JSON lines. See
[efficiency/memory.md](efficiency/memory.md#comparing-runs).

### Memory verdicts

The arrays, copies and probes backends' findings (`narrow:`, `replica:`, `broadcast:`, `retain:`,
`astype:`, `array:`, `void:`, `partial:`) use the allowlist. `churn verdicts` fails on them:

```bash
pysayme churn collect --backend arrays --facts f.jsonl -- -n 4 tests
pysayme churn collect --backend probes --append --facts f.jsonl -- -n 4 tests
pysayme churn verdicts f.jsonl --policy p.toml
```

It exits 1 on a new finding, a stale entry or an entry without a reason, and 2 when the
files lack judgeable memory facts or a probe died. `gate.check_facts` is the same judgement as an API.

The [probes backend](efficiency/probes.md) reruns each test once for every change it makes, so collect its facts on
a schedule.

### A cross-repository survey

`pysayme org OWNER` reads every repository's default branch through the GitHub CLI and
imports nothing, so a scheduled job can run it and keep the report as an artifact. Its
group count is the number to watch
([duplicates/organization.md](duplicates/organization.md)):

```
pysayme org OWNER --report shared.json
```

## Interactive tools

### Finding what to change

- `pysayme rank --top 3` lists dependency functions that resemble a project function
  written in a different shape. Its features are names, literals and expression subtrees
  ([duplicates/matching.md](duplicates/matching.md#semantic-ranking-pysayme-rank)).
- `pysayme advise` ranks loops to vectorize, spread over cores, JIT, or fix as an O(n^2)
  pattern. `--profile out.prof` ranks them by measured time
  ([efficiency/vectorize.md](efficiency/vectorize.md)).
- `pysayme peak` ranks calls by the memory they held beyond their inputs and result. It
  names the lines live at each peak.
- `pysayme churn collect` and `churn report` show allocation volume, array widths,
  replicas, and arrays that change nothing downstream
  ([efficiency/memory.md](efficiency/memory.md)).

### Explaining a finding

| Tool | Shows |
|---|---|
| `tools/explain_pair.py "a.py:f -> b.py:g"` | why the self-join keeps or drops a pair: sizes, Jaccard, calls between the sides, the shared-callee cut |
| `tools/explain_pair.py "a.py:f -> pkg.mod:g" --library DIR` | a library pair's scores with and without the shingles the two share only by calling different [known callees](duplicates/matching.md#known-callees) |
| `tools/gate_history.py REPO COMMIT DEST` | writes a project as it was before a commit, under that commit's pysayme settings without its allowlist, and prints the functions the commit removed or changed |
| `tools/vectorize_forms.py FILE [--apply]` | a module's vectorize findings with no project or allowlist, or the module with each loop replaced by its numpy form |
| `tools/explain_behaviour.py "a.py:f -> module:g"` | why behaviour mode keeps or drops a function: each probe's inputs, both outputs, whether their digests agree |
| `tools/corpus_pair.py DEST BASE [--defs] path.py:qualname ...` | copies functions out of a checkout into the judged-pair corpus (`tests/corpus`), each under its qualified name, with the imports that name what they call (`--defs`: and stubs of a library module's own definitions) |
| `tools/corpus_scores.py [CORPUS]` | the corpus's library pairs as a table: the verdict, the known callees each side names, and the score with and without the [callee rule](duplicates/matching.md#known-callees) |

### Developing pysayme

| Tool | Shows |
|---|---|
| `tools/compare_reports.py OLD_SRC NEW_SRC PROJECT [--json OUT]` | keys only one source tree reports on a project, the allowlist entries each leaves stale, and the newer tree's notices; `--json` keeps both reports |
| `tools/trace_workers.py TRACE.jsonl ...` | runs a pysayme command and records every worker-pool task as JSON lines |
| `tools/compare_traces.py RUN1.jsonl RUN2.jsonl` | tasks whose results differ between recorded runs |
| `tools/replay_child.py TRACE.jsonl PID` | reruns, in order, the tasks one child ran |
| `tools/trace_figure.py TRACE.jsonl PHASE BUDGET OUT.png` | each task's child memory before the task, and the task's outcome |
| `tools/coverage_floor.py [coverage.json]` | modules whose own test coverage is under the floor, from `pytest --cov-report=json` (run with `uv sync --group dev --group arrays`) |
| `tools/import_cost.py MODULE ... [--after pytest]` | the seconds a fresh interpreter takes to import each module, the modules it loads, and whether numpy, scipy or torch are among them |
