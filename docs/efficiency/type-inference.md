# Type inference for scalar loop analysis

**Recommendation** — Use direct parameter annotations first for advisory
analysis. Evaluate Pyright for a long-running analysis service if a project
needs richer facts. Keep the default gate independent of a type checker.
Mypy is the strongest Python-only option tested for batch coverage.

## Results

The [scalar invariant trial](xdsl.md#scalar-invariant-trial) found 29 eligible
loops among 2,899. We queried the same 1,179 unresolved variable reads across
459 package files. Each row adds one source of type information to that
baseline. Only an inferred `int` makes an additional read eligible.

| Source | Integer reads | Arrays | With dtype | Eligible loops | New expressions | Loops with new expressions |
|---|---:|---:|---:|---:|---:|---:|
| Direct parameter annotations | 86 | — | — | 43 | 5 | 5 |
| Astroid | 43 | 108 | 0 | 34 | 2 | 1 |
| mypy | 203 | 254 | 93 | 62 | 12 | 8 |
| Pyright | 217 | 278 | 129 | 66 | 17 | 10 |

Arrays include those with a recovered dtype. The annotation control only checks
bare scalar annotations. Counts measure the adapters' coverage. There is no
ground truth for every read in the corpus. Missing third-party stubs, type
aliases and project configuration can all change these results.

| Source | sigmfalyzer loops | tactira-torchsig loops | pysayme loops | Cold inference s | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Existing analysis | 15 | 14 | 0 | — | — |
| Direct annotations | 23 | 20 | 0 | 1.02 | 72 |
| Astroid | 19 | 15 | 0 | 11.56 | 343 |
| mypy | 39 | 23 | 0 | 43.69 | 598 |
| Pyright | 41 | 24 | 1 | 47.72 | 72 client, 2,041 server |

Cold inference sums one fresh process per project, including adapter imports,
startup and queries. It excludes snapshot creation and the shared AST scans.
Peak is the largest Linux process high-water mark observed across projects.
The Pyright child figure uses the maximum child RSS, which also accounts for Git
children. The peaks need not coincide. Treat these single-run timings as indicative.

### Which results mattered?

Source review of all 17 candidates found small arithmetic expressions.
Pyright included every other backend's candidate. Mypy also admitted one
loop Pyright missed, in `sigmfalyzer/droneid_turbo.py:620`, where the
index calculation varies by iteration.

- Direct annotations capture `width - 1` in the shift-register loop at
  `tactira_torchsig/hardware/droneframes.py:350`.
- Mypy and Pyright recover the bound `low + size` in
  `sigmfalyzer/gfsk_probe.py:198`. The existing scalar trial misses the
  unpacked assignment to `low`.
- Pyright adds `opens - 3` after a generator delegation and a null check
  in `sigmfalyzer/lora.py:1329`.
- Four more Pyright expressions belong to one loop at
  `tactira_torchsig/transforms/functional.py:776`. They include nested
  subexpressions and depend on an unannotated parameter with an integer
  default. A caller can supply a different type.

These are research candidates. Nested expressions are counted separately
and an invariant may be cheap, unreachable or unsafe to evaluate before a
loop. An annotation also admits subclasses with overloaded operations.
No new diagnostic is enabled. Even the largest result covers just 2.3% of
all loops. Improving support for non-range iterators, control flow and array
operations would address restrictions that a type checker alone cannot lift.

## Method and controls

[The runner](../../tools/type_trial.py) copies regular Python sources from each
pinned Git archive into a temporary project. It considers unresolved reads
in the existing straight-line slices, subject to the scope's single-binding
and shadowing checks. Queries use a relative path, one-based line and zero-based
UTF-8 byte column. Each backend runs once per project. A second AST pass uses
the returned facts at the same locations. Unknown or mixed results cannot
enable a candidate. The tools do not run the packages' test suites or load
their project settings.

- [Annotations](../../tools/infer_annotations.py) checks parameter syntax within
  each lexical scope, assuming ordinary builtin names.
- [Astroid 4.4.1](../../tools/infer_astroid.py) builds a source cache and checks
  agreement among inferred values. It works well for simple concrete values
  but returned 844 unknowns here. Run it in a separate process because the
  cache is global.
- [Mypy 2.5.0](../../tools/infer_mypy.py) uses internal build and expression
  APIs with untyped function checking, NumPy import following and normal stub
  handling. It skips other external implementation sources. Pin the version
  because these APIs can change.
- [Pyright 1.1.414](../../tools/infer_pyright.py) opens files in a single
  [type server](https://github.com/microsoft/pyright/blob/main/docs/type-server.md)
  per project and queries computed types in one snapshot. The adapter converts
  byte offsets to UTF-16, resolves common NumPy scalar aliases and recognizes
  precision parameters from the installed stubs.

[The fixture](../../tests/test_type_trial.py) checks imported helper returns,
Unicode columns, literals, booleans, mixed unions, unknown values, bare and
typed arrays, and a NumPy constructor. Mypy and Pyright matched the expected
categories at all 11 reads, including complex64 and float32. Astroid identified
the constructor's array without a dtype and resolved the imported helper.

Changing the helper's return from integer to float updated the caller in all
three adapters. On this small fixture a live Pyright server took 0.028 s.
Astroid rebuilt in 0.087 s and the mypy adapter rebuilt in 2.57 s. These last
two adapters run batch analyses. The test does not measure mypy daemon performance.

## Reproduction

Use the [AST control checkouts](xdsl.md#ast-control) and CPython 3.13.18 with
NumPy 2.5.5. Node 24.19.0 was used for Pyright. From the repository root,
install the experiment tools into a development environment.

```sh
uv sync --group dev
uv pip install mypy==2.5.0 python-lsp-jsonrpc==1.1.2
npm install --prefix .work --ignore-scripts --no-audit --no-fund pyright-typeserver@1.1.414
export PATH="$PWD/.venv/bin:$PWD/.work/node_modules/.bin:$PATH"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
pytest -n auto --dist=worksteal --no-cov tests/test_type_trial.py
for backend in annotations astroid mypy pyright; do
    python tools/type_trial.py "$SIGMFALYZER" sigmfalyzer --revision a08f329232e00da5563a6018768bb14309ba0501 --backend "$backend"
    python tools/type_trial.py "$TORCHSIG" tactira_torchsig --revision 358d2cbee81de7c69ed4d85fbc4777f9e4ad035b --backend "$backend"
    python tools/type_trial.py . src/pysayme --revision 006b69f604f9e51103f7d1b01a9d326bb333f0fa --backend "$backend"
done
```

Each run prints a JSON report with normalized type counts, extra loop locations,
candidate expressions, elapsed inference time and peak memory. Only the Pyright
adapter needs Node. No adapter is a runtime dependency of PySayMe.
