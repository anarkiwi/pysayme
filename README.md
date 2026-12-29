# pysayme

Manage agentic code bloat in Python projects. pysayme fails a pytest run on new
findings, each keyed for an allowlist entry that must give a reason, and it ranks
refactoring advice that never fails. It covers two families:

- **Duplicates**: project code that copies or inlines a function or constant its
  installed dependencies already export, or another project function. Matching
  compares normalized AST structure, so renamed copies still match. Behaviour mode
  also runs both sides on the same inputs to catch copies written in another shape.
- **Efficiency**: wasted computation and memory. This includes loops over arrays that
  numpy replaces, the same work computed twice on identical input during the test run,
  and memory that a call holds, churns, or keeps wider or more replicated than needed.

## Install

```
pip install pysayme            # memray backend: 'pysayme[churn]'; py-spy sampler: 'pysayme[gil]'
```

## Quick start

```toml
[tool.pysayme]
roots = ["src", "tests"]
vectorize = true

[tool.pysayme.allow]
"src/app/util.py:runs -> somelib.masks:runs" = "why this copy is deliberate"
```

A full `pytest` run then includes one `pyproject.toml::pysayme` item. The item fails on
new duplicates, on loops that numpy replaces, and on allowlist entries that are stale or
have no reason.

## Commands

| Command | Family | Fails | |
|---|---|---|---|
| `pysayme check` | duplicates (`--vectorize`, `--trace`, `--behaviour` add more) | yes | the gate outside pytest |
| `pysayme vectorize` | efficiency | yes | loops numpy replaces |
| `pysayme churn gate A B` | efficiency | yes | a memory or GIL regression between two runs |
| `pysayme churn verdicts F` | efficiency | yes | new memory findings against the allowlist |
| [`pysayme org OWNER`](docs/duplicates/organization.md) | duplicates | no | shared Python bodies across GitHub repositories |
| `pysayme rank` | duplicates | no | look-alikes written in another shape |
| `pysayme advise` | efficiency | no | loops worth vectorizing, parallelizing or JIT-compiling; GIL-bound thread pools |
| [`pysayme retention module:callable`](docs/efficiency/memory.md#retention-across-distinct-inputs) | efficiency | no | live allocations growing across calls |
| `pysayme peak` | efficiency | no | calls ranked by peak memory |
| `pysayme churn collect` / `report` / `diff` | efficiency | no | memory and GIL facts, judged by a policy |

## Docs

- [docs/workflow.md](docs/workflow.md): which checks to run in CI and which by hand
- [docs/configuration.md](docs/configuration.md): every `[tool.pysayme]` key and pytest flag
- [docs/duplicates/](docs/duplicates/README.md): duplicate-code detection
  - [matching.md](docs/duplicates/matching.md): shape matching, scope and the allowlist
  - [behaviour.md](docs/duplicates/behaviour.md): behavioural fingerprinting
  - [validation.md](docs/duplicates/validation.md): results on real projects
- [docs/efficiency/](docs/efficiency/README.md): computational and memory efficiency
  - [vectorize.md](docs/efficiency/vectorize.md): `vectorize` and `advise`
  - [trace.md](docs/efficiency/trace.md): repeated computation in a test run
  - [memory.md](docs/efficiency/memory.md): `peak` and `churn` facts: memory and the GIL
  - [validation.md](docs/efficiency/validation.md): measurements on real projects
- [docs/releasing.md](docs/releasing.md): pysayme's own CI and PyPI publishing

## License

Apache-2.0
