# Duplicate code

These docs cover code that duplicates a dependency or other project code: a copy, an
inlined body, a redefined constant, or a function that computes what a library
callable computes. [docs/efficiency/](../efficiency/) covers repeated or wasteful
computation and memory at runtime, not copied code.

A gate finding fails `pysayme check` (exit 1) and the pytest plugin's gate item unless
an [allowlist](matching.md#allowlist) entry gives a reason. A research aid prints leads
and never fails. Which to run in CI and which interactively is in
[workflow.md](../workflow.md).

| Mode | Finds | Role | Executes code | Cost | Details |
|---|---|---|---|---|---|
| Shape match | project function that is a copy of, or inlines, a public dependency function | gate, always on | dependency imports in children (`introspect`, off with `--no-introspect`) | per-distribution index, cached until the dependency changes | [matching.md](matching.md#function-matching) |
| Self-join | two project functions that copy or inline each other | gate, on by default (`self = true`) | no | rides on the project index | [matching.md](matching.md#project-self-join) |
| Constants | module constant equal to a public dependency constant | gate, always on | no | indexed with functions | [matching.md](matching.md#constant-matching) |
| Behaviour | project function whose outputs equal a dependency callable's on probe inputs, compiled callables included | gate, opt-in (`behaviour = true`, `--behaviour`, `--pysayme-behaviour`) | yes: dependency and project functions, in spawned children with time and memory limits | slow: library fingerprints cached, project functions rerun every time | [behaviour.md](behaviour.md) |
| `pysayme rank` | semantic look-alikes written in a different shape, by TF-IDF cosine | research aid, exits 0 | dependency imports, as shape match | sparse products over the index | [matching.md](matching.md#semantic-ranking-pysayme-rank) |

Shared machinery: which distributions each file is compared against
([dependency scope](matching.md#dependency-scope)), the import path a finding is
reported under ([public names](matching.md#public-names)), reasons required for
narrowing the check ([narrowings](matching.md#narrowings-and-unchecked-code)), and
how work is split across CPUs and xdist workers
([parallelism](matching.md#parallelism)).

`tools/explain_pair.py` and `tools/explain_behaviour.py` explain why one pair is kept or
dropped ([workflow.md](../workflow.md#explaining-a-finding)).

[validation.md](validation.md) records findings and run times on real projects, for
shape matching and for [behaviour mode](validation.md#behavioural-fingerprinting).
