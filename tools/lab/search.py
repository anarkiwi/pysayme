"""Finite MLIR transition graphs and exact bounded capability selection."""

from importlib import import_module
from itertools import chain
import json
from operator import itemgetter
import math

from . import paired, pipeline


def _state(task, functions):
    return {"observed": pipeline.observe(task, functions), "edges": {}}


def explore(task, train, depth, opt):
    """Breadth first discovery expands each distinct printed IR at most once."""
    if train["split"] != "train" or depth < 0:
        raise ValueError("exploration requires training data and nonnegative depth")
    functions = pipeline.initial(train, task)
    expected = {
        k: train["cases"][k]["expected"]
        for k in functions
        if train["cases"][k]["expected"] is not None
    }
    if not expected:
        raise ValueError(f"no labeled training projections for {task}")
    baseline, _ = pipeline.run(task, functions, [], opt)
    root = pipeline.digest(baseline)
    states = {}

    def advance(source, name):
        key, inputs = source
        outputs, ns = pipeline.run(task, inputs, [name], opt)
        dest = pipeline.digest(outputs)
        states[key]["edges"][name] = {"to": dest, "ns": ns}
        return dest, outputs

    paths = import_module("stoneburner_mlir").paths
    for _, (key, inputs) in paths(
        (root, baseline), pipeline.PASSES[task], depth, advance, key=itemgetter(0)
    ):
        if key not in states:
            states[key] = _state(task, inputs)
    return {"root": root, "depth": depth, "expected": expected, "states": states}


def _paths(graph):
    """Replay the frozen graph for offline cost changes."""

    def advance(key, name):
        return graph["states"][key]["edges"][name]["to"]

    root = graph["root"]
    names = graph["states"][root]["edges"]
    return import_module("stoneburner_mlir").paths(root, names, graph["depth"], advance)


def _explain(graph, steps, prefixes):
    """Find training witnesses for the selected capabilities' shortest arrangement."""

    def observe(case, trial):
        value = paired.observations(graph, trial)[case]
        return json.dumps(value, sort_keys=True)

    groups = {name: (name,) for name in steps}
    cases = sorted(graph["expected"])
    depth = len(steps)

    def allowed(prefix, name):
        return prefix + (name,) in prefixes

    # At most one observation per retained prefix, deletion and adjacent swap per case.
    budget = len(cases) * (len(prefixes) + 2 * depth)
    corpus = import_module("stoneburner_mlir").Corpus(
        tuple(steps), cases, observe, budget, merge_states=False
    )
    result = corpus.search(groups=groups, depth=depth, allowed=allowed, explain=True)
    if result["status"] != "matched" or list(result["candidate"]) != steps:
        raise ValueError("Stoneburner did not reproduce selected pipeline")
    return result


def _score(expected, observed):
    matched = sorted(k for k, v in expected.items() if observed[k] == v)
    unsafe = sorted(
        k for k, v in expected.items() if v is False and observed[k] is True
    )
    return {"matched": matched, "unsafe": unsafe}


def _after(graph, steps):
    return _score(graph["expected"], paired.observations(graph, steps))


def _cost(steps, weights):
    return sum(weights.get(name, 1) for name in sorted(set(steps)))


def _cover(candidates, weights):
    """Cheapest union of capabilities covering all attainable safe matches."""
    choices = {frozenset(): set()}
    for item in candidates:
        needed = frozenset(item["passes"])
        for available in list(choices):
            choices.setdefault(available | needed, set())
    for available, found in choices.items():
        for item in candidates:
            if available.issuperset(item["passes"]):
                found.update(item["matched"])
    best = min(choices, key=lambda x: (-len(choices[x]), _cost(x, weights), sorted(x)))
    return {
        "passes": sorted(best),
        "cost": _cost(best, weights),
        "matched": sorted(choices[best]),
    }


def _rank(item):
    return (-len(item["matched"]), item["cost"], len(item["passes"]), item["passes"])


def _dominates(a, b):
    return (
        all(x <= y for x, y in zip(_rank(a)[:3], _rank(b)[:3]))
        and _rank(a)[:3] != _rank(b)[:3]
    )


def _ordering(graph, best):
    """Count successful permutations by state and remaining pass multiset."""
    steps = tuple(sorted(best["passes"]))
    paths = {(graph["root"], steps): (1, set())}
    for _ in steps:
        following = {}
        for (key, remaining), (count, pairs) in paths.items():
            for step in set(remaining):
                rest = list(remaining)
                rest.remove(step)
                dest = graph["states"][key]["edges"][step]["to"], tuple(rest)
                n, possible = following.get(dest, (0, set()))
                possible.update(pairs)
                possible.update((step, later) for later in rest if later != step)
                following[dest] = n + count, possible
        paths = following
    successes, possible = 0, set()
    for (key, _), (count, pairs) in paths.items():
        score = _score(graph["expected"], graph["states"][key]["observed"])
        if score["matched"] == best["matched"] and not score["unsafe"]:
            successes += count
            possible.update(pairs)
    return {
        "count": successes,
        "before": sorted((a, b) for a, b in possible if (b, a) not in possible),
    }


def _swaps(graph, best, evidence):
    swaps = []
    for probe in evidence["probes"]:
        if probe["operation"] == "swap" and probe["case"] is not None:
            alternate = list(probe["passes"])
            score = _after(graph, alternate)
            if score["matched"] != best["matched"] or score["unsafe"]:
                swaps.append({"passes": alternate, **score})
    return swaps


def minimize(graph, weights):
    """Choose a single safe pipeline and compare with per-case selection."""
    candidates = []
    prefixes = set()
    for steps, key in _paths(graph):
        prefixes.add(steps)
        observed = graph["states"][key]["observed"]
        score = _score(graph["expected"], observed)
        if not score["unsafe"]:
            candidates.append(
                {"passes": list(steps), "cost": _cost(steps, weights), **score}
            )
    if not candidates:
        raise ValueError("no safe candidate")
    frontier = sorted(
        [b for b in candidates if not any(_dominates(a, b) for a in candidates)],
        key=_rank,
    )
    best = frontier[0]
    steps = best["passes"]
    ablations = {}
    for name in sorted(set(steps)):
        score = _after(graph, [step for step in steps if step != name])
        ablations[name] = {
            "lost": sorted(set(best["matched"]) - set(score["matched"])),
            "unsafe": score["unsafe"],
        }
    evidence = _explain(graph, steps, prefixes)
    swaps = _swaps(graph, best, evidence)
    return {
        "selected": best,
        "corpus": evidence,
        "ordering": _ordering(graph, best),
        "frontier": frontier,
        "cover": _cover(candidates, weights),
        "ablations": ablations,
        "order_witnesses": swaps,
    }


def costs(weights):
    names = set(chain.from_iterable(pipeline.PASSES.values()))
    if weights.keys() - names or any(
        not math.isfinite(v) or v <= 0 for v in weights.values()
    ):
        raise ValueError("expected finite positive costs for registered passes")
    return weights


def validate(task, plan, train, holdout, opt):
    """Replay frozen pipelines end-to-end, then check previously unseen labels."""
    if train["split"] != "train" or holdout["split"] != "holdout":
        raise ValueError("invalid validation split")
    selected = plan["selected"]
    results = {}
    for data in (train, holdout):
        functions = pipeline.initial(data, task)
        outputs, ns = pipeline.run(task, functions, selected["passes"], opt)
        observed = pipeline.observe(task, outputs)
        expected = {
            k: data["cases"][k]["expected"]
            for k in functions
            if data["cases"][k]["expected"] is not None
        }
        score = _score(expected, observed)
        if data is train and (
            score["matched"] != selected["matched"] or score["unsafe"]
        ):
            raise ValueError("composed pipeline did not reproduce training results")
        missed = [
            data["cases"][k]["location"] for k in expected if k not in score["matched"]
        ]
        excluded = [
            r["location"]
            for r in data["rejected"]
            if r["task"] == task and r["expected"] is not None
        ]
        results[data["split"]] = {
            "observed": observed,
            "elapsed_ns": ns,
            "missed": missed,
            "excluded": excluded,
            **score,
        }
    return results
