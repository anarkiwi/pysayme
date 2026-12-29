"""Finite MLIR transition graphs and exact bounded capability selection."""

from collections import deque
from itertools import chain
import math

from tqdm import tqdm

from . import pipeline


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
    states = {root: _state(task, baseline)}
    pending = deque([(root, baseline, 0)])
    with tqdm(desc=task, unit="transition") as progress:
        while pending:
            key, inputs, level = pending.popleft()
            if level == depth:
                continue
            for name in pipeline.PASSES[task]:
                outputs, ns = pipeline.run(task, inputs, [name], opt)
                dest = pipeline.digest(outputs)
                states[key]["edges"][name] = {"to": dest, "ns": ns}
                if dest not in states:
                    states[dest] = _state(task, outputs)
                    pending.append((dest, outputs, level + 1))
                progress.update()
    return {"root": root, "depth": depth, "expected": expected, "states": states}


def _paths(graph):
    """Retain labels incomparable in distinct capabilities and path length."""
    root = graph["root"]
    seen = {root: [frozenset()]}
    pending = deque([(root, ())])
    while pending:
        key, steps = pending.popleft()
        yield key, steps
        if len(steps) == graph["depth"]:
            continue
        for name, edge in sorted(graph["states"][key]["edges"].items()):
            path = steps + (name,)
            used = frozenset(path)
            dest = edge["to"]
            labels = seen.setdefault(dest, [])
            if not any(previous <= used for previous in labels):
                labels.append(used)
                pending.append((dest, path))


def _score(expected, observed):
    matched = sorted(k for k, v in expected.items() if observed[k] == v)
    unsafe = sorted(
        k for k, v in expected.items() if v is False and observed[k] is True
    )
    return {"matched": matched, "unsafe": unsafe}


def _after(graph, steps):
    state = graph["states"][graph["root"]]
    for name in steps:
        state = graph["states"][state["edges"][name]["to"]]
    return _score(graph["expected"], state["observed"])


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


def minimize(graph, weights):
    """Choose a single safe pipeline and compare with per-case selection."""
    candidates = []
    for key, steps in _paths(graph):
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
    swaps = []
    for i in range(1, len(steps)):
        alternate = steps.copy()
        alternate[i - 1], alternate[i] = alternate[i], alternate[i - 1]
        score = _after(graph, alternate)
        if score["matched"] != best["matched"] or score["unsafe"]:
            swaps.append({"passes": alternate, **score})
    return {
        "selected": best,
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
