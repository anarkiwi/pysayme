"""Persist search decisions, replay them on holdout and attribute lost matches."""

from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import json

from . import discovery, paired, pipeline, projections, search, verification


def read(work, name):
    return json.loads((work / f"{name}.json").read_text(encoding="utf-8"))


def _save(work, name, data):
    (work / f"{name}.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _id(data):
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def explore(work, depth, opt):
    train = read(work, "train")
    labeled = {
        row["task"] for row in train["cases"].values() if row["expected"] is not None
    }
    if not labeled:
        raise ValueError("no labeled training projections")
    graphs = {
        task: search.explore(task, train, depth, opt)
        for task in projections.KINDS
        if task in labeled
    }
    _save(
        work,
        "graphs",
        {
            "input": _id(train),
            "registry": pipeline.PASSES,
            "stoneburner": version("stoneburner-mlir"),
            "graphs": graphs,
            "version": pipeline.version(opt),
        },
    )
    return {task: len(graph["states"]) for task, graph in graphs.items()}


def minimize(work, costs):
    data = read(work, "graphs")
    weights = search.costs(costs)
    if data["registry"] != pipeline.PASSES:
        raise ValueError("pass registry changed, rerun explore")
    if data.get("stoneburner") != version("stoneburner-mlir"):
        raise ValueError("Stoneburner changed, rerun explore")
    plans = {}
    for task, graph in data["graphs"].items():
        plan = search.minimize(graph, weights)
        steps = plan["selected"]["passes"]
        context = {k: data[k] for k in ("version", "stoneburner", "input")}
        context.update(
            graph=_id(graph),
            evaluator=sha256(Path(paired.__file__).read_bytes()).hexdigest(),
        )
        directory = work / "studies" / task / _id([context, steps])
        plan["paired"] = paired.compare(directory, task, graph, steps, context)
        plan["study"] = str(directory.relative_to(work))
        plans[task] = plan
    _save(
        work,
        "plans",
        {
            "input": data["input"],
            "graphs": _id(data),
            "version": data["version"],
            "weights": weights,
            "plans": plans,
        },
    )
    return {task: plan["selected"]["passes"] for task, plan in plans.items()}


def validate(work, opt):
    data = read(work, "plans")
    train = read(work, "train")
    if _id(train) != data["input"]:
        raise ValueError("training inputs changed, rerun explore and minimize")
    if pipeline.version(opt) != data["version"]:
        raise ValueError("MLIR version changed")
    holdout = read(work, "holdout")
    results = {
        task: search.validate(task, plan, train, holdout, opt)
        for task, plan in data["plans"].items()
    }
    failures = [
        name
        for split in (train, holdout)
        for name, ok in split["checks"].items()
        if not ok
    ]
    for split in (train, holdout):
        for case in (*split["cases"].values(), *split["rejected"]):
            if case["expected"] is not None and case["task"] not in results:
                failures.append(case["location"])
    for splits in results.values():
        for result in splits.values():
            failures.extend(result["missed"] + result["excluded"])
    _save(
        work,
        "validation",
        {
            "plans": _id(data),
            "holdout": _id(holdout),
            "results": results,
            "failures": failures,
        },
    )
    return {"failures": failures}


def _training_lines(plan, train):
    evidence, changes = plan["corpus"], plan["paired"]
    locations = [train["cases"][key]["location"] for key in evidence["witnesses"]]
    yield "Stoneburner training witnesses — " + ", ".join(locations) + "."
    yield ""
    yield (
        f"Compared with the empty pipeline, matches gained — {len(changes['improved'])}. "
        f"Matches lost — {len(changes['regressed'])}."
    )
    yield ""
    for example in evidence["counterexamples"]:
        steps = " → ".join(example["passes"]) or "empty pipeline"
        location = train["cases"][example["case"]]["location"]
        yield f"- `{location}` distinguishes the selected pipeline from {steps}."
    for key in changes["regressed"]:
        yield f"- Lost baseline match at `{train['cases'][key]['location']}`."
    yield ""


def _task_lines(task, graph, plan, results, train):
    selected = plan["selected"]
    states = graph["states"]
    transitions = sum(len(s["edges"]) for s in states.values())
    yield f"## {task.title()}"
    yield ""
    yield (
        f"Explored {len(states)} distinct states and {transitions} transitions "
        f"through depth {graph['depth']}."
    )
    yield ""
    yield "Selected " + (" → ".join(selected["passes"]) or "the empty pipeline")
    yield ""
    yield from _training_lines(plan, train)
    for split, score in results.items():
        hits = len(score["matched"])
        total = hits + len(score["missed"]) + len(score["excluded"])
        line = f"- {split} matched {hits}/{total} objectives"
        if task == "affine":
            line += f" with {len(score['unsafe'])} forbidden parallelizations"
        yield line + "."
    yield ""
    yield (
        f"Selected capability cost {selected['cost']}. "
        f"Per-case cover cost {plan['cover']['cost']}."
    )
    yield ""
    ordering = plan["ordering"]
    yield f"Orders preserving the same matches with these steps — {ordering['count']}."
    for left, right in ordering["before"]:
        yield f"- `{left}` precedes `{right}` in every such order."
    yield ""
    for name, capability in pipeline.PASSES[task].items():
        if name not in plan["ablations"]:
            yield f"- No evidence to require {capability} (`{name}`) in the selected pipeline."
            continue
        ablation = plan["ablations"][name]
        lost = [train["cases"][k]["location"] for k in ablation["lost"]]
        yield (
            f"- Removing `{name}` ({capability}) loses {len(lost)} "
            f"of {len(selected['matched'])} training matches. " + ", ".join(lost)
        )
    needs = Counter(
        feature
        for k in selected["matched"]
        for feature in train["cases"][k]["requires"]
    )
    for feature, count in sorted(needs.items()):
        yield f"- Training matches requiring {feature} — {count}."
    for witness in plan["order_witnesses"]:
        path = " → ".join(witness["passes"])
        lost = sorted(set(selected["matched"]) - set(witness["matched"]))
        locations = ", ".join(train["cases"][k]["location"] for k in lost)
        yield f"- Reordering to {path} loses {locations}."
    yield ""


def _judgments(holdout, results):
    for key, case in holdout["cases"].items():
        if "label_reason" in case:
            observed = (
                results.get(case["task"], {}).get("holdout", {}).get("observed", {})
            )
            yield case, observed.get(key, "unscored")
    for case in holdout["rejected"]:
        if "label_reason" in case:
            yield case, "excluded — " + case["reason"]


def diagnose(work, projects):
    holdout = read(work, "holdout")
    data = discovery.diagnose(holdout, projects)
    _save(work, "diagnosis", {"input": _id(holdout), **data})
    return {
        "loops": len(data["loops"]),
        "covered": data["covered"],
        "clusters": len(data["clusters"]),
    }


def _diagnosis(work, holdout):
    data = read(work, "diagnosis")
    if data["input"] != _id(holdout):
        raise ValueError("stale diagnosis, rerun diagnose")
    return data


def recommend(work, costs):
    data = _diagnosis(work, read(work, "holdout"))
    plan = discovery.recommend(data, costs)
    _save(work, "recommendations", {"input": _id(data), **plan})
    return {
        "frontier": [
            {k: v for k, v in point.items() if k != "loops"}
            for point in plan["frontier"]
        ]
    }


def verify(work, baseline):
    prior = read(baseline, "holdout")
    data = _diagnosis(baseline, prior)
    plan = read(baseline, "recommendations")
    if plan["input"] != _id(data):
        raise ValueError("stale baseline recommendations")
    holdout = read(work, "holdout")
    old, new = set(prior.get("extensions", [])), set(holdout["extensions"])
    if not old < new:
        raise ValueError("verification requires additional capabilities")
    result = verification.compare(data, plan, holdout, new - old)
    _save(
        work, "verification", {"input": _id(holdout), "forecast": _id(plan), **result}
    )
    return {
        "predicted": len(result["predicted"]),
        "gained": len(result["gained"]),
        "failures": list(verification.failures(result)),
    }


def _opportunities(work, holdout):
    if (work / "recommendations.json").exists():
        data = _diagnosis(work, holdout)
        plan = read(work, "recommendations")
        if plan["input"] != _id(data):
            raise ValueError("stale recommendations, rerun recommend")
        yield from discovery.lines(data, plan)


def _write_report(work, lines, failures):
    path = work / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(path), "failures": failures}


def report(work):
    holdout = read(work, "holdout")
    opportunities = list(_opportunities(work, holdout))
    failures = []
    if (work / "verification.json").exists():
        result = read(work, "verification")
        if result["input"] != _id(holdout):
            raise ValueError("stale verification, rerun verify")
        opportunities.extend(verification.lines(result))
        failures.extend(verification.failures(result))
    if opportunities and not (work / "validation.json").exists():
        return _write_report(
            work, ["# Compiler experiment", "", *opportunities], failures
        )
    lines, missed = _validation_lines(work)
    return _write_report(work, lines + opportunities, failures + missed)


def _validation_lines(work):
    train, holdout, graphs, plans, validation = (
        read(work, name)
        for name in ("train", "holdout", "graphs", "plans", "validation")
    )
    if (
        _id(graphs) != plans["graphs"]
        or _id(plans) != validation["plans"]
        or _id(train) != plans["input"]
        or _id(holdout) != validation["holdout"]
    ):
        raise ValueError("stale experiment artifacts")
    lines = [
        "# Compiler experiment",
        "",
        graphs["version"].splitlines()[0],
        f"Stoneburner MLIR {graphs['stoneburner']}",
        "",
        "These recommendations apply only to the labeled projections. "
        "They cannot prove safe Python rewrites.",
        "",
    ]
    for task, plan in plans["plans"].items():
        lines.extend(
            _task_lines(
                task, graphs["graphs"][task], plan, validation["results"][task], train
            )
        )
    judgments = list(_judgments(holdout, validation["results"]))
    if judgments:
        lines.extend(["## Application judgments", ""])
        for case, outcome in judgments:
            lines.append(
                f"- `{case['location']}` ({case['task']}) expected `{case['expected']}`, "
                f"observed `{outcome}`. {case['label_reason']}"
            )
        lines.append("")
    checks = {**train["checks"], **holdout["checks"]}
    lines.extend(
        [
            "## Coverage",
            "",
            f"Whole-program scanner checks passed {sum(checks.values())}/{len(checks)}.",
            "",
        ]
    )
    for data in (train, holdout):
        reasons = Counter((item["task"], item["reason"]) for item in data["rejected"])
        lines.append(f"### {data['split'].title()} projections")
        lines.append("")
        accepted = Counter(c["task"] for c in data["cases"].values())
        rejected = Counter(c["task"] for c in data["rejected"])
        for task in projections.KINDS:
            lines.append(
                f"- {task} accepted {accepted[task]}/{accepted[task]+rejected[task]}"
            )
        lines.extend(["", "Exclusions by first blocker"])
        lines.append("")
        lines.extend(
            f"- {n} {task} — {reason}" for (task, reason), n in reasons.most_common()
        )
        lines.append("")
    if validation["failures"]:
        lines.extend(
            ["## Failed expectations", "", *("- " + s for s in validation["failures"])]
        )
    return lines, validation["failures"]
