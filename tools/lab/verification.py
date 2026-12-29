"""Compare frozen representation forecasts with independent lowering outcomes."""

from . import discovery


def _predicted(before, plan, enabled):
    for point in plan["frontier"]:
        if set(point["capabilities"]) == enabled:
            return set(point["loops"]), "frontier"
    return {
        key
        for key, loop in before["loops"].items()
        if not loop["accepted"]
        and any(
            item["needs"] and not item["barriers"] and enabled.issuperset(item["needs"])
            for item in loop["rejected"].values()
        )
    }, "requirements"


def compare(before, plan, holdout, enabled):
    old = before["loops"]
    new = discovery.inventory(holdout, before["projects"])
    if old.keys() != new.keys():
        raise ValueError("different loop inventory, replay the same facts")
    predicted, source = _predicted(before, plan, enabled)
    gained, lost = set(), {}
    for key, loop in old.items():
        prior, current = set(loop["accepted"]), set(new[key]["accepted"])
        if (prior | loop["rejected"].keys()) != (current | new[key]["rejected"].keys()):
            raise ValueError("different projection inventory")
        if not prior and current:
            gained.add(key)
        if prior - current:
            lost[key] = sorted(prior - current)
    if not predicted <= old.keys():
        raise ValueError("prediction outside baseline inventory")
    hits = len(predicted & gained)
    return {
        "capabilities": sorted(enabled),
        "source": source,
        "projects": before["projects"],
        "total": len(old),
        "baseline": before["covered"],
        "covered": sum(bool(loop["accepted"]) for loop in new.values()),
        "predicted": sorted(predicted),
        "gained": sorted(gained),
        "false_positives": sorted(predicted - gained),
        "false_negatives": sorted(gained - predicted),
        "regressions": lost,
        "precision": hits / len(predicted) if predicted else None,
        "recall": hits / len(gained) if gained else None,
        "locations": {k: old[k]["location"] for k in predicted | gained | lost.keys()},
    }


def failures(data):
    for field in ("false_positives", "false_negatives", "regressions"):
        for key in data[field]:
            yield f"{field} — {data['locations'][key]} ({key})"


def lines(data):
    yield "## Prediction verification"
    yield ""
    yield "Enabled index capabilities — " + ", ".join(data["capabilities"]) + "."
    yield (
        f"Of {data['total']} loops, {data['baseline']} originally had a projection "
        f"and {data['covered']} do now."
    )
    yield ""
    yield f"- Predicted gains — {len(data['predicted'])}"
    yield f"- Observed gains — {len(data['gained'])}"
    for key in ("false_positives", "false_negatives", "regressions"):
        yield f"- {key.replace('_',' ').capitalize()} — {len(data[key])}"
    for metric in ("precision", "recall"):
        value = data[metric]
        score = "undefined" if value is None else f"{value:.2%}"
        yield f"- {metric.title()} — {score}"
    yield ""
    for reason in failures(data):
        yield "- " + reason
    yield ""
