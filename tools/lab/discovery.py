"""Group rejected projections by prerequisite set and retain source witnesses."""

from collections import Counter, defaultdict

from . import frontier, store


def _candidate(item):
    return (
        item["needs"]
        and not item["barriers"]
        and "integer operand evidence" not in item["needs"]
    )


def inventory(data, projects):
    rows = [*data["cases"].values(), *data["rejected"]]
    if set(projects) - {r["location"].split("/")[0] for r in rows}:
        raise ValueError("unknown project in holdout")
    loops = {}
    for row in rows:
        if projects and row["location"].split("/")[0] not in projects:
            continue
        key = f"{row['program']}:{row['op']}"
        loop = loops.setdefault(
            key, {"location": row["location"], "accepted": [], "rejected": {}}
        )
        task = row["task"]
        if "slices" in row:
            loop["slices"] = row["slices"]
        if "direct" in row:
            loop["direct"] = row["direct"]
        if "reason" in row:
            if "needs" not in row or "barriers" not in row:
                raise ValueError("missing structural evidence, rerun lower")
            loop["rejected"][task] = {
                k: row[k] for k in ("needs", "barriers", "reason")
            }
        else:
            loop["accepted"].append(task)
    return loops


def _fold_review(loops):
    """Partition supported array and sequence candidates by first exclusion."""
    outcomes = defaultdict(list)
    for key, loop in loops.items():
        evidence = loop.get("direct", {})
        if evidence.get("source") not in ("array", "sequence"):
            continue
        tags = evidence["effects"]
        if "reduction pattern" not in tags or "unsupported graph" in tags:
            continue
        if "fold" in loop["accepted"]:
            outcomes["accepted"].append(key)
        elif "fold" in loop["rejected"]:
            outcomes[loop["rejected"]["fold"]["reason"]].append(key)
    return {reason: sorted(ids) for reason, ids in outcomes.items()}


def diagnose(data, projects):
    loops = inventory(data, projects)
    records = [
        {
            "task": task,
            "needs": item["needs"],
            "barriers": item["barriers"],
            "location": loop["location"],
            "covered": bool(loop["accepted"]),
        }
        for loop in loops.values()
        for task, item in loop["rejected"].items()
    ]
    with store.connect() as db:
        groups = db.execute(
            """
            SELECT task, needs, barriers, count(*) AS size,
                   count(*) FILTER (WHERE NOT covered) AS uncovered,
                   first(location ORDER BY covered, location) AS witness
            FROM (SELECT unnest(?::STRUCT(task VARCHAR, needs VARCHAR[],
                   barriers VARCHAR[], location VARCHAR, covered BOOLEAN)[], recursive := true))
            GROUP BY task, needs, barriers ORDER BY size DESC, task, needs, barriers
        """,
            [records],
        )
        fields = [item[0] for item in groups.description]
        clusters = [dict(zip(fields, values)) for values in groups.fetchall()]
    return {
        "projects": projects,
        "loops": loops,
        "clusters": clusters,
        "fold_review": _fold_review(loops),
        "covered": sum(bool(loop["accepted"]) for loop in loops.values()),
    }


def recommend(diagnosis, costs):
    options = defaultdict(list)
    for key, loop in diagnosis["loops"].items():
        if not loop["accepted"]:
            for item in loop["rejected"].values():
                if _candidate(item):
                    options[key].append(tuple(item["needs"]))
    points = frontier.solve(options.values(), costs)
    for point in points:
        chosen = set(point["capabilities"])
        ids = [
            key
            for key, bundles in options.items()
            if any(chosen.issuperset(b) for b in bundles)
        ]
        if len(ids) != point["additional"]:
            raise ValueError("frontier disagrees with projected coverage")
        point["loops"] = ids
    return {"costs": costs, "frontier": points}


def _direct_lines(loops):
    groups = defaultdict(list)
    for loop in loops.values():
        if "direct" in loop:
            evidence = loop["direct"]
            unsupported = "unsupported graph" in evidence["effects"]
            groups[unsupported, evidence["source"]].append(loop)
    if not groups:
        return
    yield "### Direct iteration"
    yield ""
    yield "Each loop has one source class. Body effects can overlap."
    yield ""
    for unsupported, title in (
        (False, "Supported graphs"),
        (True, "Unsupported graphs"),
    ):
        count = sum(
            len(rows) for (blocked, _), rows in groups.items() if blocked == unsupported
        )
        if count:
            yield f"#### {title} ({count})"
            yield ""
            for (blocked, source), rows in sorted(groups.items()):
                if blocked == unsupported:
                    yield _direct_group(source, rows)
            yield ""


def _direct_group(source, rows):
    counts = Counter(
        tag
        for row in rows
        for tag in row["direct"]["effects"]
        if tag != "unsupported graph"
    )
    details = ", ".join(f"{tag} ({n})" for tag, n in sorted(counts.items()))
    witness = min(row["location"] for row in rows)
    return f"- {source} ({len(rows)}) — {details or 'no tagged effects'} — `{witness}`"


def lines(data, plan):
    yield "## Representation opportunities"
    yield ""
    if data["projects"]:
        yield "Projects — " + ", ".join(data["projects"]) + "."
    yield f"Holdout loops covered by any projection — {data['covered']}/{len(data['loops'])}."
    uncertain = sum(
        group["uncovered"]
        for group in data["clusters"]
        if not group["barriers"] and "integer operand evidence" in group["needs"]
    )
    yield f"Excluded projections awaiting integer evidence — {uncertain}."

    yield "Estimates assume the prerequisites suffice. Barriers exclude a projection."
    yield ""
    if not plan["frontier"]:
        yield "No additional loops with modeled prerequisites alone."
    for point in plan["frontier"]:
        names = ", ".join(point["capabilities"])
        gain = point["additional"]
        unit = "loop" if gain == 1 else "loops"
        yield f"- Cost {point['cost']} — estimated +{gain} {unit} with {names}."
    yield ""
    if plan["frontier"]:
        yield "### Candidate groups and review witnesses"
        yield ""
    largest = {}
    for group in data["clusters"]:
        if not group["uncovered"]:
            continue
        if _candidate(group):
            names = ", ".join(group["needs"])
            yield f"- {group['uncovered']} {group['task']} — {names} — `{group['witness']}`"
        else:
            task = group["task"]
            if task not in largest or group["uncovered"] > largest[task]["uncovered"]:
                largest[task] = group
    yield ""
    yield from _direct_lines(data["loops"])
    yield from _fold_lines(data)
    if not largest:
        return
    yield "### Largest excluded group per projection"
    yield ""
    for task, group in sorted(largest.items()):
        reasons = ", ".join(group["barriers"] + group["needs"])
        yield f"- {group['uncovered']} {task} — {reasons} — `{group['witness']}`"
    yield ""


def _slice_lines(data, review):
    rows = [
        data["loops"][key]
        for ids in review.values()
        for key in ids
        if "slices" in data["loops"][key]
    ]
    if not rows:
        return
    accepted = sum("fold" in row["accepted"] for row in rows)
    updates = sum(len(row["slices"]) for row in rows)
    yield "#### Multi-statement dependencies"
    yield ""
    yield f"Accepted {accepted}/{len(rows)} loops across {updates} candidate updates."
    yield "Barrier counts overlap and count each loop once per barrier."
    yield ""
    groups = defaultdict(list)
    for row in rows:
        for reason in {b for item in row["slices"] for b in item["barriers"]}:
            groups[reason].append(row["location"])
    for reason, locations in sorted(groups.items()):
        yield f"- {reason} ({len(locations)}) — `{min(locations)}`"
    yield ""


def _fold_lines(data):
    review = data.get("fold_review")
    if review:
        yield "### Array and sequence reduction candidates"
        yield ""
        for outcome, ids in sorted(review.items()):
            witness = min(data["loops"][key]["location"] for key in ids)
            yield f"- {outcome} ({len(ids)}) — `{witness}`"
        yield ""
        yield from _slice_lines(data, review)
