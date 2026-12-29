"""Group rejected projections by prerequisite set and retain source witnesses."""

from collections import defaultdict

from . import frontier, store


def _candidate(item):
    return (
        item["needs"]
        and not item["barriers"]
        and "integer operand evidence" not in item["needs"]
    )


def diagnose(data, projects):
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
        if "reason" in row:
            if "needs" not in row or "barriers" not in row:
                raise ValueError("missing structural evidence, rerun lower")
            loop["rejected"][task] = {
                k: row[k] for k in ("needs", "barriers", "reason")
            }
        else:
            loop["accepted"].append(task)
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
    if not largest:
        return
    yield "### Largest excluded group per projection"
    yield ""
    for task, group in sorted(largest.items()):
        reasons = ", ".join(group["barriers"] + group["needs"])
        yield f"- {group['uncovered']} {task} — {reasons} — `{group['witness']}`"
    yield ""
