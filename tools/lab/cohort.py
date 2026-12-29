"""Compare the original binary dispatch candidates by loop and occurrence."""

_DISPATCH = ["dispatch BinOp"]


def _witnesses(row, current):
    cases = row["partial"]["candidates"]
    if row["eligible"] or any(not case["barriers"] for case in cases):
        return []
    selected = sorted(case["root"] for case in cases if case["barriers"] == _DISPATCH)
    remaining = {case["root"]: case for case in current["partial"]["candidates"]}
    witnesses = []
    for root in selected:
        match = remaining.get(root, {})
        barriers = match.get("barriers")
        if barriers is None:
            status = "missing"
        elif not barriers:
            status = "cleared"
        elif barriers == _DISPATCH:
            status = "unchanged"
        else:
            status = "regressed"
        item = {"root": root, "status": status, "barriers": barriers}
        if match.get("checks"):
            item["checks"] = match["checks"]
        witnesses.append(item)
    return witnesses


def _status(states):
    """Losses take precedence over gains elsewhere in the loop."""
    if "missing" in states:
        return "missing"
    if "regressed" in states:
        return "regressed"
    return "partial" if len(states) > 1 else next(iter(states))


def compare(before, after):
    """Freeze cohort membership and root IDs at the baseline representation."""
    original, updated = before["loops"], after["loops"]
    if original.keys() != updated.keys():
        raise ValueError("different loop inventories")
    loops = {}
    counts = dict.fromkeys(
        ("cleared", "partial", "unchanged", "missing", "regressed"), 0
    )
    for key, row in original.items():
        roots = _witnesses(row, updated[key])
        if roots:
            status = _status({case["status"] for case in roots})
            loops[key] = {"location": row["location"], "status": status, "roots": roots}
            counts[status] += 1
    counts["loops"] = len(loops)
    counts["roots"] = sum(len(loop["roots"]) for loop in loops.values())
    return {"counts": counts, "loops": loops}
