"""Exact unique-loop coverage for optimistic combinations of inference facts."""

from collections import Counter, defaultdict
from itertools import combinations

from tqdm import tqdm

CAPABILITIES = ("types", "calls", "alias", "flow")


def _totals(rows):
    baseline = sum(bool(row["accepted"]) for row in rows)
    projected = sum(bool(row["accepted"] or row["bundles"]) for row in rows)
    return {
        "inventory": len(rows),
        "baseline": baseline,
        "projected": projected,
        "additional": projected - baseline,
        "residual": len(rows) - projected,
        "shape": sum(bool(row["shape"]) for row in rows),
    }


def _scenarios(patterns, totals):
    """Count a pattern once if any alternative fits the selected assumptions."""
    scenarios, best, minimal = [], [], []
    for size in range(len(CAPABILITIES) + 1):
        gains = {}
        for choice in combinations(CAPABILITIES, size):
            enabled = frozenset(choice)
            gain = sum(
                count
                for alternatives, count in patterns.items()
                if any(bundle <= enabled for bundle in alternatives)
            )
            gains[choice] = gain
            scenarios.append(
                {
                    "capabilities": list(choice),
                    "projected": totals["baseline"] + gain,
                    "additional": gain,
                }
            )
            if gain == totals["additional"] and not any(
                enabled.issuperset(previous) for previous in minimal
            ):
                minimal.append(list(choice))
        maximum = max(gains.values())
        best.append(
            {
                "size": size,
                "projected": totals["baseline"] + maximum,
                "additional": maximum,
                "choices": [list(c) for c, gain in gains.items() if gain == maximum],
            }
        )
    return scenarios, best, minimal


def summarize(loops):
    """Aggregate by loop identity, independently of how many projections match."""
    projects, reasons = defaultdict(list), defaultdict(Counter)
    patterns, iterations = Counter(), Counter()
    gains, excluded = Counter(), Counter()
    for row in tqdm(loops.values(), desc="ceiling", unit="loop"):
        projects[row["project"]].append(row)
        if not row["shape"]:
            excluded[row["iteration"]] += 1
        if row["accepted"]:
            continue
        if row["bundles"]:
            options = frozenset(frozenset(bundle) for bundle in row["bundles"])
            if any(not bundle or bundle.difference(CAPABILITIES) for bundle in options):
                raise ValueError("invalid capability bundle")
            patterns[options] += 1
            gains.update(row.get("required", {}).keys())
        else:
            iterations[row["iteration"]] += 1
            for task, reason in row["residual"].items():
                reasons[task][reason] += 1
    totals = _totals(loops.values())
    scenarios, best, minimal = _scenarios(patterns, totals)
    return {
        "totals": totals,
        "projects": {name: _totals(rows) for name, rows in projects.items()},
        "scenarios": scenarios,
        "best_by_size": best,
        "minimal_maximizers": minimal,
        "residual_by_iteration": iterations,
        "outside_shape": excluded,
        "additional_by_task": gains,
        "residual_by_task": dict(reasons),
    }


def _label(names):
    return " + ".join(names) or "none"


def _counts(counts):
    return ", ".join(f"{name} ({n})" for name, n in Counter(counts).most_common())


def project_rows(summary):
    """Yield the total and escaped project labels in stable order."""
    yield "Total", summary["totals"]
    for name, row in sorted(summary["projects"].items()):
        yield name.replace("|", "&#124;"), row


def markdown(summary):
    """Render the same tables from the live summary or its JSON round trip."""
    lines = [
        "## Counterfactual loop coverage",
        "",
        "Each loop counts once across projections. The scenarios assume favorable "
        "facts and do not establish correctness or parallel safety. Shape counts "
        "loops meeting necessary syntax conditions for any projection.",
        "",
        "| Project | Loops | Baseline | All assumptions | Gain | Remaining | Shape |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for project, row in project_rows(summary):
        lines.append(
            f"| {project} | {row['inventory']} | {row['baseline']} | {row['projected']} "
            f"| {row['additional']} | {row['residual']} | {row['shape']} |"
        )
    options = ", ".join(_label(c) for c in summary["minimal_maximizers"])
    lines.extend(
        [
            "",
            f"Minimal sets reaching the maximum gain — {options}.",
            "",
            "| Assumptions | Projected | Gain | Best at this size |",
            "|---|---:|---:|---|",
        ]
    )
    for row in summary["scenarios"]:
        names = row["capabilities"]
        best = summary["best_by_size"][len(names)]
        mark = "yes" if row["additional"] == best["additional"] else ""
        lines.append(
            f"| {_label(names)} | {row['projected']} | {row['additional']} | {mark} |"
        )
    if summary["additional_by_task"]:
        lines.extend(
            [
                "",
                "Additional loops by projection (may overlap)",
                "",
                _counts(summary["additional_by_task"]),
            ]
        )
    if "verified_ir" in summary:
        lines.extend(
            [
                "",
                "New MLIR functions verified (alias-only models excluded)",
                "",
                _counts(summary["verified_ir"]) or "none",
            ]
        )
    if summary["outside_shape"]:
        lines.extend(
            [
                "",
                "Outside every projection shape",
                "",
                _counts(summary["outside_shape"]),
            ]
        )
    if summary["residual_by_iteration"]:
        lines.extend(
            [
                "",
                "### Remaining loops with all assumptions",
                "",
                _counts(summary["residual_by_iteration"]),
                "",
                "Each remaining loop can have a different reason for each projection.",
                "",
            ]
        )
        for task, counts in sorted(summary["residual_by_task"].items()):
            lines.append(f"- **{task}** — {_counts(counts)}")
    return "\n".join(lines) + "\n"
