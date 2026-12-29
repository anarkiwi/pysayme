"""Compare whole-loop structural models across combinations of features."""

from collections import Counter, defaultdict
from itertools import combinations

from tqdm import tqdm

CAPABILITIES = ("iteration", "collections", "nesting", "calls", "branches")
_BITS = {name: 1 << i for i, name in enumerate(CAPABILITIES)}


def _mask(bundle):
    try:
        return sum(_BITS[name] for name in set(bundle))
    except KeyError as error:
        raise ValueError(f"unknown design capability {error.args[0]}") from error


def _counts(modeled, baseline):
    return {
        "modeled": len(modeled),
        "programs": len({uid.rsplit(":", 1)[0] for uid in modeled}),
        "additional": len(modeled - baseline),
        "union": len(modeled | baseline),
    }


def _scenarios(matches, baseline):
    """Propagate each sufficient bundle to its supersets by subset union."""
    for bit in _BITS.values():
        for mask, matched in enumerate(matches):
            if mask & bit:
                matched.update(matches[mask ^ bit])
    scenarios, best = [], []
    for size in range(len(CAPABILITIES) + 1):
        rows = [
            {"capabilities": list(names), **_counts(matches[_mask(names)], baseline)}
            for names in combinations(CAPABILITIES, size)
        ]
        gain = max(r["additional"] for r in rows)
        best.append(
            {
                "size": size,
                "additional": gain,
                "choices": [r["capabilities"] for r in rows if r["additional"] == gain],
            }
        )
        scenarios.extend(rows)
    return scenarios, best


def summarize(loops):
    """Count each loop once even when several alternative models fit it."""
    matches = [set() for _ in range(1 << len(CAPABILITIES))]
    projects, baseline = defaultdict(set), set()
    iterations, blockers = Counter(), Counter()
    for uid, row in tqdm(loops.items(), desc="design", unit="loop"):
        projects[row["project"]].add(uid)
        if row["accepted"]:
            baseline.add(uid)
        if not row["bundles"]:
            iterations[row["iteration"]] += 1
            blockers.update(set(row["blockers"]))
        for bundle in row["bundles"]:
            matches[_mask(bundle)].add(uid)
    scenarios, best = _scenarios(matches, baseline)

    def totals(ids):
        modeled = matches[-1].intersection(ids)
        current = baseline.intersection(ids)
        return {
            "inventory": len(ids),
            "baseline": len(current),
            "residual": len(ids) - len(modeled),
            **_counts(modeled, current),
        }

    return {
        "totals": totals(loops),
        "projects": {name: totals(ids) for name, ids in projects.items()},
        "scenarios": scenarios,
        "best_by_size": best,
        "residual_by_iteration": iterations,
        "blockers": blockers,
    }


def _ranked(counts):
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ", ".join(f"{label} ({n})" for label, n in ordered)


def markdown(summary):
    """Describe structural matches independently of existing MLIR projections."""
    lines = [
        "## Whole-loop representation study",
        "",
        "Each loop counts once. Current projections can cover only part of a loop. "
        "A structural match alone establishes neither executable lowering nor safety. "
        "Programs count distinct source programs with a whole-loop match.",
        "",
        "### All features enabled",
        "",
        "| Project | Loops | Current projections | Modeled | Programs "
        "| Outside current | Union | Unmodeled |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in [
        ("Total", summary["totals"]),
        *sorted(summary["projects"].items()),
    ]:
        project = name.replace("|", "&#124;")
        lines.append(
            f"| {project} | {row['inventory']} | {row['baseline']} | {row['modeled']} "
            f"| {row['programs']} | {row['additional']} | {row['union']} | {row['residual']} |"
        )
    lines.extend(
        [
            "",
            "### Feature combinations",
            "",
            "Best marks all ties for the most modeled loops outside current "
            "projections at the same feature count.",
            "",
            "| Features | Modeled | Programs | Outside current | Union | Best |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in summary["scenarios"]:
        names = row["capabilities"]
        best = names in summary["best_by_size"][len(names)]["choices"]
        lines.append(
            f"| {' + '.join(names) or 'base'} | {row['modeled']} | {row['programs']} "
            f"| {row['additional']} | {row['union']} | {'yes' if best else ''} |"
        )
    if "witnesses" in summary:
        lines.extend(
            [
                "",
                f'{summary["outside_shape"]} modeled loops fall outside all current shapes. '
                f'{summary["requires_invocation"]} require generic Python calls.',
                "",
                f'The model generated {summary["witnesses"]} MLIR witnesses. '
                + (
                    f'MLIR verified {summary["verified_ir"]}.'
                    if "verified_ir" in summary
                    else "Verification was skipped."
                ),
            ]
        )
    if summary["totals"]["residual"]:
        lines.extend(
            [
                "",
                "### Unmodeled loops with all features",
                "",
                "Iteration forms",
                "",
                _ranked(summary["residual_by_iteration"]),
                "",
                "First unsupported operation per loop",
                "",
                _ranked(summary["blockers"]) or "No recorded blockers",
            ]
        )
    return "\n".join(lines) + "\n"
