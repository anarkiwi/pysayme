"""Measure optimization signals on the design inventory without changing advice."""

import ast
from collections import Counter, defaultdict

from . import experiment, frame_use, ir_use, source_use
from .ceiling import replay
from .design import _inspect
from .partial import _body


def _duplicates(loop):
    """Broad syntax-only control, ignoring effects and intervening writes."""
    groups = defaultdict(list)
    for node in _body(loop):
        if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(
            node.ctx, ast.Load
        ):
            groups[ast.dump(node)].append(node.op_id)
    return sorted(sorted(ids) for ids in groups.values() if len(ids) > 1)


def _inputs(work):
    design = experiment.read(work, "design")["loops"]
    audit = experiment.read(work, "audit")["loops"]
    projects = {r["project"] for r in design.values()}
    rows, functions, metadata = {}, {}, {}
    for uid, program, scope, loop, baseline, extensions in replay(work, projects):
        name = "loop_" + uid.replace(":", "_")
        model, modules = _inspect(scope, loop, baseline, extensions, name)
        if design.get(uid) != dict(model, project=program.project, split=program.split):
            raise ValueError("design mismatch, rerun design")
        record = audit.get(uid, {})
        if record.get("eligible") != model["accepted"] or "advisor" not in record:
            raise ValueError("audit mismatch, rerun audit after lower")
        rows[uid] = {
            "location": model["location"],
            "project": program.project,
            "modules": list(modules),
            "generic": bool(modules) and all("calls" in b for b in model["bundles"]),
            "accepted": model["accepted"],
            "advice": sorted({f["kind"] for f in record["advisor"]["findings"]}),
            "status": record["advisor"]["reason"],
            "cfg": record["cfg"]["status"],
            "reviews": source_use.analyze(scope, loop),
            "duplicates": _duplicates(loop),
        }
        if modules:
            nodes = {n.op_id: n for n in ast.walk(loop)}
            info = nodes, source_use.local_names(scope)
            metadata.update(dict.fromkeys(modules, info))
            functions.update(modules)
            rows[uid]["own"] = {n.op_id for n in _body(loop)}
    if rows.keys() != design.keys():
        raise ValueError("incomplete design inventory")
    return rows, functions, metadata


def _join(rows, frame, metadata):
    """Assign review sites to their innermost repeated body only."""
    for row in rows.values():
        sites, loads = set(), set()
        own = row.pop("own", set())
        for symbol in row["modules"]:
            result = frame[symbol]
            loads.update(site for site, _ in result["forwarded"])
            nodes, _ = metadata[symbol]
            for site, previous in result["lookups"]:
                if (
                    site in own
                    and previous in own
                    and (site, previous) not in sites
                    and row["cfg"] != "unreachable"
                ):
                    sites.add((site, previous))
                    row["reviews"].append(
                        {
                            "kind": "repeated lookup",
                            "op": site,
                            "previous": previous,
                            "syntax_match": any(
                                site in group and previous in group
                                for group in row["duplicates"]
                            ),
                            "operation": type(nodes[site]).__name__,
                            "line": nodes[site].lineno,
                        }
                    )
        row["forwarded"] = sorted(loads)


def _signals(rows):
    kinds = Counter()
    for row in rows:
        if not row["reviews"]:
            continue
        kinds["any review"] += 1
        kinds.update({f["kind"] for f in row["reviews"]})
        kinds["no header advice"] += not row["advice"]
        kinds["outside projections"] += not row["accepted"]
        kinds["generic calls"] += row["generic"]
    return kinds


def summarize(rows, native, frame):
    """Collapse alternative modules to loop IDs and repeated source IDs to sites."""
    owner = {symbol: uid for uid, row in rows.items() for symbol in row["modules"]}
    modeled = {uid: r for uid, r in rows.items() if r["modules"]}
    results = {}
    for label, changes in native.items():
        results[label] = {
            field: len({owner[s] for s, change in changes.items() if change[field]})
            for field in ("removed", "hoisted", "plumbing")
        }
    sites = {
        (uid.rpartition(":")[0], op)
        for uid, r in modeled.items()
        for op in r["forwarded"]
    }
    return {
        "syntax_screen": sum(bool(row["duplicates"]) for row in modeled.values()),
        "beyond_syntax": sum(
            any(f.get("syntax_match") is False for f in row["reviews"])
            for row in modeled.values()
        ),
        "inventory": len(rows),
        "modeled": len(modeled),
        "modules": len(owner),
        "native": results,
        "frame": {
            "loops": sum(bool(r["forwarded"]) for r in modeled.values()),
            "sites": len(sites),
            "verified_modules": sum(bool(r["forwarded"]) for r in frame.values()),
        },
        "modeled_reviews": _signals(modeled.values()),
        "unmodeled_reviews": _signals(
            r for uid, r in rows.items() if uid not in modeled
        ),
        "by_project": {
            p: _signals(r for r in modeled.values() if r["project"] == p)
            for p in sorted({r["project"] for r in rows.values()})
        },
    }


def markdown(report):
    lines = [
        "## Structural optimization study",
        "",
        f'{report["modules"]} modules model {report["modeled"]} of {report["inventory"]} loops. '
        "Counts use unique loop IDs and can overlap.",
        "",
        "| Pipeline | External calls removed | Calls at lower loop depth | Structural changes |",
        "|---|---:|---:|---:|",
    ]
    for label, counts in report["native"].items():
        lines.append(
            f'| {label} | {counts["removed"]} | {counts["hoisted"]} | {counts["plumbing"]} |'
        )
    frame = report["frame"]
    lines.extend(
        [
            "",
            "### Isolated local frame experiment",
            "",
            f'Forwarded {frame["sites"]} distinct frame loads in {frame["loops"]} loops. '
            f'MLIR verified {frame["verified_modules"]} rewritten modules. '
            "Assumes stable frame slots across opaque operations. Runtime benefit is unmeasured.",
            "",
            "### Source review candidates",
            "",
            f'Duplicate lookup syntax occurred in {report["syntax_screen"]} '
            f'modeled loops. SSA found new pairs in {report["beyond_syntax"]} loops.',
            "The syntax screen ignores effects and intervening writes.",
            "",
            "| Signal | Modeled loops | Other loops |",
            "|---|---:|---:|",
        ]
    )
    for kind in (
        "unused binding",
        "list construction",
        "repeated lookup",
        "any review",
        "no header advice",
        "outside projections",
        "generic calls",
    ):
        modeled = report["modeled_reviews"].get(kind, 0)
        other = (
            "n/a"
            if kind in ("generic calls", "repeated lookup")
            else report["unmodeled_reviews"].get(kind, 0)
        )
        lines.append(f"| {kind} | {modeled} | {other} |")
    lines.extend(
        [
            "",
            "Binding and list checks use source dataflow. Lookup checks use structural IR. "
            "The last three rows are subsets of loops with review candidates. "
            "Header advice is measured before ranking. Review findings require manual validation.",
        ]
    )
    return "\n".join(lines) + "\n"


def run(work, opt):
    rows, functions, metadata = _inputs(work)
    native = ir_use.evaluate(functions, opt)
    frame, rewritten = frame_use.evaluate(functions, metadata, opt)
    after = ir_use.evaluate(functions | rewritten, opt, combined_only=True)
    native["combined after forwarding"] = after["combined"]
    _join(rows, frame, metadata)
    summary = summarize(rows, native, frame)
    experiment.save(
        work,
        "usefulness",
        {"summary": summary, "loops": rows, "native": native, "frame": frame},
    )
    (work / "usefulness.md").write_text(markdown(summary), encoding="utf-8")
    return summary
