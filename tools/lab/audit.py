"""Observe production loop decisions independently of projection eligibility."""

import ast
from collections import Counter, defaultdict

from pysayme import Config, advise, vectorize
from pysayme.extract import import_map

from . import discovery, experiment, store

_LOOPS = (ast.For, ast.While, ast.AsyncFor)
_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_PARALLEL = {"PARALLEL", "CONCURRENT"}


def _inventory(tree):
    stack = [(tree, tree, "<module>", None)]
    while stack:
        node, owner, name, parent = stack.pop()
        if isinstance(node, _DEFS):
            name = node.name if owner is tree else f"{name}.{node.name}"
            owner, parent = node, None
        if isinstance(node, _LOOPS):
            yield node, owner, name, parent
            parent = node.op_id
        stack.extend(
            (child, owner, name, parent) for child in ast.iter_child_nodes(node)
        )


def _skip(reason):
    return {"reason": reason, "findings": []}


def _trace(tree, path, cfg, aliases, scopes):
    advice, vector = {}, {}
    if vectorize.excluded(path, cfg):
        return advice, vector, "excluded file", "excluded file"
    advise.trace_loops(tree, path, cfg, scopes, advice)
    imported = vectorize.array_imported(aliases, cfg)
    if imported:
        for qual, _, scope in scopes:
            vectorize.trace_loops(scope, path, qual, vector)
    return (
        advice,
        vector,
        "not visited",
        "not visited" if imported else "no array import",
    )


def _facts(scope, node):
    graph = scope.graph()
    region = graph.loops.get(node)
    effects = scope.effects(node)
    opaque = (
        {b.node for b in graph.blocks if b.kind == "opaque"}
        if graph.unsupported
        else set()
    )
    syntax = set(ast.walk(node))
    inside = opaque & syntax
    if not region:
        status = "no header"
    elif not graph.complete:
        status = "opaque inside" if inside else "opaque outside only"
    elif effects.unsupported:
        status = "unreachable"
    else:
        status = "supported"
    cfg = {
        "status": status,
        "regional": effects.regional,
        "header": region.header if region else None,
        "unsupported": sorted(effects.unsupported),
        "inside": sorted(n.op_id for n in inside),
        "outside": sorted(n.op_id for n in opaque - inside),
    }
    containers = effects.containers
    memory = {
        field: sorted(getattr(effects, field))
        for field in (
            "reads",
            "writes",
            "carried",
            "item_reads",
            "item_writes",
            "attribute_reads",
            "attribute_writes",
            "mutations",
            "control",
        )
    }
    hints, origins = scope.scalar_hints(), scope.origins()
    calls = scope.call_effects()
    sites = {
        field: sorted(n.op_id for n in getattr(containers, field))
        for field in containers._fields
    }
    return {
        "iteration": scope.iterations()[node].kind,
        "cfg": cfg,
        "dependency": effects.dependency,
        "memory": memory,
        "sites": sites,
        "library_calls": {
            str(n.op_id): calls[n]._asdict()
            for n in containers.library | containers.unresolved
            if n in calls
        },
        "may_raise": effects.may_raise,
        "scalar_hints": {str(n.op_id): hints[n] for n in syntax if n in hints},
        "origins": {str(n.op_id): origins[n].op_id for n in syntax if n in origins},
    }


def _review(row):
    if not any(f["kind"] in _PARALLEL for f in row["advisor"]["findings"]):
        return []
    flags = []
    if row["memory"]["carried"]:
        flags.append("carried dependence")
    if row["sites"]["shared_writes"]:
        flags.append("shared write")
    if row["dependency"] == "unknown":
        flags.append("unknown dependence")
    if row["sites"]["unresolved"]:
        flags.append("unresolved call")
    if row["cfg"]["status"] != "supported":
        flags.append("incomplete control flow")
    return flags


def inspect(tree, path, cfg):
    """Use occurrence identity even when scopes or line numbers repeat."""
    inventory = list(_inventory(tree))
    if not inventory:
        return
    aliases = import_map(tree)
    scopes = list(vectorize.scopes(tree, cfg, aliases))
    indexed = {fn or tree: scope for _, fn, scope in scopes}
    advice, vector, skip_a, skip_v = _trace(tree, path, cfg, aliases, scopes)
    for node, owner, qual, parent in inventory:
        row = {
            "line": node.lineno,
            "column": node.col_offset,
            "syntax": type(node).__name__,
            "scope": qual,
            "scope_id": owner.op_id,
            "parent": parent,
        }
        scope = indexed.get(owner)
        if scope is None or node not in scope.iterations():
            if isinstance(node, ast.AsyncFor):
                reason = "async iteration"
            elif isinstance(owner, ast.ClassDef):
                reason = "class body"
            else:
                reason = "compiled function"
            row.update(
                exclusion=reason, advisor=_skip(reason), vectorizer=_skip(reason)
            )
        else:
            row.update(
                _facts(scope, node),
                advisor=advice.get(node, _skip(skip_a)),
                vectorizer=vector.get(node, _skip(skip_v)),
            )
        row["review"] = _review(row)
        yield node.op_id, row


def _counts(rows):
    counts = Counter()
    for row in rows:
        counts["source"] += 1
        if "exclusion" in row:
            continue
        counts["inventory"] += 1
        counts["scalar hints"] += bool(row["scalar_hints"])
        counts["container origins"] += bool(row["origins"])
        counts["recognized"] += row["iteration"] != "opaque"
        counts["supported"] += row["cfg"]["status"] == "supported"
        counts["regional"] += row["cfg"]["regional"]
        counts["usable loop flow"] += (
            row["cfg"]["regional"] or row["cfg"]["status"] == "supported"
        )
        counts["library targets"] += bool(row["library_calls"])
        counts["library effects"] += bool(row["sites"]["library"])
        counts["unresolved"] += bool(row["sites"]["unresolved"])
        counts["advisor"] += bool(row["advisor"]["findings"])
        counts["flagged"] += bool(row["review"])
        counts["vectorizer"] += bool(row["vectorizer"]["findings"])
        if "eligible" in row:
            counts["projected"] += bool(row["eligible"])
            counts["advice outside projections"] += (
                bool(row["advisor"]["findings"]) and not row["eligible"]
            )
    return counts


def summarize(loops):
    projects = defaultdict(list)
    decisions = defaultdict(Counter)
    seen = set()
    for uid, row in loops.items():
        projects[row["project"]].append(row)
        if "exclusion" in row:
            decisions["Excluded scopes"][row["exclusion"]] += 1
            continue
        program = uid.rpartition(":")[0]
        for site, summary in row["library_calls"].items():
            if (program, site) not in seen:
                seen.add((program, site))
                decisions["Library effects by call site"][summary["effect"]] += 1
                decisions["Unresolved library protocols by call site"].update(
                    summary["protocols"]
                )
        for key in ("advisor", "vectorizer"):
            decisions[key.title()][row[key]["reason"]] += 1
        if check := row["advisor"].get("parallel_check"):
            decisions["Parallelism checks"][check] += 1
        decisions["Iteration"][row["iteration"]] += 1
        decisions["Control flow"][row["cfg"]["status"]] += 1
        decisions["Dependency"][row["dependency"]] += 1
        kinds = {f["kind"] for f in row["advisor"]["findings"]}
        decisions["Advice kinds"].update(sorted(kinds))
        if kinds & _PARALLEL:
            decisions["Parallel or concurrent advice by control flow"][
                row["cfg"]["status"]
            ] += 1
            decisions["Parallel or concurrent advice by dependency"][
                row["dependency"]
            ] += 1
            decisions["Review flags (overlap)"].update(row["review"])
    return {
        "totals": _counts(loops.values()),
        "projects": {k: _counts(v) for k, v in projects.items()},
        "decisions": decisions,
    }


def markdown(summary):
    lines = [
        "## Production loop audit",
        "",
        "Counts are per source loop before ranking and confidence filtering. "
        "Review flags identify evidence to inspect and do not establish unsafe advice.",
        "",
    ]
    totals = summary["totals"]
    lines.extend(
        ["| Project | " + " | ".join(totals) + " |", "|---|" + "---:|" * len(totals)]
    )
    for project, counts in [("Total", totals), *sorted(summary["projects"].items())]:
        name = project.replace("|", "&#124;")
        lines.append(
            f"| {name} | " + " | ".join(str(counts.get(k, 0)) for k in totals) + " |"
        )
    for name, counts in summary["decisions"].items():
        lines.extend(["", f"| {name} | Loops |", "|---|---:|"])
        for reason, count in counts.most_common():
            label = reason.replace("|", "&#124;")
            lines.append(f"| {label} | {count} |")
    return "\n".join(lines) + "\n"


def _validate(work, split, inventory):
    with store.connect() as db:
        for table in ("programs", "loops"):
            db.read_parquet(str(work / "facts" / f"{table}.parquet")).create_view(table)
        rows = db.execute(
            "SELECT program_id,op_id FROM loops JOIN programs USING(program_id) WHERE split=?",
            [split],
        ).fetchall()
    if {f"{key}:{op}" for key, op in rows} != inventory.keys():
        raise ValueError("inconsistent projection inventory, rerun lower")


def run(work, projects):
    cfg = Config()
    loops = {}
    seen = set()
    lowered = (work / "train.json").exists()
    if lowered != (work / "holdout.json").exists():
        raise ValueError("incomplete projection inventory, rerun lower")
    for split in ("train", "holdout"):
        inventory = (
            discovery.inventory(experiment.read(work, split), []) if lowered else {}
        )
        if lowered:
            _validate(work, split, inventory)
        for key, program, tree in store.replay(work / "facts", split):
            if projects and program.project not in projects:
                continue
            seen.add(program.project)
            for op, row in inspect(tree, program.path, cfg):
                uid = f"{key}:{op}"
                row.update(
                    project=program.project,
                    revision=program.revision,
                    path=program.path,
                    split=split,
                )
                if lowered and "exclusion" not in row:
                    item = inventory[uid]
                    row["eligible"] = sorted(item["accepted"])
                    row["rejected"] = {
                        k: v["reason"] for k, v in item["rejected"].items()
                    }
                loops[uid] = row
    if set(projects) - seen:
        raise ValueError("unknown project")
    summary = summarize(loops)
    experiment.save(work, "audit", {"summary": summary, "loops": loops})
    (work / "audit.md").write_text(markdown(summary), encoding="utf-8")
    return summary
