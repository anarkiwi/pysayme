"""Structural Python IR for the optional lab. Regions group children by AST field."""

import ast
from collections import defaultdict, Counter
from itertools import groupby
import json

# pylint: disable=import-error
from tqdm import tqdm
from xdsl.dialects.builtin import ModuleOp, StringAttr
from xdsl.ir import Block, Region
from xdsl.irdl import (
    IRDLOperation,
    irdl_op_definition,
    traits_def,
    var_region_def,
    region_def,
    var_successor_def,
)
from xdsl.traits import IsTerminator, NoTerminator

from . import discovery, evidence, experiment, facts, partial, store


@irdl_op_definition
class Syntax(IRDLOperation):
    """One occurrence. Region order is structural, with no eager evaluation."""

    name = "py.syntax"
    children = var_region_def("single_block")
    traits = traits_def(NoTerminator())


@irdl_op_definition
class Flow(IRDLOperation):
    """Scope graph with source references."""

    name = "py.cfg"
    body = region_def()


@irdl_op_definition
class Step(IRDLOperation):
    """Ordered outgoing edges of a control step."""

    name = "py.step"
    targets = var_successor_def()
    traits = traits_def(IsTerminator())


def _flow(scope, rows):
    blocks = {i: Block() for i, *_ in rows}
    for i, op, kind, targets in rows:
        blocks[i].add_op(
            Step.create(
                attributes={"step": StringAttr(json.dumps([i, op, kind]))},
                successors=[blocks[t] for t in targets],
            )
        )
    flow = Flow.create(
        attributes={"scope": StringAttr(json.dumps(scope))},
        regions=[Region([blocks.pop(scope[-2]), *blocks.values()])],
    )

    if recover_flow(flow) != (scope, sorted(rows)):
        raise ValueError("control flow loss during representation")
    return flow


def recover_flow(flow):
    steps = {b: json.loads(b.last_op.attributes["step"].data) for b in flow.body.blocks}
    rows = sorted(
        (*step, [steps[t][0] for t in b.last_op.successors])
        for b, step in steps.items()
    )
    return json.loads(flow.attributes["scope"].data), rows


def _attributes(node, record, hints, loops):
    op, _, _, slot, kind, *payload = record
    attrs = {
        "source": StringAttr(json.dumps([op, slot, kind, *payload])),
        "kind": StringAttr(kind),
    }
    if op in hints:
        value, effect = hints[op]
        if isinstance(getattr(node, "ctx", None), (ast.Store, ast.Del)):
            value = "target"
        attrs.update(value=StringAttr(value), effect=StringAttr(effect))
        if isinstance(node, ast.Subscript) and hints[node.value.op_id][0] == "array":
            attrs["access"] = StringAttr("array")
    if op in loops:
        attrs["iteration"] = StringAttr(loops[op][0])
        attrs["protocol"] = StringAttr(
            "truth" if isinstance(node, ast.While) else "iter/next"
        )
    return attrs


def _syntax(tree, loops, analysis):
    ids = {}
    records = list(facts.operation_rows(tree, ids, {}))
    nodes = list(ids)
    hints, links = analysis
    children = defaultdict(lambda: defaultdict(list))
    for record in reversed(records):
        op, parent, field = record[:3]
        groups = children.pop(op, {})
        attrs = _attributes(nodes[op], record, hints, loops)
        if op in links:
            callee, observed = links[op]
            attrs["callee"] = StringAttr(json.dumps(callee))
            attrs["observed"] = StringAttr(json.dumps(observed))
        fields = list(reversed(groups))
        attrs["fields"] = StringAttr(json.dumps(fields))
        syntax = Syntax.create(
            attributes=attrs,
            regions=[Region(Block(reversed(groups[f]))) for f in fields],
        )
        children[parent][field].append(syntax)
    return children[None][None][0], records


def occurrences(root, parent=None, field=None):
    """Recover parent, field and order from actual region ownership."""
    attrs = root.attributes
    op, *payload = json.loads(attrs["source"].data)
    yield (op, parent, field, *payload), attrs
    for name, region in zip(
        json.loads(attrs["fields"].data), root.regions, strict=True
    ):
        for child in region.block.ops:
            yield from occurrences(child, op, name)


def _graphs(directory):
    with store.connect() as db:
        for name in ("functions", "control_blocks", "control_edges", "loops"):
            db.read_parquet(str(directory / f"{name}.parquet")).create_view(name)
        graphs = defaultdict(list)
        loops = defaultdict(dict)
        for key, sid, op, kind, parent, header, *_ in db.execute(
            "select * from loops"
        ).fetchall():
            loops[key][op] = (kind, parent, header, sid)
        query = """select b.program_id, b.scope_id, block_id, op_id, kind,
            list(target_block order by edge_pos) filter(where target_block is not null)
            from control_blocks b left join control_edges e
            on (b.program_id,b.scope_id,b.block_id)=(e.program_id,e.scope_id,e.source_block)
            group by all order by 1,2,3"""
        rows = db.execute(query).fetchall()
        blocks = {
            key: [(i, op, k, targets or []) for _, _, i, op, k, targets in group]
            for key, group in groupby(rows, lambda row: row[:2])
        }
        for key, *scope in db.execute(
            "select * from functions order by 1,2"
        ).fetchall():
            graphs[key].append((scope, blocks[key, scope[0]]))
        return graphs, loops


def _measure(syntax, records, results):
    owners = {}
    for expected, (row, attrs) in zip(records, occurrences(syntax), strict=True):
        if expected != row:
            raise ValueError("syntax loss during representation")
        op, parent, _, _, kind, *_ = row
        owner = op if op in results else owners.get(parent)
        owners[op] = (
            None
            if kind in {"FunctionDef", "AsyncFunctionDef", "ClassDef", "Lambda"}
            else owner
        )
        if owner is None:
            continue
        stats = results[owner]
        stats["syntax"] += 1
        if "effect" in attrs:
            effect = attrs["effect"].data
            value = attrs["value"].data
            if "callee" in attrs:
                stats["calls"][str(op)] = {
                    "callee": json.loads(attrs["callee"].data),
                    "observed": json.loads(attrs["observed"].data),
                    "value": value,
                    "effect": effect,
                }
            stats["effects"][effect] += 1
            if value != "target":
                stats["values"][value] += 1
            if "access" in attrs:
                stats["array_accesses"] += 1
            for gap, missing in (
                ("effect", effect == "unknown"),
                ("type", value == "dynamic"),
            ):
                if missing:
                    stats["gaps"].setdefault(f"{gap}/{kind}", []).append(op)


def represent(tree, graphs, loops, analysis):
    syntax, records = _syntax(tree, loops, analysis)
    module = ModuleOp([syntax, *(_flow(*x) for x in graphs)])
    module.verify()
    unsupported = {scope[0]: json.loads(scope[3]) for scope, _ in graphs}
    results = {
        op: {
            "iteration": kind,
            "parent": parent,
            "header": header,
            "unsupported": unsupported[sid],
            "syntax": 0,
            "effects": Counter(),
            "values": Counter(),
            "array_accesses": 0,
            "calls": {},
            "gaps": {},
        }
        for op, (kind, parent, header, sid) in loops.items()
    }
    _measure(syntax, records, results)
    return module, results


def _snapshots(directory, split, projects):
    stream = store.replay(directory, split, snapshots=True)
    for (project, _), group in groupby(stream, lambda row: row[1][:2]):
        if projects and project not in projects:
            for key, _, tree in group:
                yield key, project, tree, None, None
            continue
        files = [(key, program.path, tree) for key, program, tree in group]
        studies = {}
        analysis = evidence.snapshot(files, studies)
        for key, _, tree in tqdm(
            files, unit="module", desc=project, leave=False, disable=len(files) == 1
        ):
            yield key, project, tree, analysis[key], studies[key]


def run(work, projects, emit=False):
    directory = work / "facts"
    graphs, loops = _graphs(directory)
    output = {}
    seen = set()
    if emit:
        (work / "ir").mkdir(exist_ok=True)
    for split in ("train", "holdout"):
        inventory = discovery.inventory(experiment.read(work, split), [])
        expected = set()
        for key, project, tree, analysis, studies in _snapshots(
            directory, split, projects
        ):
            expected.update(f"{key}:{op}" for op in loops[key])
            if analysis is None:
                continue
            seen.add(project)
            module, results = represent(tree, graphs[key], loops[key], analysis)
            if emit:
                (work / "ir" / f"{key}.mlir").write_text(str(module), encoding="utf-8")
            for op, stats in results.items():
                uid = f"{key}:{op}"
                info = inventory[uid]
                output[uid] = dict(
                    stats,
                    split=split,
                    location=info["location"],
                    eligible=info["accepted"],
                    partial=studies[op],
                )
            module.drop_all_references()
        if inventory.keys() != expected:
            raise ValueError("inconsistent loop inventory, rerun lower")
    if set(projects) - seen:
        raise ValueError("unknown project")
    summary = summarize(output)
    experiment.save(work, "representation", {"summary": summary, "loops": output})
    (work / "representation.md").write_text(markdown(summary), encoding="utf-8")
    return summary


def _target(callee):
    if isinstance(callee, int):
        return "local"
    return "imported" if ":" in callee else "library"


def summarize(output):
    rows = list(output.values())
    calls = [call for row in rows for call in row["calls"].values()]
    counts = Counter()
    impacted = Counter()
    sole = Counter()
    for row in rows:
        gaps = row["gaps"]
        impacted.update(gaps.keys())
        counts.update({k: len(v) for k, v in gaps.items()})
        if len(gaps) == 1:
            sole.update(gaps.keys())
    values = Counter()
    effects = Counter()
    for row in rows:
        values.update(row["values"])
        effects.update(row["effects"])
    return {
        "loops": len(rows),
        "partial": partial.summarize(rows),
        "linked_calls": len(calls),
        "targets": Counter(_target(c["callee"]) for c in calls),
        "observed": Counter(tag for c in calls for tag in c["observed"]),
        "linked_loops": sum(bool(row["calls"]) for row in rows),
        "return_hints": sum(c["value"] != "dynamic" for c in calls),
        "call_effects": sum(c["effect"] != "unknown" for c in calls),
        "eligible": sum(bool(r["eligible"]) for r in rows),
        "supported_cfg": sum(
            r["header"] is not None and not r["unsupported"] for r in rows
        ),
        "resolved": sum(bool(r["values"]) and not r["gaps"] for r in rows),
        "values": values,
        "effects": effects,
        "blockers": [
            {"gap": k, "loops": n, "operations": counts[k], "sole": sole[k]}
            for k, n in impacted.most_common()
        ],
    }


def markdown(summary):
    values = summary["values"]
    effects = summary["effects"]
    lines = [
        "## Structural xDSL coverage",
        "",
        f"{summary['loops']} loops retained. "
        f"{summary['supported_cfg']} have a header in a supported scope. "
        f"{summary['eligible']} qualify for an existing projection.",
        "",
        f"{sum(values.values())-values['dynamic']}/{sum(values.values())} values have kind hints. "
        f"{sum(effects.values())-effects['unknown']}/{sum(effects.values())} "
        "expressions have classified local effects. "
        f"{summary['resolved']} loops have both for every direct expression. "
        "These measures do not establish equivalence.",
        "",
        f"{summary['linked_calls']} direct calls linked across {summary['linked_loops']} loops. "
        f"{summary['return_hints']} have result hints and "
        f"{summary['call_effects']} have classified callee effects.",
        "",
        f"{values['function']+values['callable']} value hints identify callees. "
        "Call targets " + json.dumps(summary["targets"], sort_keys=True),
        "",
        "Callee observations by call site "
        + json.dumps(summary["observed"], sort_keys=True),
        "",
        "| Missing information | Occurrences | Loops | Only gap in loop |",
        "|---|---:|---:|---:|",
    ]
    lines.extend(
        f"| {r['gap']} | {r['operations']} | {r['loops']} | {r['sole']} |"
        for r in summary["blockers"]
    )
    study = summary["partial"]
    counts = study["counts"]
    lines.extend(
        [
            "",
            "### Repeated computations with stable input bindings",
            "",
            f"{counts['analyzed']} loops analyzed. "
            f"{counts['unsupported CFG']} skipped for control flow.",
            f"{counts['chains']} chains in {counts['loops']} loops. "
            f"{counts['outside']} of those loops lack a projection.",
            f"{counts['classified']} chains have no recorded barriers. "
            f"They occur in {counts['classified_outside']} loops outside projection coverage.",
            "Review candidates only. Binding stability does not guarantee safe code motion.",
            "",
            "| Minimal barrier set | Loops outside projection coverage |",
            "|---|---:|",
        ]
    )
    lines.extend(
        f"| {', '.join(item['barriers'])} | {item['loops']} |"
        for item in study["needs"]
    )
    return "\n".join(lines) + "\n"
