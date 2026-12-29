"""Compare alternative structural MLIR encodings on a fixed loop inventory."""

from . import design_report, experiment, pipeline, structured
from .ceiling import _check, _shapes, replay


def _variants(scope, loop):
    """Cover each minimal feature set with an independently emitted witness."""
    appends = scope.effects(loop).containers.appends
    models = {}
    for specialized in (appends, set()) if appends else (set(),):
        model = structured.Model(scope, specialized)
        model.loop(loop)
        models.setdefault(frozenset(model.features), model)
    return [
        m
        for features, m in models.items()
        if not any(other < features for other in models)
    ]


def _inspect(scope, loop, baseline, extensions, name):
    _check(scope, loop, baseline, extensions)
    row = {
        "location": baseline["location"],
        "iteration": scope.iterations()[loop].kind,
        "accepted": sorted(baseline["accepted"]),
        "shape": sorted(_shapes(scope, loop, extensions)),
        "bundles": [],
        "blockers": [],
        "witnesses": {},
    }
    try:
        variants = _variants(scope, loop)
    except structured.Unsupported as error:
        row["blockers"].append(str(error))
        row["blocked_at"] = error.node.op_id
        return row, {}
    functions = {}
    for i, model in enumerate(variants):
        symbol = f"{name}_{i}"
        features = sorted(model.features)
        row["bundles"].append(features)
        row["witnesses"][symbol] = {
            "features": features,
            "invocations": sorted(model.calls),
            "external_operations": len(model.declarations),
        }
        functions[symbol] = model.ir(symbol)
    return row, functions


def _study(work, projects):
    loops, functions = {}, {}
    for uid, program, scope, loop, baseline, extensions in replay(work, projects):
        name = "loop_" + uid.replace(":", "_")
        row, models = _inspect(scope, loop, baseline, extensions, name)
        loops[uid] = dict(row, project=program.project, split=program.split)
        functions.update(models)
    return loops, functions


def run(work, projects, opt=None, emit=False):
    """Keep structural results separate from the accepted projection inventory."""
    loops, functions = _study(work, projects)
    summary = design_report.summarize(loops)
    summary["outside_shape"] = sum(
        bool(r["bundles"]) and not r["shape"] for r in loops.values()
    )
    summary["requires_invocation"] = sum(
        bool(r["bundles"]) and all("calls" in b for b in r["bundles"])
        for r in loops.values()
    )
    summary["witnesses"] = len(functions)
    if opt:
        summary["verified_ir"] = len(pipeline.verify(functions, opt)[0])
    if emit:
        (work / "design.mlir").write_text(
            "\n// -----\n".join(functions.values()) + "\n", encoding="utf-8"
        )
    experiment.save(work, "design", {"summary": summary, "loops": loops})
    (work / "design.md").write_text(design_report.markdown(summary), encoding="utf-8")
    return summary["totals"]
