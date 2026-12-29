"""Counterfactual eligibility under the existing projection grammars."""

import ast
from functools import cached_property

from pysayme import Config, dataflow, vectorize
from pysayme.origins import propagate
from pysayme.passes import PassManager
from pysayme.vecexpr import ARRAYISH, _names, _stores
from tools.affine_model import _accesses, _domain, _integer

from . import (
    ceiling_report,
    direct,
    discovery,
    experiment,
    fold,
    pipeline,
    projections,
    store,
)
from .audit import _validate
from .fold import _OPS as _FOLD_OPS
from .indices import _induction, _parts
from .projections import _lower
from .requirements import _Probe
from .scalar import _assignments


def _shapes(scope, loop, extensions):
    """Necessary syntax only, independent of dataflow, effects and alias facts."""
    form = scope.iterations()[loop]
    if form.kind == "direct" and isinstance(loop.target, ast.Name):
        written = _stores(loop.body)
        if any(
            update and update[1] in _FOLD_OPS
            for update in (direct.reduction(stmt, written) for stmt in loop.body)
        ):
            yield "fold"
        return
    try:
        iv = _induction(scope, loop, "enumerate induction" in extensions)
        if any(
            isinstance(t, ast.BinOp) and iv in _names(t) for t, _ in _parts(scope, loop)
        ):
            yield "index"
    except ValueError:
        pass
    try:
        _domain(scope, form)
    except ValueError:
        return
    try:
        if list(_accesses(loop)):
            yield "affine"
    except ValueError:
        pass
    try:
        list(_assignments(loop, _stores(loop.body)))
        yield "scalar"
    except ValueError:
        pass


class _View:
    """Hypothetical inputs with an isolated pass cache and unchanged syntax."""

    def __init__(self, scope, loop, types):
        self.scope = scope
        self.loop = loop
        self.types = types
        self.passes = PassManager()

    def __getattr__(self, name):
        return getattr(self.scope, name)

    def effects(self, loop):
        facts = self.scope.effects(loop)
        return facts._replace(unsupported=frozenset())

    @cached_property
    def _flow(self):
        graph = self.scope.graph()
        if graph.complete:
            return self.scope.flow()
        return dataflow.analyze(graph._replace(unsupported=frozenset()))

    def flow(self):
        return self._flow

    @cached_property
    def _hints(self):
        hints = dict(self.scope.scalar_hints())
        literals = propagate(self.scope, {}, (ast.Constant,))
        for node in ast.walk(self.loop):
            if node in literals:
                try:
                    _integer(literals[node])
                except ValueError:
                    continue
            if (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and self.scope.kind(node) not in ARRAYISH
            ):
                hints.setdefault(node, "int")
        return hints

    def scalar_hints(self):
        return self._hints if self.types else self.scope.scalar_hints()

    @cached_property
    def params(self):
        if not self.types or not isinstance(self.loop, ast.For):
            return self.scope.params
        source = self.loop.iter
        params = []
        for arg in self.scope.params:
            if not arg.annotation:
                sequence = isinstance(source, ast.Name) and source.id == arg.arg
                hint = ast.parse("list[int]" if sequence else "int", mode="eval").body
                arg = ast.arg(arg=arg.arg, annotation=hint)
            params.append(arg)
        return params


def _alias_barriers(scope, loop):
    """Continue past the single-buffer check to test all remaining accesses."""
    probe = _Probe(scope, loop)
    start, step, _ = _domain(scope, probe.form)
    probe.affine(loop.target.id, start, step)
    return sorted(probe.barriers - {"unresolved alias"})


def _trial(view, task, extensions):
    _, reason = _lower(view, view.loop, "trial", {"task": task}, extensions)
    if task == "fold" and reason in {"call in slice", "call outside slice"}:
        _, reason = fold.lower(view, view.loop, "trial", pure_calls=True)
        return ["calls"], reason
    if task == "affine" and reason == "unresolved alias":
        barriers = _alias_barriers(view.scope, view.loop)
        if not barriers:
            return ["alias"], ""
        reason = barriers[0]
    return [], reason


def _check(scope, loop, baseline, extensions):
    recorded = {task: item["reason"] for task, item in baseline["rejected"].items()}
    for task in projections.KINDS:
        _, reason = _lower(scope, loop, "check", {"task": task}, extensions)
        if reason != recorded.get(task, "") or (task in baseline["accepted"]) != (
            not reason
        ):
            raise ValueError("projection baseline mismatch, rerun lower")
    return recorded


def inspect(scope, loop, baseline, extensions):
    """Find minimal sufficient assumptions for each rejected task."""
    recorded = _check(scope, loop, baseline, extensions)
    shapes = sorted(_shapes(scope, loop, extensions))
    accepted = sorted(baseline["accepted"])
    if not set(accepted) <= set(shapes):
        raise ValueError("syntax ceiling excludes an accepted projection")
    required, residual = {}, {}
    facts = scope.effects(loop)
    flow = ["flow"] if facts.unsupported else []
    views = [_View(scope, loop, types) for types in (False, True)]
    for task, reason in recorded.items():
        if "unreachable" in facts.unsupported:
            reason = "unreachable"
        else:
            for view in views:
                if view.types and task == "affine":
                    break
                extra, reason = _trial(view, task, extensions)
                if not reason:
                    bundle = flow + extra + (["types"] if view.types else [])
                    if not bundle or task not in shapes:
                        raise ValueError(
                            "counterfactual disagrees with baseline or syntax"
                        )
                    required[task] = sorted(bundle)
                    break
        if reason:
            residual[task] = reason
    options = (
        {frozenset(bundle) for bundle in required.values()} if not accepted else set()
    )
    return {
        "location": baseline["location"],
        "iteration": scope.iterations()[loop].kind,
        "accepted": accepted,
        "baseline_reasons": recorded,
        "shape": shapes,
        "required": required,
        "bundles": sorted(
            sorted(b) for b in options if not any(o < b for o in options)
        ),
        "residual": residual,
    }


def _emit(functions, scope, loop, row, extensions):
    """Reproduce new witnesses with the requested facts and unique symbols."""
    if row["accepted"]:
        return
    for task, bundle in row["required"].items():
        if "alias" in bundle:
            continue
        view = _View(scope, loop, "types" in bundle)
        name = f"{task}_{len(functions[task])}"
        if "calls" in bundle:
            code, reason = fold.lower(view, loop, name, pure_calls=True)
        else:
            code, reason = _lower(view, loop, name, {"task": task}, extensions)
        if not code:
            raise ValueError(f"could not reproduce {task} witness: {reason}")
        functions[task][name] = code


def replay(work, projects):
    """Replay both splits and join to the recorded baseline by stable loop ID."""
    seen = set()
    for split in ("train", "holdout"):
        data = experiment.read(work, split)
        baseline = discovery.inventory(data, [])
        _validate(work, split, baseline)
        extensions = set(data["extensions"])
        for key, program, tree in store.replay(work / "facts", split):
            if projects and program.project not in projects:
                continue
            seen.add(program.project)
            for _, _, scope in vectorize.scopes(tree, Config()):
                for loop in scope.iterations():
                    uid = f"{key}:{loop.op_id}"
                    yield uid, program, scope, loop, baseline[uid], extensions
    if set(projects) - seen:
        raise ValueError("unknown project")


def run(work, projects, opt=None):
    """Score favorable facts against the baseline projections."""
    loops = {}
    functions = {task: {} for task in projections.KINDS}
    for uid, program, scope, loop, baseline, extensions in replay(work, projects):
        row = inspect(scope, loop, baseline, extensions)
        loops[uid] = dict(row, project=program.project, split=program.split)
        if opt:
            _emit(functions, scope, loop, row, extensions)
    summary = ceiling_report.summarize(loops)
    if opt:
        summary["verified_ir"] = {
            task: len(pipeline.run(task, inputs, [], opt)[0])
            for task, inputs in functions.items()
            if inputs
        }
    experiment.save(work, "ceiling", {"summary": summary, "loops": loops})
    (work / "ceiling.md").write_text(ceiling_report.markdown(summary), encoding="utf-8")
    return summary["totals"]
