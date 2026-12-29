"""Replay syntax facts into alternative projections with explicit exclusions."""

from pysayme import Config, advise, vectorize
from tools.affine_model import extract
from . import scalar, store

KINDS = ("scalar", "affine")


def _frontend(program):
    """Keep whole-program scanner expectations separate from loop objectives."""
    if "advise" in program.expected:
        expected = program.expected["advise"]
        advice = advise.scan(
            program.source, program.path, Config(vectorize_min_trip=64)
        )
        actual = [a.kind for a in advice if expected or a.qualname != "analyze"]
        return expected in actual if expected else not actual
    if "vectorize" in program.expected:
        found = vectorize.scan(program.source, program.path, Config())
        expected = program.expected["vectorize"]
        return [[f.idiom, f.target] for f in found] == ([expected] if expected else [])
    return None


def _lower(scope, loop, name, task):
    if scope.effects(loop).unsupported:
        return None, "unsupported or unreachable graph"
    if task == "scalar":
        return scalar.lower(scope, loop, name)
    model, reason = extract(scope, loop)
    return (model.mlir(name) if model else None), reason


def _requires(scope, loop, name, task):
    if task == "scalar":
        for feature, option in (
            ("integer hints", "hints"),
            ("literal copies", "copies"),
        ):
            if scalar.lower(scope, loop, name, **{option: False})[0] is None:
                yield feature
    else:
        model, _ = extract(scope, loop)
        if model.trips is None:
            yield "symbolic extent"
        if any(a.scale != 1 for a in model.accesses):
            yield "non-unit index coefficient"
        if any(a.offset for a in model.accesses):
            yield "index displacement"


def project(directory, split):
    cases, rejected, checks = {}, [], {}
    for key, program, tree in store.replay(directory, split):
        label = f"{program.project}/{program.path}"
        passed = _frontend(program)
        if passed is not None:
            checks[label] = passed
        targets = set(program.expected) - {"advise", "vectorize"}
        if targets.difference(KINDS):
            raise ValueError(f"unsupported objective for {label}")
        loops = [
            (scope, loop)
            for _, _, scope in vectorize.scopes(tree, Config())
            for loop in scope.iterations()
        ]
        if targets and len(loops) != 1:
            raise ValueError(f"need one labeled loop for {label}")
        for scope, loop in loops:
            for task in KINDS:
                name = f"{task}_{key}_{loop.op_id}"
                code, reason = _lower(scope, loop, name, task)
                case = {
                    "program": key,
                    "op": loop.op_id,
                    "location": f"{label}:{loop.lineno}",
                    "task": task,
                    "expected": program.expected.get(task),
                }
                if code:
                    cases[name] = {
                        **case,
                        "ir": code,
                        "requires": list(_requires(scope, loop, name, task)),
                    }
                else:
                    rejected.append({**case, "reason": reason})
    return {"split": split, "cases": cases, "rejected": rejected, "checks": checks}
