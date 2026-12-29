"""Replay syntax facts into alternative projections with explicit exclusions."""

import ast
from collections import Counter

from pysayme import Config, advise, vectorize
from tools.affine_model import extract
from . import direct, fold, indices, requirements, scalar, store

EXTENSIONS = frozenset(("enumerate induction", "integer remainder"))
KINDS = ("scalar", "affine", "index", "fold")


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


def _lower(scope, loop, name, case, extensions=EXTENSIONS):
    task = case["task"]
    if scope.effects(loop).unsupported:
        return None, "unsupported or unreachable graph"
    if task == "fold":
        return fold.lower(scope, loop, name, record=case)
    if task == "scalar":
        return scalar.lower(scope, loop, name)
    if task == "index":
        try:
            terms = indices.terms(
                scope, loop, enumeration="enumerate induction" in extensions
            )
        except ValueError as error:
            return None, str(error)
        case["terms"] = [term.op_id for term in terms]
        case["requires"] = ["induction-dependent index arithmetic"]
        if scope.iterations()[loop].kind == "enumerate":
            case["requires"].append("enumerate induction")
        if any(isinstance(node, ast.Mod) for term in terms for node in ast.walk(term)):
            case["requires"].append("integer remainder")
        return scalar.lower(
            scope, loop, name, terms=terms, remainder="integer remainder" in extensions
        )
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
    elif task == "fold":
        yield "ordered bitwise accumulator"
    else:
        model, _ = extract(scope, loop)
        if model.trips is None:
            yield "symbolic extent"
        if any(a.scale != 1 for a in model.accesses):
            yield "non-unit index coefficient"
        if any(a.offset for a in model.accesses):
            yield "index displacement"


def _targets(program, loops, label):
    """Bind a source judgment to one selected operation, never its neighbors."""
    counts = Counter(loop.lineno for _, loop in loops)
    targets = {}
    for key, value in program.expected.items():
        if key in ("advise", "vectorize"):
            continue
        if key in KINDS:
            if len(loops) != 1:
                raise ValueError(f"need one labeled loop for {label}")
            targets[loops[0][1].lineno, key] = {"expected": value}
        elif key.startswith("loop:") and program.split == "holdout":
            _, line, task = key.split(":")
            if counts[int(line)] != 1 or task not in KINDS:
                raise ValueError(
                    f"missing or ambiguous labeled loop at {label}:{line} for {task}"
                )
            targets[int(line), task] = {
                "expected": value["expected"],
                "label_reason": value["reason"],
            }
        else:
            raise ValueError(f"unsupported objective for {label}")
    return targets


def _rejection(scope, loop, case, reason, extensions):
    task = case["task"]
    needs, barriers = requirements.analyze(scope, loop, task, reason)
    if task == "index":
        case.pop("requires", None)
        needs -= extensions
        if not needs and not barriers:
            barriers.add(reason)
    return {
        **case,
        "reason": reason,
        "needs": sorted(needs),
        "barriers": sorted(barriers),
    }


def project(directory, split, extensions=EXTENSIONS):
    cases, rejected, checks = {}, [], {}
    for key, program, tree in store.replay(directory, split):
        label = f"{program.project}/{program.path}"
        passed = _frontend(program)
        if passed is not None:
            checks[label] = passed
        loops = [
            (scope, loop)
            for _, _, scope in vectorize.scopes(tree, Config())
            for loop in scope.iterations()
        ]
        targets = _targets(program, loops, label)
        for scope, loop in loops:
            for task in KINDS:
                name = f"{task}_{key}_{loop.op_id}"
                case = {
                    "program": key,
                    "op": loop.op_id,
                    "location": f"{label}:{loop.lineno}",
                    "task": task,
                    **targets.get((loop.lineno, task), {"expected": None}),
                }
                if task == "index" and scope.iterations()[loop].kind == "direct":
                    case["direct"] = direct.describe(scope, loop)
                code, reason = _lower(scope, loop, name, case, extensions)
                if code:
                    if task != "index":
                        case["requires"] = list(_requires(scope, loop, name, task))
                    cases[name] = {**case, "ir": code}
                else:
                    rejected.append(_rejection(scope, loop, case, reason, extensions))
    return {
        "extensions": sorted(extensions),
        "split": split,
        "cases": cases,
        "rejected": rejected,
        "checks": checks,
    }
