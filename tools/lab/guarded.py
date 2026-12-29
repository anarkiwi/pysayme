"""Value-only guarded reuse of repeated arithmetic in the offline lab."""

import ast
from collections import Counter, defaultdict
import operator
import struct
from statistics import median
from timeit import repeat

from . import cohort, experiment, store

_TYPES = {cls.__name__: cls for cls in (int, float, bool, complex)}
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
}


class Specialization:
    """One lazy cache per pure scalar expression and loop invocation."""

    def __init__(self, fn, types):
        if not types or any(t not in _TYPES.values() for t in types):
            raise ValueError("expected builtin scalar operands")
        self.fn = fn
        self.types = types
        self.cached = None
        self.hits = self.misses = self.fallbacks = 0

    def counters(self):
        return {"hits": self.hits, "misses": self.misses, "fallbacks": self.fallbacks}

    def __call__(self, *args):
        # pylint: disable=unidiomatic-typecheck
        if (
            self.cached is not None
            and len(args) == len(self.types)
            and all(map(operator.is_, args, self.cached[0]))
        ):
            self.hits += 1
            return self.cached[1]
        if len(args) != len(self.types) or any(
            type(a) is not t for a, t in zip(args, self.types, strict=True)
        ):
            self.fallbacks += 1
            return self.fn(*args)
        self.misses += 1
        result = self.fn(*args)
        self.cached = args, result
        return result


def _expression(node, slots):
    """Build an arithmetic evaluator from an allowlist without executing source."""
    if isinstance(node, ast.Name) and node.op_id in slots:
        return operator.itemgetter(slots[node.op_id])
    if isinstance(node, ast.Constant) and type(node.value) in _TYPES.values():
        return lambda _: node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left = _expression(node.left, slots)
        right = _expression(node.right, slots)
        op = _OPS[type(node.op)]
        return lambda args: op(left(args), right(args))
    raise ValueError("unsupported operand or operator")


def specialize(root, checks):
    """Require exact guard coverage of the expression's name occurrences."""
    slots = {op: i for i, (op, _) in enumerate(checks)}
    names = {n.op_id for n in ast.walk(root) if isinstance(n, ast.Name)}
    if (
        not isinstance(root, ast.BinOp)
        or slots.keys() != names
        or len(slots) != len(checks)
    ):
        raise ValueError("incomplete or stale guards")
    expr = _expression(root, slots)
    return Specialization(
        lambda *args: expr(args), tuple(_TYPES.get(t) for _, t in checks)
    )


def _outcome(fn, args):
    try:
        result = fn(*args)
    except (ArithmeticError, TypeError, ValueError) as exc:
        return type(exc), exc.args
    if isinstance(result, complex):
        return complex, struct.pack(">dd", result.real, result.imag)
    if isinstance(result, float):
        return float, struct.pack(">d", result)
    return type(result), result


def _inputs(types):
    for value in (2, 0, -3, 2**80 + 1):
        args = tuple(t(value + i) for i, t in enumerate(types))
        yield args
        yield args
    for i, t in enumerate(types):
        if t in (float, complex):
            for value in (-0.0, float("nan")):
                special = [kind(2) for kind in types]
                special[i] = t(value)
                yield tuple(special)
                yield tuple(special)
        args = [kind(2) for kind in types]
        args[i] = False if t is not bool else 0
        yield tuple(args)
        args[i] = None
        yield tuple(args)


def _measure(fn, args, number):
    return median(repeat(lambda: fn(*args), number=number)) * 1e9 / number


def trial(root, checks, number=0):
    try:
        plan = specialize(root, checks)
    except ValueError as exc:
        return {"status": "excluded", "reason": str(exc)}
    for args in _inputs(plan.types):
        if _outcome(plan, args) != _outcome(plan.fn, args):
            return {"status": "failed", "reason": "value, type or exception mismatch"}
    status = "guarded" if plan.hits and plan.fallbacks else "excluded"
    record = {"status": status, **plan.counters()}
    if status == "guarded" and number:
        args = plan.cached[0]
        record["timing_ns"] = {
            "uncached": _measure(plan.fn, args, number),
            "guarded": _measure(plan, args, number),
        }
    return record


def _evaluate(directory, loops, number):
    selected = defaultdict(dict)
    for uid, loop in loops.items():
        program = uid.partition(":")[0]
        for root in loop["roots"]:
            if root["status"] == "unchanged":
                selected[program][root["root"]] = root
    if not selected:
        return
    for split in ("train", "holdout"):
        for key, _, tree in store.replay(directory, split):
            if key not in selected:
                continue
            nodes = {node.op_id: node for node in ast.walk(tree)}
            for op, item in selected.pop(key).items():
                item["trial"] = trial(nodes[op], item.get("checks", []), number)
    if selected:
        raise ValueError("cohort programs missing from fact store")


def run(work, baseline, number=0):
    if number < 0:
        raise ValueError("negative benchmark count")
    current = experiment.read(work, "representation")
    comparison = cohort.compare(current if baseline is None else baseline, current)
    loops = comparison["loops"]
    _evaluate(work / "facts", loops, number)
    outcomes = Counter()
    complete = 0
    failures = []
    for uid, loop in loops.items():
        states = [case.get("trial", case)["status"] for case in loop["roots"]]
        outcomes.update(states)
        if set(states) <= {"cleared", "guarded"}:
            complete += 1
        if set(states) & {"missing", "regressed", "failed"}:
            failures.append(uid)
    summary = {
        "loops": len(loops),
        "roots": comparison["counts"]["roots"],
        "static_loops": comparison["counts"]["cleared"],
        "with_guards": complete,
        "outcomes": outcomes,
        "failures": failures,
    }
    if number:
        timings = [
            r["trial"]["timing_ns"]
            for loop in loops.values()
            for r in loop["roots"]
            if "timing_ns" in r.get("trial", {})
        ]
        summary["timing"] = {
            "calls_per_repeat": number,
            "measured": len(timings),
            "faster": sum(t["guarded"] < t["uncached"] for t in timings),
        }
        if timings:
            summary["timing"]["median_ratio"] = median(
                t["guarded"] / t["uncached"] for t in timings
            )
    experiment.save(work, "guards", {"summary": summary, "loops": loops})
    return summary
