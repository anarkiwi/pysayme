"""Measure MLIR pass effects on the lab's structured Python witnesses."""

from collections import Counter

from tqdm import tqdm

from .pipeline import _execute, verify

_STEPS = ("canonicalize", "cse", "loop-invariant-code-motion")
_ARMS = {**{step: (step,) for step in _STEPS}, "combined": _STEPS}


def _site(call):
    """The ``py_KIND_N`` symbol a printed call names, None for another callee."""
    symbol = call.partition("@")[2].partition("(")[0]
    kind, _, number = symbol.rpartition("_")
    known = kind.startswith("py_") and symbol.isidentifier() and number.isdecimal()
    return symbol if known else None


def _profile(text):
    """Read the MLIR printer's structured subset, ignoring names of SSA values.

    Each external symbol identifies an operation and its source occurrence.
    Both regions of scf.while are at the same loop depth.
    """
    sites, plumbing = {}, Counter()
    regions = []
    depth = 0
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(
            ("module ", "func.func ", "^", "} else {", "} do {")
        ):
            continue
        if line == "}":
            if regions:
                depth -= regions.pop()
            continue
        op = line.partition("=")[2].lstrip() if line.startswith("%") else line
        kind = op.split()[0].partition("(")[0]
        if kind in ("call", "func.call"):
            site = _site(op)
            if site is None:
                raise ValueError(f"unexpected structural call {op}")
            if site in sites:
                raise ValueError(f"duplicated external operation {site}")
            sites[site] = depth
            continue
        plumbing[depth, op if kind == "arith.constant" else kind] += 1
        if op.endswith("{"):
            loop = kind in ("scf.for", "scf.while")
            regions.append(loop)
            depth += loop
    return sites, plumbing


def _changes(baseline, outputs):
    changed = {}
    for symbol, text in outputs.items():
        before, old = baseline[symbol]
        after, new = _profile(text)
        if after.keys() - before.keys():
            raise ValueError(f"introduced external operation in {symbol}")
        removed = sorted(before.keys() - after.keys())
        hoisted = sorted(site for site, depth in after.items() if depth < before[site])
        if removed or hoisted or old != new:
            changed[symbol] = {
                "removed": removed,
                "hoisted": hoisted,
                "plumbing": old != new,
            }
    return changed


def evaluate(functions, opt, *, combined_only=False):
    """Compare each pass arm to verified input, starting from the same modules.

    Hoisting here means reduced loop nesting, which can also occur when an
    enclosing loop disappears. Counts describe static IR, not runtime savings.
    """
    verified, _ = verify(functions, opt)
    baseline = {name: _profile(text) for name, text in verified.items()}
    results = {}
    arms = {"combined": _STEPS} if combined_only else _ARMS
    for label, steps in tqdm(arms.items(), desc="structured MLIR", unit="pipeline"):
        outputs, _ = _execute(functions, steps, opt)
        results[label] = _changes(baseline, outputs)
    return results
