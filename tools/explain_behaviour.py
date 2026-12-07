"""Why behaviour mode keeps, or drops, one project function against one callable.

    python tools/explain_behaviour.py "a.py:f -> module:g" [--base DIR] [--set 0 3]

Prints each probe's inputs, both sides' outputs, and whether their digests agree.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

from pysayme import behaviour, extract, probe

NAMES = {0: "probe", 1: "verify", probe.EDGE: "edge", probe.SHAPES: "shape"}


def _short(x, width=60):
    text = repr(x).replace("\n", " ")
    return text if len(text) <= width else text[: width - 3] + "..."


def call(fn, args):
    """`fn(*args)`, or a probe.Raised naming what it raised."""
    try:
        with np.errstate(all="ignore"):
            return fn(*args)
    except Exception as e:  # pylint: disable=broad-exception-caught
        return probe.Raised(type(e).__name__)


def targets(base, key):
    """(project callable, library callable, project kind tuples) of `key`."""
    left, _, right = key.partition(" -> ")
    path, _, qual = left.partition(":")
    file = Path(base, path)
    mine = probe.resolve((*behaviour.importable(file), qual))
    module, _, name = right.partition(":")
    theirs = probe.resolve((None, module, name))
    tree = extract.parse(file)
    kinds = next(k for q, _, k in probe.project_specs(tree) if q == qual)
    return mine, theirs, probe.kind_tuples(kinds)


def explain(mine, theirs, kinds, sets):
    """Lines of each probe of `sets` on kind tuple `kinds`."""
    out = []
    probes = [(s, i) for s in sets for i in range(probe.n_probes(s))]
    for s, i in tqdm(probes, desc="probes", unit="probe", file=sys.stderr):
        args = [probe.make(k, s, j, i) for j, k in enumerate(kinds)]
        a = call(mine, args)
        args = [probe.make(k, s, j, i) for j, k in enumerate(kinds)]
        b = call(theirs, args)
        same = probe.digest(a)[0] == probe.digest(b)[0]
        out.append(
            f"{NAMES[s]} {i} {'=' if same else 'X'} in {_short(args, 40)}\n"
            f"    mine   {_short(a)}\n    theirs {_short(b)}"
        )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("key", help="allowlist key: project function -> library callable")
    ap.add_argument("--base", default=".", help="project directory")
    ap.add_argument("--kinds", nargs="+", help="one kind tuple (default: each)")
    ap.add_argument(
        "--set", nargs="+", type=int, default=[0, 1, probe.SHAPES], dest="sets"
    )
    a = ap.parse_args(argv)
    mine, theirs, tuples = targets(a.base, a.key)
    for kinds in [tuple(a.kinds)] if a.kinds else tuples:
        print(f"kinds {kinds}")
        print("\n".join(explain(mine, theirs, kinds, a.sets)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
