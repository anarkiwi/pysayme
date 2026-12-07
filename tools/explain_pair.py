"""Why the self-join reports, or drops, one pair of project functions.

    python tools/explain_pair.py "a.py:f -> b.py:g" [--base DIR] [--min-shingles N]

Prints both sides' sizes, their Jaccard, whether one calls the other, and each
shared callee's call sites with the score once its calls are cut from both.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from pysayme import extract, sources

_NONE = np.empty(0, np.uint64)


def side(base, ref, min_shingles=0):
    """The detailed Func ``path:qualname`` names under `base`."""
    path, _, qual = ref.partition(":")
    tree = extract.parse(Path(base, path))
    found = extract.functions(tree, path, min_shingles=min_shingles, detail=True)
    return next(f for f in found if f.qualname == qual)


def jaccard(a, b):
    both = len(np.intersect1d(a, b, assume_unique=True))
    return both / max(1, len(a) + len(b) - both)


def explain(base, key, min_shingles=0):
    """Lines describing the pair `key` (``left -> right``) under `base`."""
    left, _, right = key.partition(" -> ")
    a, b = side(base, left, min_shingles), side(base, right, min_shingles)
    files = sources.project_files(["."], base)
    defined = set()
    for path, _, _ in files:
        tree = extract.parse(path)
        if tree is not None:
            defined |= extract.facts(tree)[1]
    out = [
        f"sizes {len(a.shingles)} {len(b.shingles)} "
        f"jaccard {jaccard(a.shingles, b.shingles):.2f}",
        f"{a.name} calls {b.name}: {b.name in a.calls}",
        f"{b.name} calls {a.name}: {a.name in b.calls}",
    ]
    cut = sorted(
        c
        for c in set(a.calls) & set(b.calls) & defined
        if min(a.calls[c][0], b.calls[c][0]) == 1
    )
    ra = np.setdiff1d(
        a.shingles, np.concatenate([_NONE, *(a.calls[c][1] for c in cut)])
    )
    rb = np.setdiff1d(
        b.shingles, np.concatenate([_NONE, *(b.calls[c][1] for c in cut)])
    )
    shared = len(np.intersect1d(a.shingles, b.shingles))
    left = len(np.intersect1d(ra, rb))
    out.append(
        f"cut {cut}: shared {shared} -> {left}, residual {len(ra)} {len(rb)}, "
        f"jaccard {jaccard(ra, rb):.2f}, containment of right "
        f"{left / max(1, len(rb)):.2f}"
    )
    for c in sorted(set(a.calls) & set(b.calls)):
        ra = np.setdiff1d(a.shingles, a.calls[c][1])
        rb = np.setdiff1d(b.shingles, b.calls[c][1])
        out.append(
            f"shared callee {c} (project: {c in defined}) sites "
            f"{a.calls[c][0]} {b.calls[c][0]}: residual {len(ra)} {len(rb)} "
            f"jaccard {jaccard(ra, rb):.2f}"
        )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("key", help="allowlist key naming two project functions")
    ap.add_argument("--base", default=".", help="project directory")
    ap.add_argument("--min-shingles", type=int, default=0)
    a = ap.parse_args(argv)
    print("\n".join(explain(a.base, a.key, a.min_shingles)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
