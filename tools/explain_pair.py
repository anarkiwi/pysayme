"""Why the gate reports, or drops, one pair of functions.

    python tools/explain_pair.py "a.py:f -> b.py:g" [--base DIR] [--min-shingles N]
    python tools/explain_pair.py "a.py:f -> pkg.mod:g" --library DIR [--base DIR]

For two project functions (the self-join), prints both sides' sizes, their Jaccard,
whether one calls the other, and each shared callee's call sites with the score once
its calls are cut from both. With ``--library`` (a directory that holds the library's
packages, such as ``site-packages``; the right side names the module that defines the
function), prints the sizes, the scores, the shingles the two share only by calling
different things with the callees each side names there, and the scores without them.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from pysayme import extract, match, sources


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
    for tree, *_ in extract.parsed(files):
        defined |= extract.facts(tree)[1]
    out = [
        f"sizes {len(a.shingles)} {len(b.shingles)} "
        f"jaccard {jaccard(a.shingles, b.shingles):.2f}",
        f"{a.name} calls {b.name}: {b.name in a.calls}",
        f"{b.name} calls {a.name}: {a.name in b.calls}",
    ]
    cut = sorted(match.cut(a, b, defined))
    ra, rb = match.without(a, cut), match.without(b, cut)
    shared = len(np.intersect1d(a.shingles, b.shingles))
    left = len(np.intersect1d(ra, rb))
    out.append(
        f"cut {cut}: shared {shared} -> {left}, residual {len(ra)} {len(rb)}, "
        f"jaccard {jaccard(ra, rb):.2f}, containment of right "
        f"{left / max(1, len(rb)):.2f}"
    )
    for c in sorted(set(a.calls) & set(b.calls)):
        ra, rb = match.without(a, [c]), match.without(b, [c])
        out.append(
            f"shared callee {c} (project: {c in defined}) sites "
            f"{a.calls[c][0]} {b.calls[c][0]}: residual {len(ra)} {len(rb)} "
            f"jaccard {jaccard(ra, rb):.2f}"
        )
    return out


def library_side(root, ref, min_shingles=0):
    """The Func ``module:qualname`` names among the packages under `root`."""
    module = ref.partition(":")[0]
    path = Path(root, *module.split("."))
    path = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
    package = path.stem == "__init__"
    tree = extract.parse(path)
    found = extract.functions(tree, str(path), module, min_shingles, package=package)
    return next(f for f in found if f.qualname == ref)


def scores(a, b, shared):
    """(Jaccard, share of `b`) of Funcs `a` and `b` that share `shared` shingles."""
    sizes = len(a.shingles) + len(b.shingles)
    return shared / max(1, sizes - shared), shared / max(1, len(b.shingles))


def explain_library(base, key, library, min_shingles=0):
    """Lines describing the pair `key` (``path:qualname -> module:qualname``) of a
    function under `base` and one among the packages under `library`."""
    left, _, right = key.partition(" -> ")
    a, b = side(base, left, min_shingles), library_side(library, right, min_shingles)
    tops = {right.split(":", 1)[0].split(".", 1)[0]}
    shared = len(np.intersect1d(a.shingles, b.shingles))
    clash = match.clashes(a, b, tops)
    out = [
        f"sizes {len(a.shingles)} {len(b.shingles)} shared {shared} "
        "jaccard {:.2f} containment of right {:.2f}".format(*scores(a, b, shared))
    ]
    for h in sorted(set(a.callees or ()) & set(b.callees or ())):
        mine, theirs = (
            sorted({t for sig in f.callees[h] for _, t in sig}) for f in (a, b)
        )
        out.append(f"both name a callee in one shingle: {mine} / {theirs}")
    out.append(
        f"clashing {clash}: shared {shared - clash} "
        "jaccard {:.2f} containment of right {:.2f}".format(
            *scores(a, b, shared - clash)
        )
    )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("key", help="allowlist key naming the two functions")
    ap.add_argument("--base", default=".", help="project directory")
    ap.add_argument("--min-shingles", type=int, default=0)
    ap.add_argument("--library", help="directory holding the library's packages")
    a = ap.parse_args(argv)
    if a.library:
        lines = explain_library(a.base, a.key, a.library, a.min_shingles)
    else:
        lines = explain(a.base, a.key, a.min_shingles)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
