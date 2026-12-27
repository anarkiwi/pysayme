"""Scores of the corpus's library pairs with and without the callee rule.

    python tools/corpus_scores.py [CORPUS]

For each pair of CORPUS/pairs.toml that names a library, one markdown table row:
the verdict, whether each side names a known callee, the Jaccard of the two
shingle sets, and the Jaccard without the shingles the two share only by calling
different things (docs/duplicates/matching.md, "Known callees").
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import tomllib
from pathlib import Path

import numpy as np
from explain_pair import library_side, scores, side

from pysayme import match

SUFFIX = ".txt"


def checkout(corpus, name, dest):
    """The corpus project `name` written under `dest` as ``.py`` files; its root."""
    for src in sorted(Path(corpus, name).rglob("*.py" + SUFFIX)):
        out = Path(dest, name, src.relative_to(Path(corpus, name)).with_suffix(""))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(src.read_bytes())
    return Path(dest, name)


def rows(corpus):
    """(project, left qualname, right, copy, callees named by each side, Jaccard,
    Jaccard under the callee rule) of each library pair of `corpus`."""
    text = Path(corpus, "pairs.toml").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        for pair in tomllib.loads(text)["pair"]:
            if "library" not in pair:
                continue
            base = checkout(corpus, pair["project"], tmp)
            (packages,) = checkout(corpus, pair["library"], tmp).iterdir()
            a, b = side(base, pair["left"]), library_side(packages, pair["right"])
            shared = len(np.intersect1d(a.shingles, b.shingles))
            clash = match.clashes(a, b, {pair["right"].split(".", 1)[0].split(":")[0]})
            yield (
                pair["project"],
                pair["left"].rsplit(":", 1)[1],
                pair["right"],
                pair["copy"],
                (len(a.callees or ()), len(b.callees or ())),
                scores(a, b, shared)[0],
                scores(a, b, shared - clash)[0],
            )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    default = Path(__file__).parent.parent / "tests" / "corpus"
    ap.add_argument("corpus", nargs="?", default=default)
    a = ap.parse_args(argv)
    print("| Project | Pair | Verdict | Callees named | Score | With the rule |")
    print("|---|---|---|---|---|---|")
    for project, left, right, copy, named, before, after in rows(a.corpus):
        verdict = "copy" if copy else "not a copy"
        calls = f"{named[0]} / {named[1]}" if any(named) else "leaf"
        print(
            f"| {project} | `{left}` -> `{right}` | {verdict} | {calls} "
            f"| {before:.2f} | {after:.2f} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
