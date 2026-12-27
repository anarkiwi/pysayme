"""Copy functions out of a checkout into the judged-pair corpus (tests/corpus).

    python tools/corpus_pair.py DEST BASE path.py:qualname [path.py:qualname ...]

Writes ``DEST/path.py.txt`` per file: its named functions, each under a bare
``class`` or ``def`` line per enclosing definition, so qualified names are kept.
"""

from __future__ import annotations

import argparse
import ast
import sys
from collections import defaultdict
from pathlib import Path

from pysayme import extract

SUFFIX = ".txt"


def chain(tree, qualname):
    """The definitions that enclose `qualname` in `tree`, outermost first, then
    its own."""
    out, node = [], tree
    for part in qualname.split("."):
        node = next(
            n
            for n in ast.iter_child_nodes(node)
            if isinstance(n, extract.DEFS) and n.name == part
        )
        out.append(node)
    return out


def trimmed(source, qualnames):
    """`source` cut to the functions `qualnames` and a stub line for each
    definition that encloses one."""
    tree, lines = ast.parse(source), source.splitlines()
    keep = {}
    for qualname in qualnames:
        *outer, fn = chain(tree, qualname)
        for node in outer:
            kind = "class" if isinstance(node, ast.ClassDef) else "def"
            tail = ":" if kind == "class" else "():"
            keep[node.lineno] = [" " * node.col_offset + f"{kind} {node.name}{tail}"]
        first = min([fn.lineno] + [d.lineno for d in fn.decorator_list])
        keep[first] = lines[first - 1 : fn.end_lineno]
    return "\n\n".join("\n".join(keep[n]) for n in sorted(keep)) + "\n"


def copy(dest, base, refs):
    """Write the functions `refs` (``path:qualname``) of the checkout `base` under
    `dest`; the files written."""
    by_file = defaultdict(list)
    for ref in refs:
        path, _, qualname = ref.partition(":")
        by_file[path].append(qualname)
    out = []
    for path, qualnames in by_file.items():
        target = Path(dest, path + SUFFIX)
        source = Path(base, path).read_text(encoding="utf-8")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(trimmed(source, qualnames), encoding="utf-8")
        out.append(target)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("dest", help="corpus directory of one project")
    ap.add_argument("base", help="checkout the functions are read from")
    ap.add_argument("refs", nargs="+", help="path.py:qualname of a function")
    a = ap.parse_args(argv)
    for path in copy(a.dest, a.base, a.refs):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
