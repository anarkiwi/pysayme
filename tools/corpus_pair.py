"""Copy functions out of a checkout into the judged-pair corpus (tests/corpus).

    python tools/corpus_pair.py DEST BASE [--defs] path.py:qualname [...]

Writes ``DEST/path.py.txt`` per file: its named functions, each under a bare
``class`` or ``def`` line per enclosing definition, so qualified names are kept,
after the module's ``from ... import`` lines cut to the names those functions
load. With ``--defs`` (a library's file), a stub also stands for each module-level
definition they load, so a callee's identity is what it was in the checkout.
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


def context(tree, loaded, defs):
    """{line: [text]} of `tree`'s top-level ``from`` imports cut to the names in
    `loaded`, and with `defs` a stub of each top-level definition among them."""
    keep = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            names = [a for a in node.names if (a.asname or a.name) in loaded]
            if names:
                cut = ast.ImportFrom(node.module, names, node.level)
                keep[node.lineno] = [ast.unparse(cut)]
        elif defs and isinstance(node, extract.DEFS) and node.name in loaded:
            kind = "class" if isinstance(node, ast.ClassDef) else "def"
            tail = ": ..." if kind == "class" else "(): ..."
            keep[node.lineno] = [f"{kind} {node.name}{tail}"]
    return keep


def trimmed(source, qualnames, defs=False):
    """`source` cut to the functions `qualnames`, a stub line for each
    definition that encloses one, and their `context`."""
    tree, lines = ast.parse(source), source.splitlines()
    keep, loaded = {}, set()
    for qualname in qualnames:
        *outer, fn = chain(tree, qualname)
        loaded |= {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
        for node in outer:
            kind = "class" if isinstance(node, ast.ClassDef) else "def"
            tail = ":" if kind == "class" else "():"
            keep[node.lineno] = [" " * node.col_offset + f"{kind} {node.name}{tail}"]
        first = min([fn.lineno] + [d.lineno for d in fn.decorator_list])
        keep[first] = lines[first - 1 : fn.end_lineno]
    keep = {**context(tree, loaded, defs), **keep}
    return "\n\n".join("\n".join(keep[n]) for n in sorted(keep)) + "\n"


def copy(dest, base, refs, defs=False):
    """Write the functions `refs` (``path:qualname``) of the checkout `base` under
    `dest`, with `defs` as `trimmed` takes it; the files written."""
    by_file = defaultdict(list)
    for ref in refs:
        path, _, qualname = ref.partition(":")
        by_file[path].append(qualname)
    out = []
    for path, qualnames in by_file.items():
        target = Path(dest, path + SUFFIX)
        source = Path(base, path).read_text(encoding="utf-8")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(trimmed(source, qualnames, defs), encoding="utf-8")
        out.append(target)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("dest", help="corpus directory of one project")
    ap.add_argument("base", help="checkout the functions are read from")
    ap.add_argument("refs", nargs="+", help="path.py:qualname of a function")
    ap.add_argument("--defs", action="store_true", help="stub the callees' defs")
    a = ap.parse_args(argv)
    for path in copy(a.dest, a.base, a.refs, a.defs):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
