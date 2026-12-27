"""Print the vectorize findings of Python source, or the source with them applied.

    python tools/vectorize_forms.py [FILE ...] [--likely] [--apply]

Each FILE (stdin when none) is scanned as `pysayme vectorize` scans a module, with no
project, configuration or allowlist. ``--apply`` prints the module with each loop
replaced by its numpy form instead, to run or diff against the original.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

from pysayme import Config, vectorize
from pysayme.vecexpr import _text


class _Swap(ast.NodeTransformer):
    def __init__(self, swaps):
        self.swaps = swaps

    def visit(self, node):
        new = self.swaps.get(id(node))
        return new if new is not None else self.generic_visit(node)


def code(finding) -> str | None:
    """The numpy form of `finding` as code, or None when it is advice in words."""
    text = finding.after.split("  #")[0]
    try:
        ast.parse(text)
    except SyntaxError:
        return None
    return text


def findings(source: str, name: str = "<stdin>", likely: bool = False) -> list:
    """The findings of `source`, the likely tier only when asked for."""
    found = vectorize.scan(source, name, Config())
    return [f for f in found if likely or f.tier == vectorize.PROVED]


def rewritten(source: str, found) -> str:
    """The module `source` with the code of each of `found` replaced by its numpy
    form; a finding that is advice is left as it stands."""
    tree = ast.parse(source)
    swaps = {}
    for f in found:
        text = code(f)
        if text is None:
            continue
        node = next(
            n
            for n in ast.walk(tree)
            if getattr(n, "lineno", None) == f.line and _text(n) == f.source
        )
        if isinstance(node, ast.stmt):
            swaps[id(node)] = ast.parse(text).body
        else:
            swaps[id(node)] = ast.parse(text, mode="eval").body
    return ast.unparse(ast.fix_missing_locations(_Swap(swaps).visit(tree)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("files", nargs="*")
    parser.add_argument("--likely", action="store_true")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    sources = [(name, Path(name).read_text(encoding="utf-8")) for name in args.files]
    for name, text in sources or [("<stdin>", sys.stdin.read())]:
        found = findings(text, name, args.likely)
        print(rewritten(text, found) if args.apply else "\n".join(map(str, found)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
