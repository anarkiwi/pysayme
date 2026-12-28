"""Control using only directly annotated parameters at the requested reads."""

import ast

from tqdm import tqdm

from pysayme.vecexpr import _own


def infer(root, queries):
    """Match parameter annotations within each function's lexical scope."""
    facts = {(path, *pos): "unknown" for path, locs in queries.items() for pos in locs}
    for path, positions in tqdm(queries.items(), desc="Annotations", unit="file"):
        if not positions:
            continue
        tree = ast.parse((root / path).read_text(encoding="utf8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            args = fn.args
            kinds = {}
            for arg in args.posonlyargs + args.args + args.kwonlyargs:
                ann = arg.annotation
                if isinstance(ann, ast.Name) and ann.id in ("int", "bool", "float"):
                    kinds[arg.arg] = ann.id
            if kinds:
                for node in _own(fn.body):
                    if (
                        isinstance(node, ast.Name)
                        and node.id in kinds
                        and (node.lineno, node.col_offset) in positions
                    ):
                        facts[path, node.lineno, node.col_offset] = kinds[node.id]
    return facts
