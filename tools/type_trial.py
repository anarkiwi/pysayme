"""Measure the effect of inferred integer reads on the scalar invariant trial."""

import ast
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter

from tqdm import tqdm

from invariant_trial import native, trials
from numerical_baseline import resolve, snapshot_parser, sources
from pysayme.process import maxrss_bytes


def _scan(source, path, lookup):
    tree = ast.parse(source, path)
    eligible, hits = set(), set()
    for loop, _, ops, nodes in trials(tree, lookup):
        if ops:
            eligible.add((path, loop.lineno))
        for index in native(ops):
            node = nodes[index]
            hits.add(
                (path, loop.lineno, node.lineno, node.col_offset, ast.unparse(node))
            )
    return eligible, hits


def _collect(source, path):
    positions = set()

    def record(node):
        positions.add((node.lineno, node.col_offset))

    return positions, *_scan(source, path, record)


def measure(repo, package, revision, backend, root):
    commit = resolve(repo, revision)
    queries = {}
    baseline, known = set(), set()
    for path, source in sources(repo, package, commit):
        dest = root / path
        if not dest.resolve().is_relative_to(root):
            raise ValueError(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(source, encoding="utf8")
        positions, loops, hits = _collect(source, path)
        queries[path] = positions
        baseline.update(loops)
        known.update(hits)
    start = perf_counter()
    infer = import_module("infer_" + backend).infer
    facts = infer(root, queries)
    seconds = perf_counter() - start
    eligible, found = set(), set()
    for path in tqdm(queries, desc="Rescan", unit="file"):

        def lookup(node, name=path):
            return facts.get((name, node.lineno, node.col_offset), "unknown")

        loops, hits = _scan((root / path).read_text(encoding="utf8"), path, lookup)
        eligible.update(loops)
        found.update(hits)
    return {
        "commit": commit,
        "backend": backend,
        "files": len(queries),
        "queries": sum(map(len, queries.values())),
        "kinds": Counter(facts.values()),
        "baseline": len(baseline),
        "eligible": len(eligible),
        "new_loops": sorted(eligible - baseline),
        "new_hits": sorted(found - known),
        "infer_s": seconds,
        "peak_kib": maxrss_bytes(resource.getrusage(resource.RUSAGE_SELF)) // 1024,
        "child_peak_kib": maxrss_bytes(resource.getrusage(resource.RUSAGE_CHILDREN))
        // 1024,
    }


def main():
    parser = snapshot_parser(__doc__)
    parser.add_argument(
        "--backend",
        choices=("annotations", "mypy", "astroid", "pyright"),
        required=True,
    )
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        print(
            json.dumps(
                measure(**vars(args), root=Path(directory).resolve()),
                indent=2,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
