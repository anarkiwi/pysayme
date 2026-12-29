"""Measure the two numerical scans on a committed package without importing it."""

import argparse
import ast
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
import resource
import tarfile
from time import perf_counter

from tqdm import tqdm

from gate_history import git
from pysayme.process import maxrss_bytes
from pysayme import Config, advise, vectorize


def resolve(repo, revision):
    """Resolve a revision once so a moving ref cannot change the snapshot."""
    return (
        git(repo, "rev-parse", "--verify", "--end-of-options", revision + "^{commit}")
        .decode()
        .strip()
    )


def sources(repo, package, commit):
    """Yield paths and UTF-8 text from the committed package."""
    data = git(repo, "archive", commit, "--", f":(glob){package}/**/*.py")
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        files = [entry for entry in archive if entry.isfile()]
        for entry in tqdm(files, desc=package, unit="file"):
            name = entry.name
            source = archive.extractfile(entry).read().decode()
            yield name, source


def inventory(tree, cfg, report):
    """Count loop kinds and validate the graph on every supported function."""
    for _, fn, scope in vectorize.scopes(tree, cfg):
        if fn is None:
            continue
        iterations = scope.iterations()
        if not iterations:
            continue
        report["forms"].update(i.kind for i in iterations.values())
        report["scalar_reads"].update(scope.scalar_hints().values())
        for loop in iterations:
            effects = scope.effects(loop)
            report["dependencies"][effects.dependency] += 1
            calls = effects.containers
            report["calls"].update(
                observe=len(calls.observers),
                append=len(calls.appends),
                unresolved=len(calls.unresolved),
            )
        graph = scope.graph()
        if not graph.complete:
            report["coverage"]["incomplete"] += len(iterations)
            report["unsupported"].update(
                {kind: len(iterations) for kind in graph.unsupported}
            )
            continue
        facts = scope.flow()
        assert iterations.keys() == graph.loops.keys()
        for loop in graph.loops.values():
            if loop.header not in facts.reachable:
                report["coverage"]["unreachable"] += 1
                continue
            report["coverage"]["reachable"] += 1
            assert all(
                facts.dominates(loop.header, block)
                for block in loop.blocks
                if block in facts.reachable
            )


def measure(repo: Path, package: str, revision: str = "HEAD", *, flow=False) -> dict:
    """Hash complete ordered records and time the scan calls separately."""
    commit = resolve(repo, revision)
    cfg, digest = Config(), sha256()
    loops, costs = 0, Counter()
    kinds, tiers = Counter(), Counter()
    report = {
        key: Counter()
        for key in (
            "forms",
            "coverage",
            "unsupported",
            "scalar_reads",
            "dependencies",
            "calls",
        )
    }
    count = 0
    for name, source in sources(repo, package, commit):
        count += 1
        tree = ast.parse(source, name)
        loops += sum(isinstance(n, (ast.For, ast.While)) for n in ast.walk(tree))
        if flow:
            inventory(tree, cfg, report)
        del tree
        start = perf_counter()
        advice = advise.scan(source, name, cfg)
        middle = perf_counter()
        findings = vectorize.scan(source, name, cfg)
        costs["vectorize"] += perf_counter() - middle
        costs["advise"] += middle - start
        kinds.update(item.kind for item in advice)
        tiers.update(item.tier for item in findings)
        digest.update(
            json.dumps([name, advice, findings], separators=(",", ":")).encode()
        )
    return {
        **({"flow": report} if flow else {}),
        "commit": commit,
        "package": package,
        "python": platform.python_version(),
        "files": count,
        "loops": loops,
        "advice": kinds.total(),
        "findings": tiers.total(),
        "kinds": kinds,
        "tiers": tiers,
        "digest": digest.hexdigest(),
        "seconds": costs,
        "peak_kib": maxrss_bytes(resource.getrusage(resource.RUSAGE_SELF)) // 1024,
    }


def snapshot_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("repo", type=Path)
    parser.add_argument("package")
    parser.add_argument("--revision", default="HEAD")
    return parser


def main():
    parser = snapshot_parser(__doc__)
    parser.add_argument(
        "--flow", action="store_true", help="validate loop graphs and count coverage"
    )
    args = parser.parse_args()
    print(json.dumps(measure(**vars(args)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
