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


def measure(repo: Path, package: str, revision: str = "HEAD") -> dict:
    """Hash complete ordered records and time the scan calls separately."""
    commit = resolve(repo, revision)
    cfg, digest = Config(), sha256()
    loops, costs = 0, Counter()
    kinds, tiers = Counter(), Counter()
    count = 0
    for name, source in sources(repo, package, commit):
        count += 1
        loops += sum(
            isinstance(n, (ast.For, ast.While))
            for n in ast.walk(ast.parse(source, name))
        )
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
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def snapshot_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("repo", type=Path)
    parser.add_argument("package")
    parser.add_argument("--revision", default="HEAD")
    return parser


def main():
    args = snapshot_parser(__doc__).parse_args()
    print(
        json.dumps(
            measure(args.repo, args.package, args.revision), indent=2, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
