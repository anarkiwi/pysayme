"""Advisory cross-repository groups of normalized Python bodies."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatchcase
from pathlib import Path
from urllib.parse import quote

from tqdm import tqdm

from . import extract, org_sources
from .config import Config


def arguments(sub):
    """Register the read-only organization audit."""
    p = sub.add_parser(
        "org", help="find shared Python bodies across GitHub repositories"
    )
    p.add_argument("owner", help="GitHub organization or user")
    p.add_argument("--repo", action="append", default=[], metavar="GLOB")
    p.add_argument("--exclude", action="append", default=[], metavar="REPO/PATH_GLOB")
    p.add_argument("--include-forks", action="store_true")
    p.add_argument("--include-archived", action="store_true")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--min-shingles", type=int, default=Config.min_shingles)
    p.add_argument("--report", type=Path)


def _scan(args, repo):
    name = repo["name"]
    errors = []
    entries = []
    files = 0
    try:
        for path, data in org_sources.sources(args.owner, repo):
            if any(fnmatchcase(f"{name}/{path}", p) for p in args.exclude):
                continue
            try:
                tree = extract.parse_source(data, filename=path)
                shapes = list(extract.shapes(tree, args.min_shingles))
            except (SyntaxError, ValueError, RecursionError, OverflowError) as error:
                errors.append(f"{name}/{path} ({type(error).__name__})")
                continue
            files += 1
            for tokens, function, line in shapes:
                entries.append(
                    (
                        tokens,
                        {
                            "repo": name,
                            "path": path,
                            "function": function,
                            "line": line,
                        },
                    )
                )
    except RuntimeError as error:
        errors.append(f"{name} ({error})")
    info = {
        "repo": name,
        "sha": repo.get("sha"),
        "files": files,
        "functions": len(entries),
    }
    return info, entries, errors


def _group(owner, commits, tokens, locations):
    locations.sort(key=lambda loc: (loc["repo"], loc["path"], loc["line"]))
    for loc in locations:
        name = loc["repo"]
        loc["url"] = (
            f"https://github.com/{owner}/{name}/blob/{commits[name]}/"
            f"{quote(loc['path'])}#L{loc['line']}"
        )
    count = len({item["repo"] for item in locations})
    return {"repositories": count, "tokens": len(tokens), "locations": locations}


def audit(args):
    """Group exact normalized token sequences in one index across all projects."""
    selected = [
        repo
        for repo in org_sources.repositories(args.owner)
        if not repo["disabled"]
        and (args.include_forks or not repo["fork"])
        and (args.include_archived or not repo["archived"])
        and (not args.repo or any(fnmatchcase(repo["name"], p) for p in args.repo))
    ]
    selected.sort(key=lambda r: r["name"])
    index = defaultdict(list)
    repositories = []
    errors = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = pool.map(lambda repo: _scan(args, repo), selected)
        for info, entries, warnings in tqdm(
            results, total=len(selected), desc="Repositories", disable=None
        ):
            repositories.append(info)
            errors.extend(warnings)
            for tokens, location in entries:
                index[tokens].append(location)
    commits = {r["repo"]: r["sha"] for r in repositories}
    groups = [
        _group(args.owner, commits, tokens, locations)
        for tokens, locations in index.items()
        if len(locations) > 1
        and any(loc["repo"] != locations[0]["repo"] for loc in locations)
    ]
    groups.sort(
        key=lambda g: (-g["repositories"], -g["tokens"], g["locations"][0]["url"])
    )
    return {
        "owner": args.owner,
        "repositories": repositories,
        "groups": groups,
        "errors": errors,
    }


def run(args):
    """Print ranked candidates, preserving every location in the JSON report."""
    named = args.owner.isascii() and args.owner.replace("-", "0").isalnum()
    if not named or args.owner.startswith("-") or min(args.top, args.min_shingles) < 1:
        print("Provide a GitHub owner and positive limits.", file=sys.stderr)
        return 2
    try:
        report = audit(args)
        if args.report:
            args.report.write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
    except (RuntimeError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(
        f"{len(report['groups'])} shared bodies across {len(report['repositories'])} repositories"
    )
    for group in report["groups"][: args.top]:
        print(
            f"{group['repositories']} repositories, {group['tokens']} normalized tokens"
        )
        for loc in group["locations"]:
            print(f"  {loc['function']} {loc['url']}")
    for error in report["errors"]:
        print(f"Warning: {error!r}", file=sys.stderr)
    return 2 if report["errors"] else 0
