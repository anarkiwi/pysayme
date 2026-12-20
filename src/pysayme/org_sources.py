"""Read Python blobs at a pinned GitHub branch tip without checking out a tree."""

import hashlib
import json
import subprocess
from collections import defaultdict
from urllib.parse import quote

from tqdm import tqdm


def _api(endpoint, *options, raw=False):
    try:
        data = subprocess.run(
            ["gh", "api", endpoint, *options],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=90,
            check=True,
        ).stdout
        return data if raw else json.loads(data)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"{endpoint}: gh exited {exc.returncode}") from None
    except (subprocess.TimeoutExpired, OSError, ValueError) as exc:
        raise RuntimeError(f"{endpoint}: {type(exc).__name__}") from None


def repositories(owner):
    """List repositories visible to gh, including private collaborations."""
    account = quote(owner, safe="")
    if _api(f"users/{account}")["type"] == "Organization":
        routes = [f"orgs/{account}/repos?type=all"]
    elif _api("user")["login"].casefold() == owner.casefold():
        routes = ["user/repos?affiliation=owner"]
    else:
        routes = [f"users/{account}/repos?type=owner", "user/repos?visibility=private"]
    found = {}
    for route in routes:
        pages = _api(f"{route}&per_page=100", "--paginate", "--slurp")
        for page in pages:
            for repo in page:
                if repo["owner"]["login"].casefold() == owner.casefold():
                    found[repo["name"]] = repo
    return list(found.values())


def _files(base, tree):
    pending = [("", tree)]
    while pending:
        prefix, sha = pending.pop()
        endpoint = f"{base}/git/trees/{sha}"
        result = _api(f"{endpoint}?recursive=1")
        expand = result["truncated"]
        if expand:
            result = _api(endpoint)
            if result["truncated"]:
                raise RuntimeError(f"{endpoint}: incomplete tree")
        for entry in result["tree"]:
            path = prefix + entry["path"]
            if expand and entry["type"] == "tree":
                pending.append((path + "/", entry["sha"]))
            if entry["mode"] in ("100644", "100755") and path.endswith(".py"):
                yield path, entry["sha"], entry["size"]


def _groups(files):
    """Limit GraphQL query width and aggregate source bytes per request."""
    group = []
    size = 0
    for file in files:
        if group and (len(group) >= 64 or size + file[1] > 1024**2):
            yield group
            group, size = [], 0
        group.append(file)
        size += file[1]
    if group:
        yield group


def _texts(owner, name, group):
    fields = " ".join(
        f'b{i}:object(oid:"{oid}"){{... on Blob{{text}}}}'
        for i, (oid, _) in enumerate(group)
    )
    query = (
        "query($owner:String!,$name:String!){repository(owner:$owner,name:$name){"
        + fields
        + "}}"
    )
    return _api(
        "graphql", "-f", "query=" + query, "-f", "owner=" + owner, "-f", "name=" + name
    )["data"]["repository"]


def _matches(data, oid):
    """Git object identity detects transcoded or truncated GraphQL text."""
    digest = hashlib.sha1(f"blob {len(data)}\0".encode(), usedforsecurity=False)
    digest.update(data)
    return digest.hexdigest() == oid


def sources(owner, repo):
    """Set repo['sha'] and yield (relative path, original bytes) for regular .py files."""
    name = repo["name"]
    base = f"repos/{quote(owner,safe='')}/{quote(name,safe='')}"
    if repo.get("size") == 0 and not _api(f"{base}/branches?per_page=1"):
        return
    branch = quote(repo["default_branch"], safe="")
    commit = _api(f"{base}/branches/{branch}")["commit"]
    repo["sha"] = commit["sha"]
    files = defaultdict(list)
    for path, oid, size in _files(base, commit["commit"]["tree"]["sha"]):
        files[oid, size].append(path)
    graphql = True
    with tqdm(
        total=len(files), desc=name, unit="blob", leave=False, disable=None
    ) as progress:
        for group in _groups(files):
            texts = {}
            if graphql and len(group) > 1:
                try:
                    texts = _texts(owner, name, group) or {}
                except RuntimeError:
                    graphql = False
            for i, (oid, size) in enumerate(group):
                text = (texts.get(f"b{i}") or {}).get("text")
                data = text.encode() if text is not None else None
                if data is None or not _matches(data, oid):
                    data = _api(
                        f"{base}/git/blobs/{oid}",
                        "-H",
                        "Accept: application/vnd.github.raw+json",
                        raw=True,
                    )
                    if not _matches(data, oid):
                        raise RuntimeError(f"{base}: inconsistent blob {oid}")
                progress.update()
                for path in files[oid, size]:
                    yield path, data
