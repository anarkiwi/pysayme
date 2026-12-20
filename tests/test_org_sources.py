"""GitHub source enumeration, path selection and preservation of original bytes."""

import hashlib
import json
import subprocess

import pytest

from pysayme.org_sources import repositories, sources

_BASE = "repos/Team/project"
_REPO = {"name": "project", "default_branch": "release/main"}


def _serve(monkeypatch, responses):
    def request(command, *, stdout, stderr, timeout, check):
        assert command[:2] == ["gh", "api"]
        assert stdout == subprocess.PIPE and stderr == subprocess.DEVNULL
        assert check and timeout > 0
        endpoint = command[2]
        if "per_page=100" in endpoint:
            assert command[3:] == ["--paginate", "--slurp"]
        if endpoint == "graphql":
            assert "query=" in command[4] and "owner=Team" in command
        value = responses[endpoint]
        if isinstance(value, Exception):
            raise value
        if isinstance(value, bytes):
            assert "Accept: application/vnd.github.raw+json" in command
        else:
            value = json.dumps(value).encode()
        return subprocess.CompletedProcess(command, 0, stdout=value)

    monkeypatch.setattr(subprocess, "run", request)


@pytest.mark.parametrize(
    "kind,login,route",
    [
        ("Organization", "other", "orgs/Team/repos?type=all"),
        ("User", "team", "user/repos?affiliation=owner"),
        ("User", "other", "users/Team/repos?type=owner"),
    ],
)
def test_owner_visibility(monkeypatch, kind, login, route):
    repo = {**_REPO, "owner": {"login": "Team"}}
    secret = {**repo, "name": "secret", "private": True}
    other = {**repo, "owner": {"login": "elsewhere"}}
    routes = {
        "users/Team": {"type": kind},
        "user": {"login": login},
        f"{route}&per_page=100": [[repo], [secret]],
    }
    if route.startswith("users/"):
        routes[f"{route}&per_page=100"] = [[repo]]
        routes["user/repos?visibility=private&per_page=100"] = [[other, secret]]
    _serve(monkeypatch, routes)
    assert repositories("Team") == [repo, secret]


def _file(path, data):
    oid = hashlib.sha1(
        b"blob %d\0" % len(data) + data, usedforsecurity=False
    ).hexdigest()
    return {
        "path": path,
        "type": "blob",
        "mode": "100644",
        "sha": oid,
        "size": len(data),
    }


def _responses(entries):
    return {
        f"{_BASE}/branches/release%2Fmain": {
            "commit": {"sha": "snapshot", "commit": {"tree": {"sha": "root"}}}
        },
        f"{_BASE}/git/trees/root?recursive=1": {"truncated": False, "tree": entries},
    }


def test_graphql_content_and_raw_fallback(monkeypatch):
    data = b"# coding: latin-1\n# \xff"
    legacy = _file("pkg/legacy.py", data)
    entries = [
        {**_file("run.py", b"print(1)"), "mode": "100755"},
        legacy,
        _file("another.py", b"print(1)"),
        _file("movie.bin", b"movie"),
        {**_file("link.py", b"target"), "mode": "120000"},
    ]
    routes = _responses(entries)
    routes["graphql"] = {
        "data": {"repository": {"b0": {"text": "print(1)"}, "b1": {"text": "changed"}}}
    }
    routes[f"{_BASE}/git/blobs/{legacy['sha']}"] = data
    _serve(monkeypatch, routes)
    repo = _REPO.copy()
    assert list(sources("Team", repo)) == [
        ("run.py", b"print(1)"),
        ("another.py", b"print(1)"),
        ("pkg/legacy.py", data),
    ]
    assert repo["sha"] == "snapshot"


def test_truncated_tree_and_unavailable_graphql(monkeypatch):
    files = [_file(f"{i}.py", str(i).encode()) for i in range(65)]
    routes = _responses(files)
    routes[f"{_BASE}/git/trees/root?recursive=1"]["truncated"] = True
    routes[f"{_BASE}/git/trees/root"] = {
        "truncated": False,
        "tree": [{"path": "pkg", "type": "tree", "mode": "040000", "sha": "nested"}],
    }
    routes[f"{_BASE}/git/trees/nested?recursive=1"] = {
        "truncated": False,
        "tree": files,
    }
    routes["graphql"] = subprocess.CalledProcessError(1, "gh", stderr=b"secret")
    for i, file in enumerate(files):
        routes[f"{_BASE}/git/blobs/{file['sha']}"] = str(i).encode()
    _serve(monkeypatch, routes)
    assert list(sources("Team", _REPO.copy())) == [
        (f"pkg/{i}.py", str(i).encode()) for i in range(65)
    ]


def test_failures_are_explicit(monkeypatch):
    file = _file("run.py", b"x")
    routes = _responses([file])
    blob = f"{_BASE}/git/blobs/{file['sha']}"
    routes[blob] = b"bad"
    _serve(monkeypatch, routes)
    with pytest.raises(RuntimeError, match="inconsistent blob"):
        list(sources("Team", _REPO.copy()))
    routes[blob] = subprocess.TimeoutExpired("gh", 90)
    with pytest.raises(RuntimeError, match="TimeoutExpired"):
        list(sources("Team", _REPO.copy()))
    routes[f"{_BASE}/git/trees/root?recursive=1"]["truncated"] = True
    routes[f"{_BASE}/git/trees/root"] = {"truncated": True}
    with pytest.raises(RuntimeError, match="incomplete tree"):
        list(sources("Team", _REPO.copy()))


def test_empty_repository(monkeypatch):
    _serve(monkeypatch, {f"{_BASE}/branches?per_page=1": []})
    assert not list(sources("Team", {**_REPO, "size": 0}))
