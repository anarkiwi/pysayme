"""Cross-project grouping and source provenance."""

import json

from pysayme import cli, org_sources

_BODY = b"""def process(items):
    result = []
    for item in items:
        if item and item.isalpha():
            result.append(item.lower())
    return sorted(result)
"""


def _repo(name, **flags):
    return {"name": name, "fork": False, "archived": False, "disabled": False, **flags}


def test_org_matches_only_across_projects(monkeypatch, tmp_path, capsys):
    repos = [
        _repo("a"),
        _repo("b"),
        _repo("c"),
        _repo("d", fork=True),
        _repo("e", archived=True),
        _repo("f", disabled=True),
    ]

    def files(owner, repo):
        assert owner == "acme"
        repo["sha"] = "abc"
        name = repo["name"]
        if name == "a":
            yield "local.py", _BODY.replace(b"lower", b"upper") * 2
            yield "copy.py", _BODY
        yield "x #1.py", _BODY.replace(b"item", b"row").replace(b"process", b"convert")
        yield "vendor/lib.py", _BODY.replace(b"lower", b"swapcase")

    monkeypatch.setattr(org_sources, "repositories", lambda _: repos)
    monkeypatch.setattr(org_sources, "sources", files)
    path = tmp_path / "shared.json"
    args = ["org", "acme", "--report", str(path)]
    assert cli.main([*args, "--exclude", "*/vendor/*"]) == 0
    report = json.loads(path.read_text(encoding="utf-8"))
    assert len(report["repositories"]) == 3
    (group,) = report["groups"]
    assert group["repositories"] == 3 and len(group["locations"]) == 4
    assert (
        group["locations"][1]["url"]
        == "https://github.com/acme/a/blob/abc/x%20%231.py#L1"
    )
    assert "convert" in capsys.readouterr().out
    assert (
        cli.main(
            [
                *args,
                "--repo",
                "[def]",
                "--include-archived",
                "--include-forks",
                "--top",
                "1",
            ]
        )
        == 0
    )
    report = json.loads(path.read_text(encoding="utf-8"))
    assert [r["repo"] for r in report["repositories"]] == ["d", "e"]
    assert len(report["groups"]) == 2
    assert capsys.readouterr().out.count("normalized tokens") == 1


def test_partial_and_invalid_scans(monkeypatch, capsys):
    def broken(owner, repo):
        yield "bad.py", b"def ("
        raise RuntimeError(f"{owner}/{repo['name']} inaccessible")

    def unavailable(owner):
        raise RuntimeError(owner + " unavailable")

    monkeypatch.setattr(org_sources, "repositories", lambda _: [_repo("app")])
    monkeypatch.setattr(org_sources, "sources", broken)
    assert cli.main(["org", "acme"]) == 2
    errors = capsys.readouterr().err
    assert "SyntaxError" in errors and "inaccessible" in errors
    monkeypatch.setattr(org_sources, "repositories", unavailable)
    assert cli.main(["org", "acme"]) == 2
    assert "acme unavailable" in capsys.readouterr().err
    assert cli.main(["org", "../bad"]) == 2
    assert "GitHub owner" in capsys.readouterr().err
