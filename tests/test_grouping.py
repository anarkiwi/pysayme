"""Monorepo copy groups retain the pair gate's decisions."""

from conftest import UNRELATED, write_tree
from pysayme import cli, extract


def test_group_monorepo(tmp_path, capsys, monkeypatch):
    write_tree(
        tmp_path,
        {
            "pyproject.toml": '[tool.pysayme]\ndists = []\nroots = ["."]',
            "services/one/pyproject.toml": "",
            "services/two/pyproject.toml": "",
            "services/one/a.py": UNRELATED,
            "services/one/b.py": UNRELATED,
            "services/two/c.py": UNRELATED,
            "services/one/use.py": "from . import a\nfrom .a import unrelated",
            "main.py": "def load():\n    import one.b as work",
            "broken.py": "def (",
        },
    )
    paths = []
    parse = extract.parse

    def record(path):
        paths.append(path)
        return parse(path)

    monkeypatch.setattr(extract, "parse", record)
    args = [
        "check",
        "--config",
        str(tmp_path / "pyproject.toml"),
        "--group",
        "--jobs",
        "1",
    ]
    assert cli.main(args) == 1
    assert len(paths) == len(set(paths)) == 6
    out = capsys.readouterr().out
    assert "1 copy group from 3 pairs" in out
    assert "16 repeated lines (estimated), 3 locations" in out
    assert "services/one <-> services/two: 8" in out
    assert "services/one <-> services/one: 8" in out
    assert out.count("1 importing file") == 2
    assert "c.py:1 unrelated (no static importers found)" in out


def test_group_preserves_noncopy_findings(project, capsys):
    args = ["check", "--config", str(project / "pyproject.toml"), "--group"]
    assert cli.main(args) == 1
    out = capsys.readouterr().out
    assert "fakelib:accumulate" in out and "dependency fakelib" in out
    assert "pipeline inlines" in out and "PALETTE" in out
    config = project / "pyproject.toml"
    with config.open("a") as stream:
        stream.write(
            '\n[tool.pysayme.allow]\n"proj/mod.py:mysum -> fakelib:accumulate" = "fixture"\n'
        )
    assert cli.main(args) == 1
    assert "copy group" not in capsys.readouterr().out
    assert cli.main([*args, "--all"]) == 1
    assert "fakelib:accumulate" in capsys.readouterr().out


def test_repeated_line_ranking_and_package_import(tmp_path, capsys):
    short = "def cost(xs):\n    return sum(x.value * x.weight for x in xs if x.active)"
    write_tree(
        tmp_path,
        {
            "pyproject.toml": "[tool.pysayme]\ndists = []",
            "a/__init__.py": short,
            "b/short.py": short,
            "a/big.py": UNRELATED,
            "b/big.py": UNRELATED,
            "consumer.py": "import a.big",
        },
    )
    args = ["check", "--config", str(tmp_path / "pyproject.toml"), "--group"]
    assert cli.main(args) == 1
    out = capsys.readouterr().out
    assert out.index("8 repeated lines") < out.index("2 repeated lines")
    assert "a/__init__.py:1 cost (1 importing file)" in out
    assert "a <-> b: 10" in out
