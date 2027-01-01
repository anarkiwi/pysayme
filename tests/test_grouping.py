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
            "other.py": "import a.extension\nimport external.module",
        },
    )
    args = ["check", "--config", str(tmp_path / "pyproject.toml"), "--group"]
    assert cli.main(args) == 1
    out = capsys.readouterr().out
    assert out.index("8 repeated lines") < out.index("2 repeated lines")
    assert "a/__init__.py:1 cost (2 importing files)" in out
    assert "a <-> b: 10" in out


def test_import_counts_disambiguate_projects_and_names(tmp_path, capsys):
    write_tree(
        tmp_path,
        {
            "pyproject.toml": "[tool.pysayme]\ndists = []",
            "services/a/pyproject.toml": "",
            "services/b/pyproject.toml": "",
            "services/c/pyproject.toml": "",
            "services/a/utils.py": UNRELATED,
            "services/b/utils.py": UNRELATED,
            "services/c/utils/flow.py": UNRELATED,
            "services/a/consumer.py": "from utils import flow\nimport utils as u",
            "services/b/consumer.py": "from . import utils\nfrom .utils import *",
            "shared.py": "import utils\nfrom utils import unrelated",
        },
    )
    assert (
        cli.main(["check", "--config", str(tmp_path / "pyproject.toml"), "--group"])
        == 1
    )
    out = capsys.readouterr().out
    for name in ("a", "b"):
        assert (
            f"{name}/utils.py:1 unrelated (1 importing file, 1 ambiguous importing file)"
            in out
        )
    assert "utils/flow.py:1 unrelated (no static importers found)" in out


def test_external_root_relative_imports_never_match_suffixes(tmp_path, capsys):
    write_tree(
        tmp_path,
        {
            "scan/pyproject.toml": """
                [tool.pysayme]
                dists = []
                roots = [".", "../lib", "../sibling"]
            """,
            "scan/other/lib/pkg/utils.py": UNRELATED,
            "lib/pkg/utils.py": UNRELATED,
            "lib/pkg/nested/use.py": "from .. import utils",
            "sibling/utils.py": UNRELATED,
            "sibling/use.py": "import utils",
        },
    )
    args = ["check", "--config", str(tmp_path / "scan/pyproject.toml"), "--group"]
    assert cli.main(args) == 1
    out = capsys.readouterr().out
    assert "../lib/pkg/utils.py:1 unrelated (1 importing file)" in out
    assert "other/lib/pkg/utils.py:1 unrelated (no static importers found)" in out
    assert "../sibling/utils.py:1 unrelated (1 importing file)" in out


def test_weaker_copy_edges_cannot_bridge_groups(tmp_path, capsys):
    variant = UNRELATED.replace("ln.rstrip()", "ln.upper()")
    write_tree(
        tmp_path,
        {
            "pyproject.toml": "[tool.pysayme]\ndists = []\nambiguous = true",
            "one/original.py": UNRELATED,
            "one/copy.py": UNRELATED,
            "two/original.py": variant,
            "two/copy.py": variant,
        },
    )
    assert (
        cli.main(["check", "--config", str(tmp_path / "pyproject.toml"), "--group"])
        == 1
    )
    out = capsys.readouterr().out
    assert "2 copy groups from 2 pairs" in out
    assert "4 weak links outside copy groups" in out
    assert out.count("score=") == 4
    assert "one <-> two" not in out
