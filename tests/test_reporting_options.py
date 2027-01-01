"""Group membership and workload coverage in the CLI reports."""

import marshal

import pytest

from conftest import UNRELATED, write_tree
from pysayme.cli import main


def test_threshold_changes_grouping_without_changing_gate(tmp_path, capsys):
    write_tree(
        tmp_path,
        {
            "pyproject.toml": "[tool.pysayme]\ndists = []",
            "one/first.py": UNRELATED,
            "two/second.py": UNRELATED.replace("ln.rstrip()", "ln.upper()"),
        },
    )
    args = ["check", "--config", str(tmp_path / "pyproject.toml")]
    assert main([*args, "--group"]) == 1
    assert "1 weak link" in capsys.readouterr().out
    assert main([*args, "--group", "--group-threshold", "0.45"]) == 1
    grouped = capsys.readouterr().out
    assert "1 copy group from 1 pair" in grouped and "one <-> two: 8" in grouped
    assert main([*args, "--group-threshold", "0", "--copy", "1", "--inlined", "1"]) == 0
    assert "copy group" not in capsys.readouterr().out


@pytest.mark.parametrize("score", ["-1", "1.1", "nan", "inf"])
def test_invalid_group_threshold(score, tmp_path, capsys):
    args = ["check", "--config", str(tmp_path / "pyproject.toml")]
    assert main([*args, "--group-threshold", score]) == 2
    assert "--group-threshold" in capsys.readouterr().err


def test_workload_lists_unseen_functions_without_advice(tmp_path, capsys):
    write_tree(
        tmp_path,
        {
            "pyproject.toml": '[tool.pysayme]\nroots = ["src"]',
            "src/work.py": """
                def seen(): return 1
                def short(): return 2
                class Pipeline:
                    @staticmethod
                    async def missing(x):
                        a = x * 2
                        b = x + 1
                        return a + b
            """,
            "lib/dependency.py": "def use(): return 1\ndef unused(): return 2",
        },
    )
    profile = tmp_path / "first.prof"
    seen = (str(tmp_path / "src/work.py"), 1, "seen")
    dep = (str(tmp_path / "lib/dependency.py"), 1, "use")
    profile.write_bytes(marshal.dumps(dict.fromkeys((seen, dep), (1, 1, 1, 1, {}))))
    args = [
        "advise", "--config", str(tmp_path / "pyproject.toml"),
        "--profile", str(profile), "--include-dependency", str(tmp_path / "lib"),
    ]  # fmt: skip
    assert main([*args, "--top", "1"]) == 0
    out, err = capsys.readouterr()
    assert "workload coverage 1/3" in err
    assert "4 lines  src/work.py:5 Pipeline.missing" in err
    assert "short" not in err and "unused" not in err and "Pipeline.missing" not in out
    assert main([*args, "--top", "0"]) == 0
    err = capsys.readouterr().err
    assert err.index("Pipeline.missing") < err.index("1 line  src/work.py:2 short")
    second = tmp_path / "second.prof"
    key = (str(tmp_path / "src/work.py"), 4, "missing")
    second.write_bytes(marshal.dumps({key: (1, 1, 1, 1, {})}))
    assert main([*args, "--profile", str(second), "--kind", "PARALLEL"]) == 0
    err = capsys.readouterr().err
    assert "workload coverage 2/3" in err and "Pipeline.missing" not in err
