"""Probe isolation on first import."""

import pytest

from conftest import collect, write_tree
from pysayme.cli import main


@pytest.mark.parametrize("options", [(), ("--probe-jobs", "2"), ("--probe-warmup",)])
def test_cold_import_replays(tmp_path, monkeypatch, options):
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    project = """
import numpy as np

def make():
    return np.ones(65536, dtype=bool)

def compute():
    return len(make())
"""
    if "--probe-warmup" in options:
        project += """
from pathlib import Path
if not Path("cache").exists():
    Path("cache").write_bytes(b"warm")
"""
    write_tree(
        tmp_path,
        {
            "proj.py": project,
            "tests/test_import.py": """
                def test_first():
                    from proj import compute
                    assert compute() == 65536
            """,
        },
    )
    facts = collect(
        tmp_path,
        tmp_path / "facts",
        "--backend",
        "probes",
        "--void-only",
        *options,
        passed=True,
    )
    assert not facts.skipped
    assert [(row["func"], row["void"]) for row in facts.probes] == [
        ("proj.py:make", True)
    ]


@pytest.mark.parametrize("warmup", [False, True])
def test_hint_for_import_writes_before_warmup(tmp_path, capsys, warmup):
    write_tree(
        tmp_path,
        {
            "pyproject.toml": """
                [tool.pysayme]
                roots = ["tests"]
            """,
            "libcache.py": """
                from pathlib import Path
                Path("fonts.json").write_bytes(b"fonts")
            """,
            "tests/test_first.py": """
                def test_import():
                    import libcache

                def test_save():
                    from pathlib import Path
                    Path("result").write_bytes(b"data")
            """,
        },
    )
    path = tmp_path / "facts"
    options = ["--probe-warmup"] if warmup else []
    facts = collect(tmp_path, path, "--backend", "probes", *options, passed=True)
    assert len(facts.skipped) == 2
    assert main(["churn", "report", str(path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    imported = next(line for line in lines if "'fonts.json'" in line)
    ordinary = next(line for line in lines if "'result'" in line)
    assert ("try --probe-warmup" in imported) is not warmup
    assert "--probe-warmup" not in ordinary
