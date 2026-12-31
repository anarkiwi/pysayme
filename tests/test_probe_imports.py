"""Probe isolation on first import."""

import pytest

from conftest import collect, write_tree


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
