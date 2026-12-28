"""The numerical baseline measures committed package sources at a fixed revision."""

import json
import sys
from pathlib import Path

from conftest import write_tree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

# pylint: disable=wrong-import-position,wrong-import-order,import-error
from gate_history import git
from numerical_baseline import main, measure

DOT = """
import numpy as np


def dot(x: np.ndarray, y: np.ndarray):
    acc = 0.0
    for i in range(len(x)):
        acc += x[i] * y[i]
    return acc
"""


def _commit(repo):
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "fixture")


def test_committed_package_baseline(tmp_path, monkeypatch, capsys):
    repo = write_tree(
        tmp_path / "repo",
        {
            "pkg/core/dot.py": DOT,
            "pkg/main.py": "while False:\n    pass\n",
            "pkg/notes.txt": DOT,
            "pkg_extra/copy.py": DOT,
        },
    )
    git(repo, "init", "-q")
    _commit(repo)
    first = measure(repo, "pkg")
    assert first["files"] == 2
    assert first["loops"] == 2
    assert first["findings"] == first["advice"] == 1

    write_tree(repo, {"pkg/core/dot.py": DOT.replace("def dot", "def product")})
    assert measure(repo, "pkg")["digest"] == first["digest"]
    _commit(repo)
    changed = measure(repo, "pkg")
    assert changed["findings"] == changed["advice"] == 1
    assert changed["digest"] != first["digest"]
    monkeypatch.setattr(
        sys, "argv", ["baseline", str(repo), "pkg", "--revision", "HEAD~1"]
    )
    main()
    previous = json.loads(capsys.readouterr().out)
    assert previous["digest"] == first["digest"]
    assert previous["tiers"] == {"proved": 1}
    assert previous["kinds"] == {"VECTORIZE": 1}
