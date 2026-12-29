"""Read committed sources and declarative examples without executing project code."""

import ast
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile
from textwrap import dedent
import tomllib
from typing import NamedTuple

from tools.gate_history import git


class Program(NamedTuple):
    """A versioned input and its independently supplied expectations."""

    project: str
    revision: str
    path: str
    split: str
    source: str
    expected: dict

    @property
    def key(self):
        return sha256(json.dumps(self[:3] + (self.source,)).encode()).hexdigest()


def _string(node, names):
    if isinstance(node, ast.Name):
        return names[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _string(node.left, names) + _string(node.right, names)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    raise ValueError("expected a fixture string")


def _suite(path, source):
    """Read the test dictionaries statically, excluding input factories."""
    names = {}
    vector = path.endswith("test_vectorize.py")
    for stmt in ast.parse(source).body:
        if not isinstance(stmt, ast.Assign) or not isinstance(
            stmt.targets[0], ast.Name
        ):
            continue
        key = stmt.targets[0].id
        if key in {"HEAD", "HEAVY"}:
            names[key] = _string(stmt.value, names)
        if key not in {"CASES", "QUIET"}:
            continue
        for label, node in zip(stmt.value.keys, stmt.value.values, strict=True):
            name = _string(label, names)
            if vector:
                prefix = "import math, cmath\nimport numpy as np\n"
                expected = {"vectorize": []}
                if key == "CASES":
                    node, kind, target, _ = node.elts
                    expected["vectorize"] = [
                        _string(kind, names),
                        _string(target, names),
                    ]
            else:
                prefix = names["HEAD"]
                expected = {"advise": name if key == "CASES" else ""}
            yield f"{path}/{key}/{name}", prefix + dedent(
                _string(node, names)
            ), expected


def _snapshot(root, spec):
    repo = root / spec["repo"]
    commit = (
        git(
            repo,
            "rev-parse",
            "--verify",
            "--end-of-options",
            spec["revision"] + "^{commit}",
        )
        .decode()
        .strip()
    )
    data = git(repo, "archive", commit, "--", *spec["paths"])
    count = 0
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for file in archive:
            if not file.isfile() or not file.name.endswith((".py", ".py.txt")):
                continue
            source = archive.extractfile(file).read().decode()
            entries = (
                _suite(file.name, source)
                if spec.get("fixtures")
                else [(file.name, source, {})]
            )
            for path, text, expected in entries:
                count += 1
                yield Program(
                    spec["project"], commit, path, spec["split"], text, expected
                )
    if not count:
        raise ValueError(f"empty snapshot {spec['project']}")


def programs(manifest: Path):
    spec = tomllib.loads(manifest.read_text(encoding="utf-8"))
    for snapshot in spec.get("snapshot", []):
        yield from _snapshot(manifest.parent, snapshot)
    for case in spec.get("case", []):
        yield Program(
            case["family"],
            "inline",
            case["name"],
            case["split"],
            case["source"],
            case["expected"],
        )
