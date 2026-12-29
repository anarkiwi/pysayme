"""Read committed sources and declarative examples without executing project code."""

import ast
from collections import Counter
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


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _objective(task, value):
    if task == "affine":
        return isinstance(value, bool)
    return (
        task in ("scalar", "index", "fold")
        and isinstance(value, dict)
        and value.keys() == {"inside", "total"}
        and all(_integer(v) for v in value.values())
        and 0 <= value["inside"] <= value["total"]
    )


def _labels(spec, commit):
    """Index independently judged loops by exact repository path and source line."""
    labels = {}
    if not spec.get("label"):
        return labels
    if spec["split"] != "holdout" or spec["revision"] != commit or spec.get("fixtures"):
        raise ValueError(
            "loop labels require a full commit ID and a holdout source snapshot"
        )
    for item in spec["label"]:
        if item.keys() != {"path", "line", "task", "expected", "reason"}:
            raise ValueError(
                "loop label requires path, line, task, expected and reason"
            )
        path, line, task = item["path"], item["line"], item["task"]
        reason = item["reason"]
        valid_location = isinstance(path, str) and _integer(line) and line >= 1
        if not (
            valid_location
            and isinstance(reason, str)
            and reason.strip()
            and _objective(task, item["expected"])
        ):
            raise ValueError(f"invalid loop label at {path}:{line} for {task}")
        key = f"loop:{line}:{task}"
        targets = labels.setdefault(path, {})
        if key in targets:
            raise ValueError(f"duplicate loop label at {path}:{line} for {task}")
        targets[key] = {"expected": item["expected"], "reason": reason}
    return labels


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
    labels = _labels(spec, commit)
    data = git(repo, "archive", commit, "--", *spec["paths"])
    count = 0
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        selected = [
            file
            for file in archive
            if file.isfile() and file.name.endswith((".py", ".py.txt"))
        ]
        if labels:
            paths = Counter(file.name for file in selected)
            for path in labels:
                if paths[path] != 1:
                    raise ValueError(f"missing or ambiguous labeled source {path}")
        for file in selected:
            source = archive.extractfile(file).read().decode()
            entries = (
                _suite(file.name, source)
                if spec.get("fixtures")
                else [(file.name, source, labels.get(file.name, {}))]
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
        if any(task.startswith("loop:") for task in case["expected"]):
            raise ValueError("loop labels require a pinned holdout snapshot")
        yield Program(
            case["family"],
            "inline",
            case["name"],
            case["split"],
            case["source"],
            case["expected"],
        )
