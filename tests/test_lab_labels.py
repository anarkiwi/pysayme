"""Independent loop judgments in multi-loop application snapshots."""

# pylint: disable=protected-access

import ast

import pytest

from tools.gate_history import git
from tools.lab import corpus, projections, store

SOURCE = """def compute(a, n):
    for i in range(n):
        a[i] = i
    for j in range(1, n):
        a[j] = a[j - 1]
    for k in range(n):
        a[k] = a[k * k]
"""
LABEL = {
    "path": "sample.py",
    "line": 4,
    "task": "affine",
    "expected": False,
    "reason": "Reads the preceding store",
}


@pytest.fixture(scope="module", name="snapshot")
def _snapshot(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("snapshot")
    git(tmp_path, "init", "-q")
    (tmp_path / "sample.py").write_text(SOURCE)
    git(tmp_path, "add", "sample.py")
    git(
        tmp_path,
        "-c",
        "user.name=lab",
        "-c",
        "user.email=lab@example.org",
        "commit",
        "-qm",
        "input",
    )
    return {
        "project": "app",
        "repo": str(tmp_path),
        "revision": git(tmp_path, "rev-parse", "HEAD").decode().strip(),
        "split": "holdout",
        "paths": ["sample.py"],
        "label": [LABEL],
    }


def test_label_replay_and_exclusion(snapshot, tmp_path):
    pytest.importorskip("duckdb")
    manifest = tmp_path / "app.toml"
    text = f"""
[[snapshot]]
project="app"
repo="{snapshot['repo']}"
revision="{snapshot['revision']}"
split="holdout"
paths=["sample.py"]
[[snapshot.label]]
path="sample.py"
line=4
task="affine"
expected=false
reason="Reads the preceding store"
[[snapshot.label]]
path="sample.py"
line=2
task="scalar"
expected={{inside=0,total=0}}
reason="Direct assignment of the index"
[[snapshot.label]]
path="sample.py"
line=6
task="affine"
expected=false
reason="An earlier read overlaps a later write"
"""
    manifest.write_text(text)
    root = tmp_path / "facts"
    assert store.extract(manifest, root)["expectations"] == 3
    projected = projections.project(root, "holdout")
    rows = {(row["location"], row["task"]): row for row in projected["cases"].values()}
    assert rows["app/sample.py:2", "affine"]["expected"] is None
    assert rows["app/sample.py:2", "scalar"]["expected"] == {"inside": 0, "total": 0}
    affine = rows["app/sample.py:4", "affine"]
    assert affine["expected"] is False
    assert affine["label_reason"] == LABEL["reason"]
    rejected = [r for r in projected["rejected"] if r["expected"] is not None]
    assert len(rejected) == 1
    assert rejected[0]["location"] == "app/sample.py:6"
    assert rejected[0]["label_reason"] != rejected[0]["reason"]


@pytest.mark.parametrize(
    "label",
    [
        dict(LABEL, line=0),
        dict(LABEL, reason="  "),
        dict(LABEL, expected=0),
        dict(LABEL, task="other"),
        dict(LABEL, task="scalar", expected={"inside": 2, "total": 1}),
        dict(LABEL, task="index", expected={"inside": False, "total": 1}),
        {"path": "sample.py"},
    ],
)
def test_malformed_labels(label):
    with pytest.raises(ValueError, match="loop label"):
        corpus._labels({"revision": "id", "split": "holdout", "label": [label]}, "id")


@pytest.mark.parametrize(
    "override, message",
    [
        ({"split": "train"}, "holdout"),
        ({"revision": "HEAD"}, "full commit"),
        ({"fixtures": True}, "source snapshot"),
        ({"label": [LABEL, LABEL]}, "duplicate"),
        ({"label": [dict(LABEL, path="missing.py")]}, "missing"),
    ],
)
def test_snapshot_identity(tmp_path, snapshot, override, message):
    with pytest.raises(ValueError, match=message):
        list(corpus._snapshot(tmp_path, snapshot | override))


def test_unmatched_line(snapshot, tmp_path):
    (program,) = corpus._snapshot(tmp_path, snapshot)
    loop = ast.parse(SOURCE).body[0].body[1]
    with pytest.raises(ValueError, match="missing"):
        projections._targets(program, [], "app")
    with pytest.raises(ValueError, match="ambiguous"):
        projections._targets(program, [(None, loop), (None, loop)], "app")


def test_inline_label_rejected(tmp_path):
    path = tmp_path / "input.toml"
    path.write_text('[[case]]\nexpected={"loop:4:affine"=false}')
    with pytest.raises(ValueError, match="pinned"):
        list(corpus.programs(path))
