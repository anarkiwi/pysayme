"""Pairs of real functions with the verdict of the person who met each in the gate
(tests/corpus, written by tools/corpus_pair.py): the copies stay reported, and so
do the pairs judged not to be copies that ``reported = true`` marks."""

import tomllib
from pathlib import Path

import pytest

from pysayme import gate, match, sources
from pysayme.config import Config

CORPUS = Path(__file__).parent / "corpus"
PAIRS = tomllib.loads((CORPUS / "pairs.toml").read_text(encoding="utf-8"))["pair"]
VALIDATION = "docs/duplicates/validation.md#judged-pairs"


def checkout(tmp_path, name):
    """(root, [(path, relative path)]) of the corpus project `name` written as a
    tree of ``.py`` files."""
    root, entries = tmp_path / name, []
    for src in sorted((CORPUS / name).rglob("*.py.txt")):
        rel = src.relative_to(CORPUS / name).with_suffix("")
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(src.read_bytes())
        entries.append((root / rel, rel.as_posix()))
    return root, entries


def reported(tmp_path, pair):
    """Whether the gate reports `pair`: in its project's self-join, or against the
    corpus project it names as its library."""
    root, entries = checkout(tmp_path, pair["project"])
    key = f"{pair['left']} -> {pair['right']}"
    if "library" not in pair:
        cfg = Config(base=root, introspect=False, cache=False, progress=False)
        return key in gate.report(cfg)
    lib = [
        (path, rel, ".".join(Path(rel).with_suffix("").parts[1:]))
        for path, rel in checkout(tmp_path, pair["library"])[1]
    ]
    kw = {"jobs": 1, "progress": False}
    funcs = sources.index_project([(p, rel, "") for p, rel in entries], **kw)[0]
    found = match.find(funcs, sources.index_files(lib, "library", **kw)[0])
    return key in {m.key() for m in found}


def named(pair):
    return f"{pair['project']}:{pair['left'].rsplit(':', 1)[1]}"


NOT_COPIES = [
    pytest.param(
        pair,
        id=named(pair),
        marks=[pytest.mark.xfail(strict=True, reason=VALIDATION)]
        * pair.get("reported", False),
    )
    for pair in PAIRS
    if not pair["copy"]
]


@pytest.mark.parametrize("pair", [p for p in PAIRS if p["copy"]], ids=named)
def test_a_copy_that_was_fixed_is_reported(tmp_path, pair):
    assert reported(tmp_path, pair)


@pytest.mark.parametrize("pair", NOT_COPIES)
def test_a_pair_judged_not_a_copy_is_not_reported(tmp_path, pair):
    assert not reported(tmp_path, pair)
