"""Allowlist tables: their claims, checked against the project."""

import ast
from textwrap import dedent

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

from conftest import install, write_tree
from pysayme import Config, check, claims

PROJECT = {
    "name": "deity",
    "dependencies": ["numpy>=1.26", "vagrant-moses>=0.3", "scipy"],
    "optional-dependencies": {"dev": ["sigmf==1.2.*", "pytest"]},
}
OWNERS = {"vagrant_moses": "vagrant-moses", "sigmf": "sigmf", "down": "down"}
LIB_KEY = "src/deity/io.py:{} -> {}:{}"


def verify(entry, key="src/a.py:f -> numpy:f", found=True, project=None, **kw):
    cfg = Config(project=PROJECT if project is None else project, **kw)
    bad = claims.malformed(entry, key)
    return [bad] if bad else claims.Verifier(cfg, OWNERS).problems(key, entry, found)


@pytest.mark.parametrize(
    "entry, why",
    [
        ("plain reason", None),
        ({"reason": "r"}, None),
        ({"reason": "r", "claim": "parity"}, None),
        (3, "must be a reason or a table, not int"),
        ({"reason": "r", "because": "x"}, "unknown key(s) because"),
        ({"reason": "r", "claim": "vendored"}, "unknown claim 'vendored'"),
        ({"reason": "r", "until": "numpy >>> 2"}, "is not a requirement"),
        ({"reason": "r", "until": 2}, "is not a requirement"),
    ],
)
def test_malformed(entry, why):
    got = claims.malformed(entry)
    assert (got is None) if why is None else (why in got)


@pytest.mark.parametrize(
    "entry, want",
    [("r", "r"), (" r ", "r"), (" ", ""), ({"reason": "r"}, "r"), ({}, ""), (1, "")],
)
def test_reason(entry, want):
    assert claims.reason(entry) == want


@pytest.mark.parametrize(
    "line, want",
    [
        ("numpy>=2.0", Version("2.0")),
        ("numpy>=1.26,<3", Version("1.26")),
        ("numpy==2.1.*", Version("2.1")),
        ("numpy~=2.2", Version("2.2")),
        ("numpy>1.5,>=1.9", Version("1.9")),
        ("numpy<3", None),
        ("numpy", None),
        ("numpy===weird", None),
    ],
)
def test_floor(line, want):
    assert claims.floor(Requirement(line)) == want


@pytest.mark.parametrize(
    "until, why",
    [
        ("numpy>=2", None),
        ("numpy>=1.26", "until numpy>=1.26 holds: [project] requires numpy>=1.26"),
        ("NumPy>=1.20", "holds"),
        ("sigmf>=1.2", "holds"),
        ("scipy>=1.11", None),
        ("torch>=2", "names a distribution [project] does not declare"),
    ],
)
def test_until(until, why):
    got = verify({"reason": "r", "until": until}, found=False)
    assert got == [] if why is None else why in got[0]


def test_until_expires_when_floor_rises():
    entry = {"reason": "old numpy lacks it", "until": "numpy>=2"}
    assert not verify(entry)
    raised = {**PROJECT, "dependencies": ["numpy>=2.0", "scipy"]}
    assert "until numpy>=2 holds" in verify(entry, project=raised)[0]


@pytest.mark.parametrize(
    "claim, target, why",
    [
        ("optional-extra", "vagrant_moses.roms:load", "vagrant-moses is a runtime"),
        ("optional-extra", "sigmf.io:read", None),
        ("downstream", "vagrant_moses.roms:load", "dependencies, not downstream"),
        ("downstream", "sigmf.io:read", "sigmf does not require deity"),
        ("downstream", "down.core:copy", None),
        ("downstream", "nowhere.mod:f", "no installed distribution provides"),
        ("optional-extra", "src/deity/b.py:g", "needs a dependency on the right"),
        ("parity", "vagrant_moses.roms:load", None),
    ],
)
@pytest.mark.usefixtures("site")
def test_dependency_claims(site, claim, target, why):
    install(site, "down", {"down/__init__.py": ""}, ["deity"])
    key = f"src/deity/a.py:f -> {target}"
    got = verify({"reason": "r", "claim": claim}, key)
    assert got == [] if why is None else why in got[0]
    assert verify({"reason": "r", "claim": claim}, key, found=False) == []


def test_owner_falls_back_to_installed_metadata():
    v = claims.Verifier(Config(), {})
    assert v.owner("packaging.version") == {"packaging"}
    assert v.owner("no_such_module_anywhere") == set()


def test_referenced():
    tree = ast.parse(dedent("""
        import numpy as np
        import deity.io
        from deity.core import Engine, run as go
        from . import local

        def test_x():
            np.fft.rfft(go(Engine().step))
            deity.io.read()
            local.thing()
    """))
    refs = claims.referenced(tree)
    assert {("deity", "Engine"), ("deity", "run"), ("numpy", "rfft")} <= refs
    assert {("numpy", "fft"), ("deity", "read"), ("deity", "io")} <= refs
    assert not any(n == "thing" for _, n in refs)


REF_TREE = {
    "src/deity/__init__.py": "",
    "src/deity/fast.py": "def blend(a, b):\n    return a\n",
    "src/deity/slow.py": "def blend_ref(a, b):\n    return a\n",
    "tools/loose.py": "def naive(a):\n    return a\n",
    "tests/test_blend.py": """
        import numpy as np
        from deity.fast import blend
        from deity import slow
        from loose import naive


        def test_parity():
            assert blend(1, 2) == slow.blend_ref(1, 2) == np.convolve(1, 2)
            assert naive(1)
    """,
    "tests/test_other.py": "from deity.fast import blend\n",
}


@pytest.mark.parametrize(
    "key, roots, ok",
    [
        (
            "src/deity/fast.py:blend -> src/deity/slow.py:blend_ref",
            ["src", "tests"],
            True,
        ),
        ("src/deity/fast.py:blend -> numpy:convolve", ["src", "tests"], True),
        ("tools/loose.py:naive -> src/deity/fast.py:blend", [".", "tests"], True),
        ("src/deity/fast.py:blend -> scipy.signal:convolve", ["src", "tests"], False),
        ("src/deity/fast.py:blend -> src/deity/slow.py:blend_ref", ["src"], False),
    ],
)
def test_reference_claim(tmp_path, monkeypatch, key, roots, ok):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    write_tree(tmp_path, REF_TREE)
    got = verify({"reason": "r", "claim": "reference"}, key, base=tmp_path, roots=roots)
    assert got == [] if ok else "no test file under the roots" in got[0]


def test_check_reports_claims():
    found = {"a -> numpy:f": "A dup", "b -> vagrant_moses:g": "B dup"}
    allow = {
        "a -> numpy:f": {"reason": "fast path", "until": "numpy>=1.20"},
        "b -> vagrant_moses:g": {"reason": "dev extra", "claim": "optional-extra"},
        "c -> x:y": {"reason": "r", "claim": "bogus"},
        "d -> x:y": {"claim": "parity"},
    }
    res = check(Config(allow=allow, project=PROJECT), found, OWNERS)
    assert not res.ok and not res.new
    assert res.stale == ["c -> x:y", "d -> x:y"] and res.unreasoned == ["d -> x:y"]
    assert [line.split(":")[0] for line in res.invalid] == [
        "a -> numpy",
        "b -> vagrant_moses",
        "c -> x",
    ]
    text = str(res)
    assert "malformed or false:\n  a -> numpy:f: until numpy>=1.20 holds" in text
    assert "vagrant-moses is a runtime dependency" in text
    assert str(res.problems()) == text


REPEAT = "repeat:src/deity/io.py:read -> numpy:convolve"


@pytest.mark.parametrize(
    "entry, why",
    [
        ("why", []),
        ({"reason": "r", "until": "numpy>=1.20"}, ["until numpy>=1.20 holds"]),
        ({"reason": "r", "claim": "reference"}, ["cannot apply to a repeat: key"]),
        ({"reason": "r", "claim": "downstream"}, ["cannot apply to a repeat: key"]),
    ],
)
def test_a_repeat_key_takes_a_reason_and_until_but_no_claim(entry, why):
    got = verify(entry, REPEAT)
    assert len(got) == len(why) and all(w in g for w, g in zip(why, got))


def test_a_repeat_key_is_never_parsed_as_a_claim_or_a_side():
    cfg = Config(project=PROJECT)
    entry = {"reason": "r", "claim": "downstream"}
    assert claims.Verifier(cfg, OWNERS).problems(REPEAT, entry, True) == []
    assert claims._sides(REPEAT) == (  # pylint: disable=protected-access
        "src/deity/io.py:read",
        "numpy:convolve",
    )
    assert claims.repeat(REPEAT) and not claims.repeat("src/a.py:f -> numpy:f")
