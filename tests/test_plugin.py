"""The pytest plugin's gate item, run in a nested pytest session."""

import json
import sys
from types import SimpleNamespace

import pytest

from conftest import KEYS, PROJECT, launch, write_tree
from pysayme import Config, gate, plugin, runtime

pytestmark = pytest.mark.usefixtures("site")


@pytest.fixture(name="proj")
def fixture_proj(pytester, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(pytester.path.parent))
    write_tree(pytester.path, PROJECT)
    pytester.makepyfile(test_ok="def test_ok():\n    assert True\n")
    return pytester


def allow(pytester, entries):
    path = pytester.path / "pyproject.toml"
    lines = "".join(f'"{k}" = "{v}"\n' for k, v in entries.items())
    path.write_text(path.read_text() + "[tool.pysayme.allow]\n" + lines)


def test_gate_fails_listing_duplicates(proj):
    res = proj.runpytest()
    res.assert_outcomes(passed=1, failed=1)
    res.stdout.fnmatch_lines(
        [
            "pyproject.toml F*",
            "*proj/mod.py:15 mysum duplicates fakelib:accumulate*",
            "*Each line above is project code*",
            "FAILED pyproject.toml::pysayme - *",
        ]
    )
    res.stdout.no_fnmatch_line("*grid_of*")
    res.stdout.no_fnmatch_line("*Traceback*")


def test_gate_passes_when_allowlisted(proj):
    allow(proj, {k: "deliberate" for k in KEYS})
    proj.runpytest().assert_outcomes(passed=2)


def test_gate_stale_and_unreasoned(proj):
    allow(proj, {**{k: "deliberate" for k in KEYS}, "gone.py:f -> x:y": " "})
    res = proj.runpytest()
    res.assert_outcomes(passed=1, failed=1)
    res.stdout.fnmatch_lines(
        [
            "*no longer match:*",
            "*gone.py:f -> x:y*",
            "*need a reason*",
            "summary:",
            "  1 stale allowlist entry",
            "  1 allowlist entry without a reason",
        ]
    )


@pytest.mark.parametrize(
    "args, gated",
    [
        (["test_ok.py"], False),
        (["test_ok.py", "--pysayme"], True),
        (["--no-pysayme"], False),
        (["--pysayme", "--no-pysayme"], False),
        (["-m", "not pysayme"], False),
        (["-m", "pysayme"], True),
    ],
)
def test_gate_selection(proj, args, gated):
    res = proj.runpytest(*args)
    outcomes = res.parseoutcomes()
    assert outcomes.get("failed", 0) == int(gated)
    assert outcomes.get("passed", 0) == int(args != ["-m", "pysayme"])


def test_no_section_no_gate(pytester):
    pytester.makepyfile(test_ok="def test_ok():\n    assert True\n")
    pytester.makepyprojecttoml("[project]\nname = 'x'\n")
    pytester.runpytest().assert_outcomes(passed=1)


def test_gate_runs_once_under_xdist(proj):
    res = proj.runpytest_subprocess("-n", "2", "-rA")
    res.assert_outcomes(passed=1, failed=1)
    jobs = max(1, runtime.cpu_total() // 2)
    res.stdout.fnmatch_lines(
        [
            "*2 workers*",
            f"pysayme: checking proj against 1 distribution (jobs={jobs}, "
            "child-memory=* MiB, one of 2 xdist workers)",
            "pysayme: 4 new, 4 found in *s",
        ]
    )
    assert sum("FAILED pyproject.toml::pysayme" in ln for ln in res.outlines) == 1
    assert sum(ln.startswith("pysayme: checking") for ln in res.outlines) == 1


def test_gate_progress_without_xdist(proj):
    allow(proj, {k: "deliberate" for k in KEYS})
    res = proj.runpytest("-s")
    res.assert_outcomes(passed=2)
    res.stderr.fnmatch_lines(
        ["pysayme: checking proj against 1 distribution (jobs=*, child-memory=default)"]
    )


def test_passing_gate_warns_of_notices(proj):
    path = proj.path / "pyproject.toml"
    path.write_text(
        path.read_text().replace(
            'roots = ["proj"]', 'roots = ["proj"]\nexclude = ["gen/*"]'
        )
    )
    allow(proj, {k: "deliberate" for k in KEYS})
    res = proj.runpytest()
    res.assert_outcomes(passed=2)
    res.stdout.fnmatch_lines(
        ["*PysaymeWarning*", '*exclude "gen/*"*', "*test_ok.py (1 file)*"]
    )


@pytest.mark.parametrize(
    "workerinput, env, want",
    [
        (None, None, 0),
        ({"workercount": 3}, None, 3),
        ({}, "4", 4),
        ({}, None, 1),
    ],
)
def test_xdist_workers(monkeypatch, workerinput, env, want):
    monkeypatch.delenv("PYTEST_XDIST_WORKER_COUNT", raising=False)
    if env:
        monkeypatch.setenv("PYTEST_XDIST_WORKER_COUNT", env)
    config = (
        SimpleNamespace()
        if workerinput is None
        else SimpleNamespace(workerinput=workerinput)
    )
    assert plugin.xdist_workers(config) == want


def test_share(monkeypatch):
    monkeypatch.setattr(runtime, "cpu_total", lambda: 8)
    monkeypatch.setattr(runtime, "memory_total", lambda: 1 << 33)
    cfg = plugin.share(Config(), 2)
    assert (cfg.jobs, cfg.child_memory) == (4, (1 << 33) // 10)
    assert plugin.share(Config(), 16).jobs == 1
    mine = plugin.share(Config(jobs=3, child_memory=5), 2)
    assert (mine.jobs, mine.child_memory) == (3, 5)
    alone = plugin.share(Config(), 1)
    assert (alone.jobs, alone.child_memory) == (0, 0)


@pytest.mark.parametrize("args, want", [([], False), (["--pysayme-behaviour"], True)])
def test_gate_behaviour_flag(proj, monkeypatch, args, want):
    seen = []

    def check(cfg):
        seen.append(cfg.behaviour)
        return gate.Result({}, {}, [], [])

    monkeypatch.setattr(gate, "check", check)
    proj.runpytest(*args).assert_outcomes(passed=2)
    assert seen == [want]


def _loaded(statement):
    """The top-level modules a fresh interpreter holds after `statement`."""
    code = f"import json, sys\n{statement}\nprint(json.dumps(sorted(sys.modules)))"
    got = launch([sys.executable, "-c", code], check=True)
    return {name.split(".", 1)[0] for name in json.loads(got.stdout)}, set(
        json.loads(got.stdout)
    )


def test_a_pytest_run_that_is_not_gated_imports_no_numeric_library():
    tops, modules = _loaded("import pysayme.plugin")
    assert "pytest" in tops and "pysayme.plugin" in modules
    assert not tops & {"numpy", "scipy"}
    assert not modules & {"pysayme.gate", "pysayme.trace", "pysayme.runtime"}


def test_the_package_s_public_names_are_imported_when_asked_for():
    tops, modules = _loaded("import pysayme")
    assert "numpy" not in tops and "pysayme.gate" not in modules
    statement = (
        "from pysayme import *\nimport pysayme\n"
        "assert set(pysayme.__all__) <= set(globals())\n"
        "assert check is pysayme.gate.check and Config is pysayme.config.Config\n"
        "assert set(pysayme.__all__) <= set(dir(pysayme))"
    )
    _, modules = _loaded(statement)
    assert {"pysayme.gate", "pysayme.match", "pysayme.config"} <= modules
    with pytest.raises(AttributeError, match="no attribute 'nothing'"):
        getattr(sys.modules["pysayme"], "nothing")
