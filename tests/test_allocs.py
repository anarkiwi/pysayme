"""The memray backend of the memory facts: every allocation, by line, test and function."""

# pylint: disable=unbalanced-tuple-unpacking
import os
import sys

import pytest

from conftest import collect, launch
from pysayme import allocs, churn, policy
from pysayme.backend import Plugin
from pysayme.cli import main

pytest.importorskip("memray")

PROJECT = """
import numpy as np

_CACHE = {}

def churny(n):
    total = 0.0
    for _ in range(8):
        tmp = np.ones(n)  # one array a pass, whether numpy elides temporaries or not
        total += float(tmp.sum())
    return total

def cached(n):
    if n not in _CACHE:
        _CACHE[n] = np.zeros(n)
    return float(_CACHE[n].sum())

def padded(x):
    return float(np.pad(x, 1 << 18).sum())

def mapped(path):
    data = np.memmap(path, dtype=np.uint8, mode="r")
    return int(data[:16].sum())

def outer(n):
    return churny(n) + cached(n)
"""

TESTS = """
import numpy as np
from proj import mapped, outer, padded

def test_outer():
    assert outer(1 << 18) > 0

def test_padded():
    assert padded(np.ones(1 << 16)) > 0

def test_mapped(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(bytes(1 << 20))
    assert mapped(str(path)) == 0
"""


@pytest.fixture(name="project")
def fixture_project(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.pysayme]\n")
    (tmp_path / "proj.py").write_text(PROJECT)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_proj.py").write_text(TESTS)
    return tmp_path


def _collect(project, out, backend="memray", extra=()):
    return collect(project, out, "--backend", backend, "--min-bytes", "65536", *extra)


def _site(facts, line_no, within_part=""):
    """The site of a project line (and a dependency file under it) that allocated most."""
    return max(
        (
            s for (line, within), s in facts.sites.items()
            if line.startswith(f"proj.py:{line_no}#") and within_part in within
            and (within or not within_part)
        ),
        key=lambda s: s["volume"],
    )  # fmt: skip


def test_each_allocation_is_charged_to_its_line_its_dependency_line_and_its_test(
    project,
):
    facts = _collect(project, project / "f.jsonl")
    [head] = facts.headers
    assert head["backend"] == "memray" and head["schema"] == churn.SCHEMA
    assert (
        head["exactness"]["volume"] == "exact" and head["exactness"]["kept"] == "absent"
    )
    ones = _site(facts, 9, "numpy/_core/numeric.py")
    # churny's arrays, and numpy's own small bookkeeping at times
    assert 8 * (1 << 21) <= ones["volume"] < 8 * (1 << 21) + 4096
    assert ones["allocations"] >= 8
    assert ones["func"] == "proj.py:churny"
    assert set(ones["tests"]) == {"tests/test_proj.py::test_outer"}  # its test alone
    assert ones["freed"] >= 8 * (1 << 21) and ones["outlived"] < 4096
    assert ones["lifetime"].count == ones["allocations"] - ones["outlived_allocations"]
    pad = _site(facts, 19, "_arraypad_impl.py")
    assert set(pad["tests"]) == {"tests/test_proj.py::test_padded"}


def test_a_cache_outlives_its_test_and_a_memmap_is_mapped_not_heap(project):
    facts = _collect(project, project / "f.jsonl")
    cache = _site(facts, 15)
    assert cache["outlived"] == 1 << 21 and cache["freed"] == 0
    mapped = [s for s in facts.sites.values() if s["func"] == "proj.py:mapped"]
    assert sum(s["mapped"] for s in mapped) >= 1 << 20
    test = facts.tests["tests/test_proj.py::test_outer"]
    assert test["tracked"] and test["volume"] >= 9 * (1 << 21)
    assert test["outlived"] >= 1 << 21 and test["peak"] > 0


def test_a_function_has_its_own_volume_and_its_callees(project):
    facts = _collect(project, project / "f.jsonl")
    assert facts.volumes["proj.py:outer"]["self"] == 0
    assert facts.volumes["proj.py:outer"]["inclusive"] >= 9 * (1 << 21)
    assert facts.volumes["proj.py:churny"]["self"] >= 8 * (1 << 21)


def test_both_backends_join_on_the_function(project):
    out = project / "f.jsonl"
    _collect(project, out)
    facts = _collect(project, out, "tracemalloc", ["--append"])
    assert facts.backends() == {"memray", "tracemalloc"}
    rows = {r["func"]: r for r in facts.functions()}
    churny = rows["proj.py:churny"]
    assert churny["amplification"] is None  # handed an int: no input to divide by
    assert 3 < churny["recycling"] < 5  # 8 arrays, two alive at once
    pad = rows["proj.py:padded"]
    assert pad["amplification"] == pytest.approx(pad["volume"] / (1 << 19))
    # the policy counts each call as handed at least INPUT_FLOOR bytes: churny's int, then
    assert policy.amplification(churny) == pytest.approx(
        churny["volume"] / (churny["all_calls"] * policy.INPUT_FLOOR)
    )
    assert policy.amplification(pad) == pytest.approx(pad["amplification"])
    rules = policy.Policy(churn_min_bytes=1 << 20, churn_functions_by="amplification")
    ranked = policy.churn_functions(facts, rules)
    assert [r["amplified"] for r in ranked] == sorted(
        (r["amplified"] or 0 for r in ranked), reverse=True
    )
    temporary = policy.temporary_churn(facts, rules)
    assert temporary[0]["func"] == "proj.py:churny"
    assert temporary[0]["temporary_ratio"] > 1
    assert temporary[0]["site"].startswith("proj.py:9#")


def test_the_default_policy_ranks_lines_and_functions_by_churn(project, capsys):
    out = project / "f.jsonl"
    _collect(project, out)
    facts = churn.load(out)
    rules = policy.Policy(churn_min_bytes=1 << 20)
    lines = policy.churn_lines(facts, rules)
    assert lines[0]["line"].startswith("proj.py:9#")
    assert lines[0]["freed"] >= 8 * (1 << 21) and lines[0]["outlived"] < 1 << 21
    assert lines[0]["freed_share"] > 7 / 8  # every array but numpy's bookkeeping freed
    assert all(r["line"] not in policy.NOT_PROJECT for r in lines)
    by_outlived = policy.churn_lines(facts, rules.but(churn_by="outlived"))
    assert by_outlived[0]["line"].startswith("proj.py:15#")
    funcs = [r["func"] for r in policy.churn_functions(facts, rules)]
    assert (
        funcs[0] == "proj.py:churny"
    )  # its own volume: outer allocates nothing itself
    inclusive = rules.but(churn_functions_by="inclusive")
    funcs = [r["func"] for r in policy.churn_functions(facts, inclusive)]
    assert funcs[:2] == ["proj.py:outer", "proj.py:churny"]
    assert main(["churn", "report", "--churn-top", "3", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "project lines that allocated the most" in printed
    assert "-> numpy/_core/numeric.py:" in printed and "outlived it" in printed
    assert "held" not in printed  # no tracemalloc facts: no peak ranking
    assert "functions that allocated the most themselves" in printed
    assert "unavailable: load tracemalloc facts alongside memray facts" in printed


def test_a_policy_file_names_churn_settings(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text(
        'churn-by = "allocations"\nchurn-top = 3\ninclude-test-lines = true\n'
    )
    rules = policy.read_policy(path)
    assert (rules.churn_by, rules.churn_top, rules.include_test_lines) == (
        "allocations", 3, True,
    )  # fmt: skip
    path.write_text('churn-by = "time"\n')
    with pytest.raises(ValueError, match="churn-by"):
        policy.read_policy(path)
    path.write_text('churn-functions-by = "time"\n')
    with pytest.raises(ValueError, match="churn-functions-by"):
        policy.read_policy(path)


def test_xdist_workers_each_write_and_the_controller_does_not(project):
    pytest.importorskip("xdist")
    facts = _collect(project, project / "f.jsonl", extra=())
    single = facts.volumes["proj.py:churny"]["inclusive"]
    env = {**os.environ, "PYTHONPATH": str(project)}
    out = project / "x.jsonl"
    launch(
        [sys.executable, "-m", "pysayme.cli", "churn", "collect", "--backend", "memray",
         "--facts", str(out), "--", "-q", "-n", "2", "-p", "no:cacheprovider",
         "-p", "no:pysayme", "-o", "addopts=", "tests"],
        cwd=project, env=env, check=True,
    )  # fmt: skip
    spread = churn.load(out)
    assert 1 <= len(spread.headers) <= 2  # the workers that ran tests; no controller
    assert len(spread.tests) == 3
    got = spread.volumes["proj.py:churny"]["inclusive"]
    assert abs(got - single) < 4096  # numpy's small bookkeeping may differ


def test_qualnames_follow_classes_nesting_and_generator_frames(tmp_path):
    path = tmp_path / "m.py"
    path.write_text(
        "\nclass A:\n"
        "    def f(self):\n"
        "        def g():\n"
        "            return 1\n"
        "        return g()\n\n"
        "def h():\n"
        "    return sum(x for x in range(3))\n"
        "x = 1\n"
    )
    defs = allocs._Defs()  # pylint: disable=protected-access
    assert defs.qualname(str(path), 3, "f") == "A.f"
    assert defs.qualname(str(path), 5, "g") == "A.f.<locals>.g"
    assert defs.qualname(str(path), 9, "<genexpr>") == "h.<locals>.<genexpr>"
    assert defs.qualname(str(path), 10, "<module>") == "<module>"


def test_tests_kept_per_site_are_capped_and_the_rest_summed():
    got = churn.top_tests({f"t{i}": i for i in range(1, 12)})
    assert len(got) == allocs.TESTS + 1 and got["..."] == 1 + 2 + 3
    assert "t11" in got


def test_a_capture_folds_in_process(here, tmp_path):
    from memray import Tracker  # pylint: disable=import-outside-toplevel

    folder = allocs.Folder()
    for at, (test, call) in enumerate(
        [
            ("t::churny", lambda: here.churny(1 << 18)),
            ("t::cached", lambda: here.cached(1 << 17)),
        ]
    ):
        path = tmp_path / f"{at}.bin"
        with Tracker(path):
            call()
        folder.fold(path, test)
    folder.untracked("t::other", "a tracker was active")
    out = tmp_path / "facts.jsonl"
    churn.append(out, folder.records())
    facts = churn.load(out)
    ones = _site(facts, 9, "numpy/_core/numeric.py")
    assert ones["volume"] >= 8 * (1 << 21) and set(ones["tests"]) == {"t::churny"}
    assert _site(facts, 15)["outlived"] == 1 << 20
    assert facts.volumes["proj.py:churny"]["self"] >= 8 * (1 << 21)
    assert not facts.tests["t::other"]["tracked"]
    assert facts.tests["t::cached"]["outlived"] >= 1 << 20


def test_the_plugin_tracks_each_test_and_writes_once(here, tmp_path):
    out = tmp_path / "facts.jsonl"
    watch = allocs.Tracking(str(out), None, False)
    plugin = Plugin(str(out), watch)
    plugin.pytest_sessionstart(None)
    held = watch.tmp

    class Item:  # pylint: disable=too-few-public-methods
        """What the hook reads of a test item."""

        nodeid = "t::churny"

    hook = plugin.pytest_runtest_protocol(Item(), None)
    next(hook)
    here.churny(1 << 18)
    with pytest.raises(StopIteration):
        next(hook)
    plugin.pytest_sessionfinish(None)
    facts = churn.load(out)
    assert facts.tests["t::churny"]["volume"] >= 8 * (1 << 21)
    assert not os.path.exists(held) and watch.spec() == {"native": False}


def test_startup_allocations_are_separate_from_work(here):
    stacks = allocs._Stacks(allocs.naming.Names())  # pylint: disable=protected-access
    filename = here.__file__
    caller = ("churny", filename, 9)
    module = ("<module>", filename, 4)
    compile_frame = ("compile", "/lib/numba/core/dispatcher.py", 1)
    for frame, label in ((module, "<module>"), (compile_frame, "<jit>")):
        _, within, func, charged = stacks._resolve(  # pylint: disable=protected-access
            [caller, frame]
        )
        assert within.startswith(label)
        assert func == "proj.py:" + label and charged == (func,)
        facts = churn.Facts()
        facts.add(
            {
                "kind": "volume",
                "func": func,
                "self": 500,
                "self_allocations": 1,
                "inclusive": 500,
                "inclusive_allocations": 1,
            },
            0,
        )
        rules = policy.Policy(churn_min_bytes=1)
        assert not policy.churn_functions(facts, rules)
        assert (
            policy.churn_functions(facts, rules.but(include_imports=True))[0]["func"]
            == func
        )


@pytest.mark.parametrize("repeat", [1, 3])
def test_collection_identifies_threaded_tests_before_gating(project, repeat):
    (project / "tests" / "test_proj.py").write_text("""
from concurrent.futures import ThreadPoolExecutor

def test_serial():
    assert bytearray(65536)

def test_thread():
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(bytearray, 65536).result()
""")
    out = project / "facts"
    done = launch(
        [sys.executable, "-m", "pysayme.cli", "churn", "collect", "--backend", "memray",
         "--repeat", str(repeat), "--facts", str(out), "--", "-q", "-p", "no:pysayme",
         "-o", "addopts=", "tests"],
        cwd=project, check=True,
    )  # fmt: skip
    facts = churn.load(out)
    assert facts.tests["tests/test_proj.py::test_serial"]["allocating_threads"] == 1
    assert facts.tests["tests/test_proj.py::test_thread"]["allocating_threads"] >= 2
    assert (
        "multiple threads allocated in tests/test_proj.py::test_thread" in done.stderr
    )
    assert f"--repeat above {repeat}" in done.stderr
