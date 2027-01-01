"""The traced gate: computation repeated on identical input fails a pytest run and
``pysayme check --trace`` unless allowlisted, end to end."""

import json

import pytest

from conftest import write_tree
from pysayme import Config, check, churn, gate, load_config, trace
from pysayme.cli import main

pytestmark = pytest.mark.usefixtures("site")

KEY = "repeat:pkg/dsp.py:pipeline -> numpy:convolve"
SMALL = "repeat:test_work.py:test_small -> numpy.fft:fft"

PROJECT = {
    "pyproject.toml": """
        [project]
        name = "tproj"

        [tool.pysayme]
        dists = ["fakelib"]
        roots = ["."]
        trace = true
    """,
    "pkg/__init__.py": "",
    "pkg/dsp.py": """
        import numpy as np


        def smooth(values):
            return np.convolve(values, values[:8])


        def pipeline(values):
            first = smooth(values)
            return first, smooth(values)


        def settle(values):
            for _ in range(2):
                smooth(values)


        def tiny(values):
            for _ in range(150):
                np.convolve(values, values[:2])
    """,
    "test_work.py": """
        import numpy as np

        from pkg import dsp

        X = np.random.default_rng(0).standard_normal(1024)
        SMALL = np.random.default_rng(1).standard_normal(8)


        def test_twice():
            dsp.pipeline(X)


        def test_small():
            np.fft.fft(SMALL)
            np.fft.fft(SMALL)
    """,
}

FAILING = """
def test_broken():
    assert False
"""


@pytest.fixture(name="proj")
def fixture_proj(pytester, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(pytester.path.parent))
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    monkeypatch.setenv("PYSAYME_TRACE_CHILDREN", "0")
    for name in ("PURE", "PRIMITIVES", "FORWARDERS", "IGNORE", "OUTPUT"):
        monkeypatch.delenv(f"PYSAYME_TRACE_{name}", raising=False)
    write_tree(pytester.path, PROJECT)
    yield pytester
    trace.use("pyproject.toml")


def toml(value):
    """`value`, a reason or a table of strings, as TOML."""
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k} = {json.dumps(v)}" for k, v in value.items()) + "}"
    return json.dumps(value)


def edit(pytester, old="", new="", allow=None):
    """Replace `old` with `new` in the project's pyproject.toml and append `allow`."""
    path = pytester.path / "pyproject.toml"
    text = path.read_text().replace(old, new)
    if allow:
        text += "[tool.pysayme.allow]\n" + "".join(
            f'"{k}" = {toml(v)}\n' for k, v in allow.items()
        )
    path.write_text(text)
    return path


def test_a_repeat_fails_the_run_naming_its_key(proj):
    res = proj.runpytest()
    res.assert_outcomes(passed=3)
    assert res.ret == pytest.ExitCode.TESTS_FAILED
    res.stdout.fnmatch_lines(
        [
            "*= pysayme trace =*",
            "pkg/dsp.py:pipeline repeats numpy:convolve on identical input (made in "
            "pkg/dsp.py:smooth): 1 repeated call in 1 test (* ms, *% of traced time; "
            "information only), largest result holds 8.1 KiB via *",
            "*the shared function is where to*",
        ]
    )
    assert sum(line.endswith(f"[{KEY}]") for line in res.outlines) == 1
    res.stdout.fnmatch_lines(["*consider trace-pure*", "*s  2 calls  pkg.dsp:smooth"])
    res.stdout.no_fnmatch_line("*numpy.fft:fft*")
    res.stderr.fnmatch_lines(["pysayme: tracing repeated computation into *"])
    assert trace.read(str(proj.path / ".pysayme" / "trace.jsonl"))


def test_an_allowlisted_repeat_passes_and_a_small_one_is_not_stale(proj):
    edit(proj, allow={KEY: "deliberate", SMALL: {"reason": "tiny"}})
    res = proj.runpytest()
    assert res.ret == pytest.ExitCode.OK
    res.assert_outcomes(passed=3)


def test_a_stale_repeat_entry_and_a_claim_fail(proj):
    gone = "repeat:test_work.py:gone -> numpy:convolve"
    claimed = {"reason": "r", "claim": "parity"}
    edit(proj, allow={KEY: claimed, gone: "was here", SMALL: " "})
    res = proj.runpytest()
    assert res.ret == pytest.ExitCode.TESTS_FAILED
    res.stdout.fnmatch_lines(
        [
            "*no longer match:*",
            f"  {gone}",
            "*need a reason:*",
            f"  {SMALL}",
            "*malformed or false:*",
            f"  {KEY}: claim 'parity' cannot apply to a repeat: key*",
        ]
    )


def test_the_static_gate_never_judges_a_repeat_entry(proj):
    edit(proj, "trace = true", "trace = false", {"repeat:x.py:f -> numpy:sort": "r"})
    res = proj.runpytest()
    assert res.ret == pytest.ExitCode.OK
    res.assert_outcomes(passed=3)
    res.stdout.no_fnmatch_line("*pysayme trace*")
    assert not (proj.path / ".pysayme").exists()
    res = check(Config(allow={"repeat:x.py:f -> numpy:sort": {"reason": "r"}}), {})
    assert res.ok and not res.stale


@pytest.mark.parametrize(
    "trace_on, args, traced",
    [
        ("true", ["--no-pysayme"], False),
        ("true", ["test_work.py"], False),
        ("false", ["test_work.py", "--pysayme-trace"], False),
        ("false", ["--pysayme-trace"], True),
        ("false", ["test_work.py", "--pysayme", "--pysayme-trace"], True),
    ],
)
def test_tracing_needs_the_gate_and_asking(proj, trace_on, args, traced):
    edit(proj, "trace = true", f"trace = {trace_on}")
    res = proj.runpytest(*args)
    assert (res.ret == pytest.ExitCode.TESTS_FAILED) is traced
    assert (proj.path / ".pysayme").exists() is traced


LATE = """
import numpy as np
import pytest

from pkg import dsp

Y = np.random.default_rng(2).standard_normal(1024)


@pytest.fixture(scope="session")
def late():
    yield
    dsp.settle(Y)


def test_late(late):
    pass
"""


NODEDOWN = """
import pathlib


def pytest_testnodedown(node, error):
    wid = node.workerinput["workerid"]
    path = pathlib.Path(".pysayme", f"trace.jsonl.{wid}")
    text = path.read_text() if path.exists() else ""
    with open("seen.txt", "a", encoding="utf-8") as out:
        out.write(f"{text.count('test_late.py:late')}\\n")
"""


def test_an_xdist_run_is_judged_once_on_every_workers_calls(proj):
    """The repeat in a session fixture's teardown is traced after the worker's last
    test, and is in the worker's file by the time the worker reports itself finished
    (when xdist calls pytest_testnodedown on the controller)."""
    proj.makepyfile(test_late=LATE)
    proj.makeconftest(NODEDOWN)
    late = "repeat:pkg/dsp.py:settle -> numpy:convolve"
    res = proj.runpytest_subprocess("-n", "2", "-p", "no:cacheprovider")
    res.assert_outcomes(passed=4)
    assert res.ret == pytest.ExitCode.TESTS_FAILED
    for key in (KEY, late):
        assert sum(line.endswith(f"[{key}]") for line in res.outlines) == 1
    written = {p.name for p in (proj.path / ".pysayme").iterdir()}
    assert written and written <= {"trace.jsonl.gw0", "trace.jsonl.gw1"}
    assert sorted((proj.path / "seen.txt").read_text().split()) == ["0", "2"]
    edit(proj, allow={KEY: "deliberate", SMALL: "tiny", late: "teardown"})
    again = proj.runpytest_subprocess("-n", "2", "-p", "no:cacheprovider")
    assert again.ret == pytest.ExitCode.OK


def test_trace_only_writes_the_judgement_without_the_static_gate(proj):
    proj.makepyfile(test_more=FAILING)
    out = proj.path / "result.json"
    res = proj.runpytest(
        "--no-pysayme", "--pysayme-trace-only", "--pysayme-trace-result", str(out)
    )
    res.assert_outcomes(passed=2, failed=1)
    res.stdout.no_fnmatch_line("*pysayme trace*")
    data = json.loads(out.read_text())
    assert (data["passed"], data["failed"], data["errors"]) == (
        2,
        ["test_more.py::test_broken"],
        [],
    )
    assert list(data["result"]["new"]) == [KEY]
    assert data["result"]["how"] == gate.TRACE_HOW
    assert data["counts"] == {"repeat": 1}


def test_a_collection_error_is_recorded(proj):
    proj.makepyfile(test_bad="import no_such_module_here\n")
    out = proj.path / "result.json"
    proj.runpytest("--pysayme-trace-only", "--pysayme-trace-result", str(out))
    assert json.loads(out.read_text())["errors"] == ["test_bad.py"]


def test_a_bad_table_stops_trace_only_and_is_left_to_the_gate_otherwise(proj):
    edit(proj, "trace = true", "trace = true\nnot-a-key = 1")
    res = proj.runpytest("--pysayme-trace-only")
    assert res.ret == pytest.ExitCode.USAGE_ERROR
    res.stderr.fnmatch_lines(["*unknown [[]tool.pysayme[]] keys: not-a-key*"])
    res = proj.runpytest()
    res.assert_outcomes(passed=2, failed=1)
    assert not (proj.path / ".pysayme").exists()


def test_check_trace_judges_the_traced_run(proj, capsys):
    path = str(proj.path / "pyproject.toml")
    assert main(["check", "--config", path, "--trace"]) == 1
    captured = capsys.readouterr()
    assert f"[{KEY}]" in captured.out and "compute once" in captured.out
    assert "pysayme: tracing tests in" in captured.err
    assert "pysayme: traced run exited 0 in" in captured.err
    edit(proj, allow={KEY: "deliberate", SMALL: "tiny"})
    assert main(["check", "--config", path]) == 0  # trace = true traces as well
    captured = capsys.readouterr()
    assert (
        "2 calls  pkg.dsp:smooth" in captured.out
        and "traced run exited" in captured.err
    )
    assert "pkg.dsp:pipeline" not in captured.out
    assert main(["check", "--config", path, "--all"]) == 0
    assert f"[{KEY}]" in capsys.readouterr().out


def test_check_trace_fails_when_traced_tests_fail(proj, capsys):
    edit(proj, allow={KEY: "deliberate", SMALL: "tiny"})
    for at in range(25):
        proj.makepyfile(**{f"test_fail{at:02d}": FAILING})
    assert main(["check", "--config", str(proj.path / "pyproject.toml")]) == 1
    out = capsys.readouterr().out.splitlines()
    assert "traced test run: 25 failed, 0 errors (fix them, then trace again):" in out
    assert "  test_fail00.py::test_broken" in out
    assert "  ... and 5 more" in out


def test_check_trace_cannot_judge_a_run_that_does_not_start(proj, capsys):
    edit(proj, "trace = true", 'trace = true\ntrace-pytest-args = ["--no-such-flag"]')
    cfg = load_config(proj.path / "pyproject.toml", progress=False)
    assert cfg.trace_pytest_args == ["--no-such-flag"]
    assert main(["check", "--config", str(proj.path / "pyproject.toml")]) == 2
    err = capsys.readouterr().err
    assert "wrote no judgement" in err and "--no-such-flag" in err


TINY = """
import numpy as np

from pkg import dsp


def test_tiny():
    dsp.tiny(np.arange(8.0))
"""


def test_many_small_repeats_are_a_notice_and_never_fail(proj):
    proj.makepyfile(test_tiny=TINY)
    edit(proj, allow={KEY: "deliberate", SMALL: {"reason": "tiny"}, TINY_KEY: "loop"})
    res = proj.runpytest()
    assert res.ret == pytest.ExitCode.OK
    res.stdout.fnmatch_lines(
        [
            "== many repeats: at least 100 repeated calls on input under "
            "trace-min-bytes (information only)",
            f"     149  {TINY_KEY}  (* ms, *% of traced time), largest result holds 72 B",
        ]
    )


TINY_KEY = "repeat:pkg/dsp.py:tiny -> numpy:convolve"


def test_test_driven_repeats_are_gated_with_trace_tests(proj):
    direct = "repeat:test_more.py:test_direct -> numpy:convolve"
    proj.makepyfile(test_more=TWICE_IN_TEST)
    edit(proj, allow={KEY: "deliberate", SMALL: "tiny"})
    res = proj.runpytest()
    assert res.ret == pytest.ExitCode.OK
    res.stdout.fnmatch_lines(
        [
            "1 test-driven repeat left out of the gate (the shared function is test "
            "code; trace-tests = true gates them), most first:",
            f"       1  {direct}  *s",
        ]
    )
    edit(proj, "trace = true", "trace = true\ntrace-tests = true")
    res = proj.runpytest()
    assert res.ret == pytest.ExitCode.TESTS_FAILED
    assert any(line.endswith(f"[{direct}]") for line in res.outlines)
    res.stdout.no_fnmatch_line("*test-driven*")


TWICE_IN_TEST = """
import numpy as np

from pkg import dsp

Z = np.random.default_rng(3).standard_normal(1024)


def test_direct():
    dsp.smooth(Z)
    dsp.smooth(Z)
"""


SHARED = """
import numpy as np
import pytest

from pkg import dsp

Y = np.random.default_rng(3).standard_normal(1024)


@pytest.fixture(scope="session")
def ready():
    return dsp.smooth(Y)


@pytest.mark.xdist_group("a")
def test_a(ready):
    assert len(ready)


@pytest.mark.xdist_group("b")
def test_b(ready):
    assert len(ready)
"""


@pytest.mark.parametrize("workers", [[], ["-n", "2", "--dist", "loadgroup"]])
def test_a_session_fixture_set_up_in_every_worker_is_not_a_repeat(proj, workers):
    """xdist sets a session fixture up once per worker; that is one run per worker, so
    the verdict does not depend on how many workers there are."""
    proj.makepyfile(test_shared=SHARED)
    edit(proj, allow={KEY: "deliberate", SMALL: "tiny"})
    res = proj.runpytest_subprocess(*workers, "-p", "no:cacheprovider")
    res.assert_outcomes(passed=5)
    assert res.ret == pytest.ExitCode.OK
    calls = [
        one
        for path in (proj.path / ".pysayme").iterdir()
        for one in trace.read(str(path))
    ]
    ready = sorted(c["scope"] for c in calls if "::ready" in c["scope"])
    want = (
        ["fixture:::ready@gw0", "fixture:::ready@gw1"]
        if workers
        else ["fixture:::ready"]
    )
    assert ready == want


@pytest.mark.parametrize(
    "select",
    [
        ["-k", "not test_twice"],
        ["-n", "2", "-k", "not test_twice"],
        ["-n", "2", "--splits", "2", "--group", "GROUP"],
    ],
    ids=["k", "xdist-k", "pytest-split"],
)
def test_a_partial_run_leaves_unseen_entries_as_notices(proj, select):
    """An entry whose repeat comes from a test this run left out is not stale: the
    run did not exercise it, and a full run still judges it."""
    edit(proj, allow={KEY: "deliberate", SMALL: "tiny"})
    seen = []
    for group in ("1", "2") if "GROUP" in select else ("",):
        args = [group if a == "GROUP" else a for a in select]
        res = proj.runpytest_subprocess(*args, "-p", "no:cacheprovider")
        assert res.ret == pytest.ExitCode.OK
        res.stdout.no_fnmatch_line("*no longer match*")
        seen += [line.strip() for line in res.outlines]
    i = seen.index(
        next(s for s in seen if s.startswith("not seen in this partial run"))
    )
    assert KEY in seen[i + 1 : i + 3]


def test_trace_memory_writes_arrays_facts_beside_the_trace_and_no_calls_into_it(proj):
    edit(proj, allow={KEY: "deliberate", SMALL: {"reason": "tiny"}})
    out = proj.path / ".pysayme" / "trace.jsonl"
    assert proj.runpytest().ret == pytest.ExitCode.OK

    def calls():  # by op and the project line that made it
        return sorted((c["op"], c["site"].split("<")[0]) for c in trace.read(str(out)))

    alone = calls()
    edit(proj, "trace = true", "trace = true\ntrace-memory = true")
    res = proj.runpytest()
    assert res.ret == pytest.ExitCode.OK  # facts only: nothing more is judged
    res.stderr.fnmatch_lines(["pysayme: arrays facts beside the trace in *"])
    assert calls() == alone
    facts = churn.load(str(out) + ".arrays.jsonl")
    assert facts.backends() == {"arrays"}
    assert "pkg/dsp.py:smooth" in {key[0] for key in facts.arrays}
