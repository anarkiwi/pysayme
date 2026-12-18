"""What the GIL costs: another interpreter for ``churn collect --python``, and the join of a
GIL run with a free-threaded run of the same tests."""

import os
import platform
import shutil
import subprocess
import sys

import pytest

from conftest import collect
from pysayme import churn, gil, interpreter, policy
from pysayme.cli import main


def _project(root, extras=None, table=True):
    root.mkdir(parents=True, exist_ok=True)
    text = "[tool.pysayme]\n"
    if table:
        text += '[project]\nname = "proj"\nversion = "0"\n'
        if extras:
            text += "[project.optional-dependencies]\n"
            text += "".join(f'{name} = ["x"]\n' for name in extras)
    (root / "pyproject.toml").write_text(text)
    return root


def test_the_project_root_holds_the_nearest_pyproject(tmp_path):
    root = _project(tmp_path / "p")
    (root / "a" / "b").mkdir(parents=True)
    assert interpreter.project_root(root / "a" / "b") == root.resolve()
    bare = tmp_path / "bare"
    bare.mkdir()
    assert interpreter.project_root(bare) in (bare.resolve(), *bare.resolve().parents)


def test_extras_come_from_the_project_table(tmp_path):
    assert interpreter.extras(_project(tmp_path / "a", ["test", "churn"])) == [
        "churn", "test",
    ]  # fmt: skip
    assert interpreter.extras(_project(tmp_path / "b")) == []
    assert interpreter.extras(_project(tmp_path / "c", table=False)) is None
    assert interpreter.extras(tmp_path / "none") is None


def test_the_install_puts_the_project_and_pysayme_s_requirements_in(tmp_path):
    python = tmp_path / "py"
    root = _project(tmp_path / "a", ["test", "churn"])
    command = interpreter.install_command("uv", python, root)
    assert command[:5] == ["uv", "pip", "install", "--python", str(python)]
    assert command[5:7] == ["-e", f"{root}[churn,test]"]
    assert any(one.startswith("pytest") for one in command[7:])
    assert not any("memray" in one for one in command)  # an extra of pysayme's own
    plain = interpreter.install_command("uv", python, _project(tmp_path / "b"))
    assert plain[5:7] == ["-e", str(tmp_path / "b")]
    bare = interpreter.install_command(
        "uv", python, _project(tmp_path / "c", table=False)
    )
    assert "-e" not in bare and bare[5:] == interpreter.own_requirements()


class FakeUv:  # pylint: disable=too-few-public-methods
    """``subprocess.run`` at the boundary: records each command; ``uv venv`` makes the
    environment's interpreter."""

    def __init__(self):
        self.commands = []

    def __call__(self, command, check):
        assert check
        self.commands.append(command)
        if command[1] == "venv":
            python = os.path.join(command[-1], "bin", "python")
            os.makedirs(os.path.dirname(python), exist_ok=True)
            with open(python, "w", encoding="utf-8"):
                pass


def test_a_version_s_environment_is_made_under_the_project_then_reused(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}")
    root = _project(tmp_path / "p", ["test"])
    run = FakeUv()
    python = interpreter.prepare("3.14t", root, run)
    venv = root / ".pysayme" / "venv-3.14t"
    assert python == str(venv / "bin" / "python")
    assert run.commands[0] == [
        "/bin/uv", "venv", "--allow-existing", "--python", "3.14t", str(venv)
    ]  # fmt: skip
    assert run.commands[1][:7] == [
        "/bin/uv", "pip", "install", "--python", python, "-e", f"{root}[test]"
    ]  # fmt: skip
    assert (venv / interpreter.DONE).read_text() == "3.14t\n"
    err = capsys.readouterr().err
    assert f"pysayme: creating {venv}: /bin/uv venv" in err and "done in" in err
    assert interpreter.prepare("3.14t", root, run) == python
    assert len(run.commands) == 2 and "reusing" in capsys.readouterr().err


def test_an_install_cut_short_is_made_again(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}")
    root = _project(tmp_path / "p")
    python = root / ".pysayme" / "venv-3.13t" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")
    run = FakeUv()
    interpreter.prepare("3.13t", root, run)
    assert [c[1] for c in run.commands] == ["venv", "pip"]


def test_without_uv_a_version_is_refused_with_how_to_get_it(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(interpreter.NoUv, match="install uv"):
        interpreter.prepare("3.14t", _project(tmp_path / "p"), FakeUv())


def test_a_path_is_used_as_it_is(tmp_path):
    assert interpreter.prepare(sys.executable, tmp_path, None) == os.path.abspath(
        sys.executable
    )
    with pytest.raises(FileNotFoundError):
        interpreter.prepare(str(tmp_path / "nope" / "python"), tmp_path, None)
    env = {"PYTHONPATH": "x"}
    assert interpreter.environment(env, sys.executable) is env
    assert interpreter.environment(env, "3.14t")["PYTHONPATH"] == os.pathsep.join(
        [interpreter.SOURCE, "x"]
    )
    assert interpreter.environment({}, "3.14t")["PYTHONPATH"] == interpreter.SOURCE


def test_collect_refuses_python_but_for_gil_and_without_uv(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(_project(tmp_path / "p"))
    out = str(tmp_path / "f.jsonl")
    base = ["churn", "collect", "--facts", out, "--python", "3.14t"]
    assert main([*base, "--backend", "process"]) == 2
    assert "gil backend only" in capsys.readouterr().err
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert main([*base, "--backend", "gil"]) == 2
    assert "needs uv" in capsys.readouterr().err
    assert main([*base[:-1], str(tmp_path / "none"), "--backend", "gil"]) == 2
    assert "no such interpreter" in capsys.readouterr().err

    def fails(command, check):
        raise subprocess.CalledProcessError(2, command)

    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(subprocess, "run", fails)
    assert main([*base, "--backend", "gil"]) == 2
    assert "non-zero exit status 2" in capsys.readouterr().err


class FakeRun:  # pylint: disable=too-few-public-methods
    """``subprocess.run`` at the boundary of ``churn collect --python``: ``uv venv`` makes
    the environment's interpreter, the free-threading probe prints `free`, and each
    pytest run's environment is kept and its facts file given a header."""

    def __init__(self, free):
        self.free, self.probes, self.envs = free, [], []

    def __call__(self, command, check, env=None, **kwargs):
        del check, kwargs
        if command[1:3] == ["-m", "pytest"]:
            self.envs.append(env)
            churn.append(env[gil.ENV], gil.Heartbeat(0.02, 0.001).lines("test")[:1])
        elif command[1:2] == ["-c"]:
            self.probes.append(command[0])
            return subprocess.CompletedProcess(command, 0, f"{int(self.free)}\n", "")
        elif command[1] == "venv":
            FakeUv()(command, True)
        return subprocess.CompletedProcess(command, 0, "", "")


@pytest.mark.parametrize(
    "spec, free, probed, forced",
    [
        ("3.14t", True, False, True),
        ("3.14", False, True, False),
        ("3.14", True, True, True),
        ("python", True, True, True),
        ("python", False, True, False),
    ],
)
def test_a_free_threaded_build_runs_with_the_gil_forced_off(
    tmp_path, monkeypatch, capsys, spec, free, probed, forced
):
    monkeypatch.chdir(_project(tmp_path / "p"))
    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setenv(interpreter.GIL_ENV, "1")
    if spec == "python":
        (tmp_path / "python").touch()
        spec = str(tmp_path / "python")
    run = FakeRun(free)
    monkeypatch.setattr(subprocess, "run", run)
    facts = str(tmp_path / "f.jsonl")
    assert main(["churn", "collect", "--backend", "gil", "--repeat", "2", "--python",
                 spec, "--facts", facts]) == 0  # fmt: skip
    assert len(run.envs) == 2 and len(run.probes) == probed
    assert [env[interpreter.GIL_ENV] for env in run.envs] == [
        "0" if forced else "1"
    ] * 2
    assert ("is a free-threaded build: running it with PYTHON_GIL=0" in (
        capsys.readouterr().err
    )) == forced  # fmt: skip


def test_the_free_threading_probe_asks_the_interpreter(tmp_path):
    here = interpreter.free_threaded(sys.executable, sys.executable)
    assert here == gil.free_threaded()
    assert interpreter.free_threaded("3.13", sys.executable) == gil.free_threaded()
    assert not interpreter.free_threaded("x", str(tmp_path / "none"))
    broken = tmp_path / "python"
    broken.write_text("#!/bin/sh\nexit 1\n")
    broken.chmod(0o755)
    assert not interpreter.free_threaded(str(broken), str(broken))
    env = {interpreter.GIL_ENV: "1", "PYTHONPATH": "x"}
    assert (
        interpreter.environment(env, sys.executable, True)[interpreter.GIL_ENV] == "0"
    )
    assert interpreter.environment(env, sys.executable, False) is env
    assert env[interpreter.GIL_ENV] == "1"


def _gil(test, wall, free=False, **more):
    return {
        "kind": "gil", "test": test, "wall": wall, "cpu": wall, "parallelism": 1.0,
        "threads": 2,
        "gil_enabled": not free, "free_threaded": free, "failed": False, **more,
    }  # fmt: skip


def _facts(path, rows, free=False):
    head = gil.Heartbeat(0.02, 0.001).lines("test")[0]
    head.update(free_threaded=free, gil_enabled=not free)
    head["python"]["executable"] = "/ft/python" if free else "/gil/python"
    churn.append(path, [head, *rows])


def _pair(tmp_path):
    waits = {"gil_waiting": 0.9, "serialized": 0.8}
    _facts(
        tmp_path / "a.jsonl",
        [_gil("fast", 1.0, **waits), _gil("same", 0.5), _gil("only_gil", 0.3),
         _gil("broke", 0.2, failed=True), _gil("back", 0.4), _gil("fast", 0.9)],
    )  # fmt: skip
    _facts(
        tmp_path / "b.jsonl",
        [_gil("fast", 0.4, True), _gil("same", 0.5, True), _gil("only_free", 0.1, True),
         _gil("broke", 0.2, True), _gil("back", 0.4, True, gil_enabled=True),
         _gil("fast", 0.3, True, failed=True, parent=1, pid=2)],
        free=True,
    )  # fmt: skip
    return churn.load([tmp_path / "b.jsonl", tmp_path / "a.jsonl"])


def test_a_free_threaded_run_is_kept_apart_and_joined_by_test(tmp_path):
    facts = _pair(tmp_path)
    assert set(facts.gils) == {"fast", "same", "only_gil", "broke", "back"}
    assert set(facts.gil_free) == {"fast", "same", "only_free", "broke", "back"}
    assert facts.gils["fast"]["wall"] == 1.0 and not facts.gil_free["fast"]["failed"]
    rows, apart = policy.gil_cost(facts)
    assert [r["test"] for r in rows] == ["fast", "same"]
    fast = rows[0]
    assert (fast["with_gil"], fast["without"], fast["ratio"]) == (1.0, 0.4, 2.5)
    assert fast["saved"] == pytest.approx(0.6) and fast["gil_waiting"] == 0.9
    assert {r["test"]: r["why"] for r in apart} == {
        "back": "the GIL was enabled on the free-threaded build (an extension without "
        "support)",
        "broke": "failed with the GIL", "only_free": "ran without the GIL only",
        "only_gil": "ran with the GIL only",
    }  # fmt: skip
    assert [r["test"] for r in policy.gil_cost(facts, policy.Policy(gil_top=1))[0]] == [
        "fast"
    ]


def test_a_test_failed_in_either_run_twice_stays_failed(tmp_path):
    _facts(tmp_path / "a.jsonl", [_gil("t", 1.0, failed=True), _gil("t", 2.0, cpu=1.0)])
    _facts(tmp_path / "b.jsonl", [_gil("t", 1.0, True), _gil("t", 1.0, True, failed=1)])
    facts = churn.load([tmp_path / "a.jsonl", tmp_path / "b.jsonl"])
    assert facts.gils["t"]["failed"] and facts.gils["t"]["parallelism"] == 0.5
    assert facts.gil_free["t"]["failed"]
    assert policy.gil_cost(facts)[1] == [
        {"test": "t", "why": "failed with and without the GIL"}
    ]


def test_the_report_says_what_the_gil_costs(tmp_path, capsys):
    _pair(tmp_path)
    paths = [str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")]
    assert main(["churn", "report", *paths]) == 0
    text = capsys.readouterr().out
    version = platform.python_version()
    assert (
        "what the GIL costs: the 2 tests that saved the most wall time without it "
        f"(with: {version} at /gil/python; without: {version} at /ft/python):\n"
        "  fast: 1000 ms with the GIL, 400 ms without (2.50x, 600 ms saved); with it, "
        "900 ms waiting for it, serialized 80.0% of the time\n"
        "  same: 500 ms with the GIL, 500 ms without (1.00x, 0 ms saved)\n" in text
    )
    assert "4 tests not compared:\n  back: the GIL was enabled" in text
    assert "  only_gil: ran with the GIL only" in text
    _facts(tmp_path / "c.jsonl", [_gil("same", 0.5)])
    assert main(["churn", "report", str(tmp_path / "c.jsonl")]) == 0
    assert "what the GIL costs" not in capsys.readouterr().out


def test_a_failed_phase_marks_the_test_s_record(tmp_path):
    plugin = gil.Plugin(str(tmp_path / "f.jsonl"))

    class Report:  # pylint: disable=too-few-public-methods
        """A phase's outcome, as the hook sees it."""

        failed = True

    plugin.heartbeat.begin("t")
    plugin.pytest_runtest_logreport(Report())
    assert plugin.heartbeat.end()["failed"]
    plugin.heartbeat.begin("u")
    assert not plugin.heartbeat.end()["failed"]
    head = plugin.heartbeat.lines("test")[0]
    assert head["python"] == {
        "version": platform.python_version(), "executable": sys.executable
    }  # fmt: skip
    assert head["free_threaded"] == gil.free_threaded()


def _free_threaded_available() -> bool:
    uv = shutil.which("uv")
    if uv is None:
        return False
    done = subprocess.run(
        [uv, "python", "find", "3.14t"], capture_output=True, check=False
    )  # fmt: skip
    return done.returncode == 0


TESTS = """
import threading


def count(n):
    total = 0
    for i in range(n):
        total += i * i
    return total


def test_threads():
    pool = [threading.Thread(target=count, args=(3_000_000,)) for _ in range(2)]
    for one in pool:
        one.start()
    for one in pool:
        one.join()
"""


@pytest.mark.skipif(
    not _free_threaded_available(), reason="uv cannot provide Python 3.14t here"
)
def test_a_free_threaded_run_end_to_end(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.pysayme]\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_threads.py").write_text(TESTS)
    free = collect(
        tmp_path, tmp_path / "b.jsonl", "--backend", "gil", "--python", "3.14t",
        passed=True,
    )  # fmt: skip
    test = "tests/test_threads.py::test_threads"
    head = free.headers[0]
    venv = tmp_path / ".pysayme" / "venv-3.14t"
    assert head["free_threaded"] and head["python"]["version"].startswith("3.14")
    assert head["python"]["executable"].startswith(str(venv))
    assert (venv / interpreter.DONE).is_file()
    record = free.gil_free[test]
    assert not record["gil_enabled"] and record["stalls"] == "absent"
    assert record["wall"] > 0 and record["cpu"] > 0
    collect(tmp_path, tmp_path / "a.jsonl", "--backend", "gil", passed=True)
    facts = churn.load([tmp_path / "a.jsonl", tmp_path / "b.jsonl"])
    rows, apart = policy.gil_cost(facts)
    assert [r["test"] for r in rows] == [test] and not apart
    assert rows[0]["gil_waiting"] > 0
