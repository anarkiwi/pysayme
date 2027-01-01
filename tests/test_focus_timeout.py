"""Focus deadline and main-thread traceback diagnostics."""

from contextlib import ExitStack
import os
from pathlib import Path
import select
import signal
import sys
from types import SimpleNamespace

import pytest

# pylint: disable=protected-access
from conftest import write_tree
from pysayme import cli, focus_timeout


@pytest.fixture(name="project")
def fixture_project(tmp_path):
    return write_tree(
        tmp_path,
        {"pyproject.toml": "[tool.pysayme]", "proj.py": "", "tests/test_proj.py": ""},
    )


@pytest.mark.parametrize("terminal", [True, False])
def test_focus_timeout_is_bounded_and_shows_progress(capsys, monkeypatch, terminal):
    monkeypatch.setattr(sys.stderr, "isatty", lambda: terminal)
    done, timed_out = cli._focus(
        [sys.executable, "-c", "import time; time.sleep(2)"],
        os.environ,
        0.1,
        "focus fixture",
    )
    assert timed_out
    assert done.returncode != 0
    assert ("focus fixture" in capsys.readouterr().err) == terminal


def test_focus_returns_successful_child_output():
    done, timed_out = cli._focus(
        [sys.executable, "-c", "print('complete')"], os.environ, 2, "focus fixture"
    )
    assert not timed_out
    assert done.returncode == 0
    assert done.stdout.strip() == "complete"


def test_timeout_captures_current_line_before_first_checkpoint(
    project, monkeypatch, capsys, request
):
    monkeypatch.chdir(project)
    os.mkfifo("ready")
    ready = os.open("ready", os.O_RDWR | os.O_NONBLOCK)
    request.addfinalizer(lambda: os.close(ready))
    stop = focus_timeout.stop

    def stop_when_ready(child, stack):
        try:
            assert select.select([ready], [], [], 60)[0]
            assert os.read(ready, 1) == b"1"
        finally:
            stop(child, stack)

    monkeypatch.setattr(focus_timeout, "stop", stop_when_ready)
    (project / "proj.py").write_text(
        "import os, signal\n"
        "def stalled():\n"
        "    if os.environ.get('PYSAYME_PEAK_FOCUS'):\n"
        "        ready = os.open('ready', os.O_WRONLY)\n"
        "        os.write(ready, b'1'); signal.pause()\n"
        "    return len(bytearray(1 << 23))\n"
    )
    (project / "tests/test_proj.py").write_text(
        "from proj import stalled\ndef test_call():\n    assert stalled()\n"
    )
    assert (
        cli.main(
            [
                "peak",
                "--focus-timeout",
                "0",
                "--",
                "-p",
                "no:pysayme",
                "-o",
                "addopts=",
                "tests",
            ]
        )
        == 0
    )
    err = capsys.readouterr().err
    assert "running at timeout: proj.py:5" in err


def test_timeout_selects_main_thread_and_project_caller(project, here):
    path = project / "stack"
    path.write_text(
        "10\nCurrent thread 0x000b (most recent call first):\n"
        '  File "worker.py", line 1 in run\n'
        "Thread 0x000a (most recent call first):\n"
        '  File "/lib/site-packages/pkg/slow.py", line 7 in work\n'
        f'  File "{here.__file__}", line 5 in padded\n'
    )
    assert focus_timeout.location(path) == "pkg/slow.py:7 (called from proj.py:5)"


@pytest.mark.usefixtures("here")
def test_timeout_skips_sampler_and_its_dependencies(project):
    package = project / "alias"
    package.symlink_to(Path(focus_timeout.__file__).parent, target_is_directory=True)
    source = project / "source"
    source.symlink_to(project, target_is_directory=True)
    path = project / "stack"
    sample = (
        "10\nCurrent thread 0x000a (most recent call first):\n"
        '  File "/lib/site-packages/psutil/_psosx.py", line 7 in memory_info\n'
        f'  File "{package}/runtime.py", line 12 in resident\n'
        f'  File "{package}/peak.py", line 23 in sample\n'
    )
    path.write_text(sample)
    assert focus_timeout.location(path) is None
    caller = f'  File "{source}/proj.py", line 5 in work\n'
    path.write_text(sample + caller)
    assert focus_timeout.location(path) == "proj.py:5"
    path.write_text(
        sample
        + '  File "/lib/site-packages/pkg/slow.py", line 8 in run\n'
        + caller
        + f'  File "{source}/proj.py", line 10 in outer\n'
    )
    assert focus_timeout.location(path) == "pkg/slow.py:8 (called from proj.py:5)"


def test_timeout_respects_reserved_signal(tmp_path, monkeypatch, request):
    path = tmp_path / "stack"
    monkeypatch.setattr(signal, "getsignal", lambda sig: signal.SIG_IGN)
    focus_timeout.arm(request.config, path)
    assert not path.exists()


def test_timeout_registration_cleanup(tmp_path):
    path = tmp_path / "stack"
    with ExitStack() as cleanup:
        focus_timeout.arm(SimpleNamespace(add_cleanup=cleanup.callback), path)
        assert focus_timeout.location(path) is None
    assert not focus_timeout.faulthandler.unregister(signal.SIGUSR2)
