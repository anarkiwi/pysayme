"""Focus deadline and main-thread traceback diagnostics."""

from contextlib import ExitStack
import os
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


def test_focus_timeout_is_bounded_and_shows_progress(capsys):
    done, timed_out = cli._focus(
        [sys.executable, "-c", "import time; time.sleep(2)"],
        os.environ,
        0.1,
        "focus fixture",
    )
    assert timed_out
    assert done.returncode != 0
    assert "focus fixture" in capsys.readouterr().err


def test_focus_returns_successful_child_output():
    done, timed_out = cli._focus(
        [sys.executable, "-c", "print('complete')"], os.environ, 2, "focus fixture"
    )
    assert not timed_out
    assert done.returncode == 0
    assert done.stdout.strip() == "complete"


def test_timeout_captures_current_line_before_first_checkpoint(
    project, monkeypatch, capsys
):
    monkeypatch.chdir(project)
    (project / "proj.py").write_text(
        "import os, time\n"
        "def stalled():\n"
        "    if os.environ.get('PYSAYME_PEAK_FOCUS'):\n"
        "        time.sleep(60)\n"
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
                "5",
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
    assert "running at timeout: proj.py:4" in err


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
