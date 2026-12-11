"""Per-invocation peak memory, and the lines (in dependencies too) that held it."""

import os
import subprocess
import sys

import pytest

from pysayme import peak
from pysayme.cli import _flags

PROJECT = """
import numpy as np

def padded(x):
    wide = np.pad(x, 1 << 18)
    return float(wide.sum())

def convolved(x):
    return float(np.convolve(x, x[:8]).max())

def lean(x):
    return float(x.sum())

def outer(x):
    return padded(x) + lean(x)
"""

TESTS = """
import numpy as np
from proj import outer, convolved

def test_outer():
    assert outer(np.ones(1 << 16)) > 0

def test_convolved():
    assert convolved(np.ones(1 << 18)) == 8.0
"""


def _run(tmp_path, out, focus=None, test="tests"):
    env = {
        **os.environ,
        peak.ENV: str(out),
        peak.ENV + "_MIN_BYTES": str(1 << 20),
        "PYTHONPATH": str(tmp_path),
    }
    env.pop(peak.FOCUS, None)
    if focus:
        env[peak.FOCUS] = focus
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "pysayme.peak", "-p", "no:pysayme",
         "-p", "no:cacheprovider", "-q", "-o", "addopts=", test],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    return peak.read(out)


@pytest.fixture(name="project")
def fixture_project(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.pysayme]\n")
    (tmp_path / "proj.py").write_text(PROJECT)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_proj.py").write_text(TESTS)
    return tmp_path


def test_the_survey_ranks_calls_by_what_they_hold_beyond_inputs_and_result(project):
    rows = peak.ranked(_run(project, project / "s.jsonl"), 0)
    by = {r["func"]: r for r in rows}
    assert "proj.py:lean" not in by
    padded = by["proj.py:padded"]
    assert padded["over"] > 4e6 and padded["given"] == 1 << 19 and padded["made"] == 0
    assert padded["test"] == "tests/test_proj.py::test_outer"
    assert "proj.py:outer" not in by  # its peak is padded's
    assert padded["callers"] == ["proj.py:outer"]
    assert rows[0]["func"] == "proj.py:padded"


def test_a_focus_names_the_dependency_line_that_held_the_peak(project):
    got = _run(
        project, project / "f.jsonl", "proj.py:padded", "tests/test_proj.py::test_outer"
    )
    [focus] = got
    places = [(p, d) for p, d, _ in focus["live"]]
    assert any(p == "proj.py:5" and "numpy" in d for p, d in places), places
    lines = peak.report(peak.ranked(_run(project, project / "s.jsonl"), 1)[0], focus)
    assert any("live at the peak: proj.py:5 -> numpy" in line for line in lines)


def test_a_focus_charges_a_peak_inside_a_c_call_to_the_line_that_made_it(project):
    got = _run(
        project,
        project / "c.jsonl",
        "proj.py:convolved",
        "tests/test_proj.py::test_convolved",
    )
    [focus] = got
    assert focus["c_peaks"], focus
    line, _name, size = focus["c_peaks"][0]
    assert "numpy" in line and size >= 1 << 16


def test_flags_keep_options_and_drop_paths_and_spreading():
    args = ["-q", "-n", "4", "-m", "not slow", "-p", "no:x", "--no-pysayme", "tests"]
    assert _flags(args) == ["-q", "-p", "no:x", "--no-pysayme"]


def test_an_exception_through_library_code_leaves_the_survey_running(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.pysayme]\n")
    (tmp_path / "proj.py").write_text(
        "import json\nimport numpy as np\n\n"
        "def parse(text):\n"
        "    try:\n        return json.loads(text)\n    except ValueError:\n"
        "        return None\n\n"
        "def big(n):\n    parse('{')\n    return float(np.ones(n).sum())\n"
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_proj.py").write_text(
        "from proj import big\n\ndef test_big():\n    assert big(1 << 20) == 1 << 20\n"
    )
    rows = peak.ranked(_run(tmp_path, tmp_path / "s.jsonl"), 0)
    assert [r["func"] for r in rows] == ["proj.py:big"]


def test_a_cached_python_function_is_no_c_call():
    import functools

    @functools.lru_cache
    def cached(n):
        return n

    assert peak._python(cached)
    assert not peak._python(len)
