"""The redundancy tracer: repeats on identical bytes are found, constants and variants not."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

# pylint: disable=wrong-import-position,wrong-import-order,import-error
import trace_redundancy


def traced(work):
    """The calls `work` makes under one trace, as the records the report reads."""
    with trace_redundancy.Trace() as trace:
        work()
    return [one.__dict__ for one in trace.calls]


def test_a_primitive_run_twice_on_the_same_bytes_is_a_duplicate():
    signal = np.random.default_rng(0).standard_normal(256)
    calls = traced(lambda: [np.convolve(signal, signal[:8]) for _ in range(2)])
    duplicates, _ = trace_redundancy.analyse(calls)
    assert [(one["op"], one["calls"]) for one in duplicates] == [("numpy:convolve", 2)]


def test_the_same_input_under_other_parameters_is_a_sibling_not_a_duplicate():
    signal = np.random.default_rng(1).standard_normal(256)
    calls = traced(lambda: [np.fft.fft(signal, n) for n in (256, 512)])
    duplicates, siblings = trace_redundancy.analyse(calls)
    assert not duplicates
    assert [one["count"] for one in siblings] == [2]


def test_constant_arrays_repeat_by_coincidence_and_are_left_out():
    zeros = np.zeros(64)
    calls = traced(lambda: [np.convolve(zeros, zeros[:4]) for _ in range(3)])
    assert len(calls) == 3
    assert not trace_redundancy.analyse(calls)[0]


def test_a_duplicate_under_two_tags_is_reported_as_shared():
    signal = np.random.default_rng(2).standard_normal(128)
    with trace_redundancy.Trace() as trace:
        for tag in ("one", "two"):
            trace.tag = tag
            np.convolve(signal, signal[:4])
    duplicates, _ = trace_redundancy.analyse([one.__dict__ for one in trace.calls])
    assert duplicates[0]["tags"] == ["one", "two"]


def test_a_traced_call_that_calls_a_traced_call_is_one_op():
    signal = np.random.default_rng(3).standard_normal(64)
    calls = traced(
        lambda: np.convolve(np.fft.ifft(np.fft.fft(signal)).real, signal[:4])
    )
    assert [one["op"] for one in calls if one["op"].startswith("numpy:conv")] == [
        "numpy:convolve"
    ]


def test_numba_kernels_become_recorded_plain_functions_in_no_jit_mode(monkeypatch):
    numba = __import__("numba")
    monkeypatch.setattr(numba, "njit", numba.njit)
    monkeypatch.setattr(numba, "jit", numba.jit)
    monkeypatch.setenv("NUMBA_DISABLE_JIT", "1")
    trace_redundancy.no_jit()

    @numba.njit(cache=False)
    def double(values):
        return values * 2

    values = np.arange(8.0)
    with trace_redundancy.Trace() as trace:
        double(values)
        double(values)
    duplicates, _ = trace_redundancy.analyse([one.__dict__ for one in trace.calls])
    assert [(one["op"].split(".")[-1], one["calls"]) for one in duplicates] == [
        ("double", 2)
    ]


def test_the_report_names_the_repeat(tmp_path):
    signal = np.random.default_rng(4).standard_normal(128)
    with trace_redundancy.Trace() as trace:
        trace.scope = "s"
        for _ in range(2):
            np.convolve(signal, signal[:4])
    trace.dump(str(tmp_path / "t.jsonl"))
    text = trace_redundancy.report(str(tmp_path / "t.jsonl"))
    assert "numpy:convolve" in text and "duplicates" in text


@pytest.fixture(name="fresh_settings")
def fixture_fresh_settings(monkeypatch, tmp_path):
    """Settings read from an empty directory with no variables, and read again after."""
    monkeypatch.chdir(tmp_path)
    for name in ("REDUNDANCY_PURE", "REDUNDANCY_FORWARDERS", "REDUNDANCY_TRACE"):
        monkeypatch.delenv(name, raising=False)
    trace_redundancy.settings.cache_clear()
    yield tmp_path
    trace_redundancy.settings.cache_clear()


@pytest.mark.usefixtures("fresh_settings")
def test_settings_default_to_nothing_named():
    assert trace_redundancy.settings() == {
        "pure": (),
        "forwarders": (),
        "output": trace_redundancy.OUTPUT,
    }


def test_settings_come_from_pyproject_and_the_environment_overrides_them(
    fresh_settings, monkeypatch
):
    (fresh_settings / "pyproject.toml").write_text(
        "[tool.trace_redundancy]\n"
        'pure = ["pkg.mod:taps"]\n'
        'forwarders = ["backend.py"]\n'
        'output = "from-file.jsonl"\n',
        encoding="utf-8",
    )
    assert trace_redundancy.settings() == {
        "pure": ("pkg.mod:taps",),
        "forwarders": ("backend.py",),
        "output": "from-file.jsonl",
    }
    monkeypatch.setenv("REDUNDANCY_PURE", "a:b,c:d")
    monkeypatch.setenv("REDUNDANCY_TRACE", "from-env.jsonl")
    trace_redundancy.settings.cache_clear()
    got = trace_redundancy.settings()
    assert got["pure"] == ("a:b", "c:d")
    assert got["output"] == "from-env.jsonl"
    assert got["forwarders"] == ("backend.py",)


def test_an_unknown_settings_key_is_refused(fresh_settings):
    (fresh_settings / "pyproject.toml").write_text(
        "[tool.trace_redundancy]\npures = []\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="pures"):
        trace_redundancy.settings()


def test_each_array_argument_is_digested_once(monkeypatch):
    seen = []
    real = trace_redundancy._digest  # pylint: disable=protected-access

    def counting(value):
        seen.append(1)
        return real(value)

    monkeypatch.setattr(trace_redundancy, "_digest", counting)
    trace = trace_redundancy.Trace()
    trace.record("op", (np.arange(8.0), 3), {"axis": 1}, 0.0)
    assert len(seen) == 3  # two positional values and one keyword, each once
    assert trace.calls[0].params == "3,axis=1"


def test_the_plugin_traces_a_test_run_and_the_report_names_the_repeat(tmp_path):
    (tmp_path / "helper.py").write_text(
        "import numpy as np\n\ndef taps(n):\n    return np.hanning(n)\n",
        encoding="utf-8",
    )
    (tmp_path / "test_work.py").write_text(
        "import numpy as np\n"
        "import helper\n\n"
        "def test_repeats():\n"
        "    signal = np.random.default_rng(0).standard_normal(256)\n"
        "    for _ in range(2):\n"
        "        np.convolve(signal, helper.taps(8))\n",
        encoding="utf-8",
    )
    trace = tmp_path / "out.jsonl"
    env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": f"{TOOLS}:{tmp_path}",
        "REDUNDANCY_TRACE": str(trace),
        "REDUNDANCY_PURE": "helper:taps",
    }
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "trace_redundancy", "-n0", "-q"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    calls = [one.__dict__ for one in _read(trace)]
    ops = {one["op"] for one in calls}
    assert {"numpy:convolve", "helper:taps"} <= ops
    duplicates, _ = trace_redundancy.analyse(calls)
    assert {(one["op"], one["calls"]) for one in duplicates} == {
        ("numpy:convolve", 2),
        ("helper:taps", 2),
    }
    assert all("test_work.py::test_repeats" in one["scope"] for one in duplicates)


def test_the_command_line_prints_the_report(tmp_path, capsys):
    signal = np.random.default_rng(5).standard_normal(128)
    with trace_redundancy.Trace() as trace:
        for _ in range(2):
            np.convolve(signal, signal[:4])
    trace.dump(str(tmp_path / "t.jsonl"))
    assert (
        trace_redundancy.main(["report", str(tmp_path / "t.jsonl"), "--top", "3"]) == 0
    )
    assert "numpy:convolve" in capsys.readouterr().out


def _read(path):
    """The calls a trace file holds."""
    with open(path, encoding="utf-8") as lines:
        return [
            trace_redundancy.Call(**json.loads(line)) for line in lines if line.strip()
        ]
