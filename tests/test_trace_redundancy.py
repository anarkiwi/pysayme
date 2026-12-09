"""The redundancy tracer: repeats on identical bytes are found, constants and variants not."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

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
