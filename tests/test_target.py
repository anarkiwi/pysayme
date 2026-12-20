"""Bounded replay against pytest projects."""

import json

from pysayme import trace
from pysayme.target import targeted_trace

_SOURCE = """
import os
import pytest

def helper(x):
    return x + 2

@pytest.mark.parametrize("x", [3, 4])
def test_a(x):
    assert os.getenv("PYTEASTRAINER_CHILD") == "1"
    assert helper(x) > 4

def test_b():
    assert helper(3) == 5

def test_skip():
    pytest.skip()

def test_never():
    assert False
"""


def test_automatic_helpers(tmp_path, monkeypatch):
    (tmp_path / "test_sample.py").write_text(_SOURCE, encoding="utf-8")
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\naddopts = --cov --no-pysayme -n auto\n", encoding="utf-8"
    )
    coverage = tmp_path / ".coverage"
    coverage.write_bytes(b"untouched")
    monkeypatch.setenv("COVERAGE_FILE", str(coverage))
    monkeypatch.setenv("PYTEST_ADDOPTS", "--cov")
    items = ["test_sample.py::test_a[3]", "test_sample.py::test_b"]
    report = targeted_trace(
        items, tmp_path, 60, pytest_args=["-o", "console_output_style=count"]
    )
    assert report["complete"], report
    assert report["helpers"] == ["test_sample:helper"]
    assert any(row["name"] == "test_sample.py:helper" for row in report["discovery"])
    shared = next(
        row for row in report["cross_tests"] if row["op"] == "test_sample:helper"
    )
    assert shared["scopes"] == items
    assert coverage.read_bytes() == b"untouched"
    assert not (tmp_path / ".pysayme").exists()
    json.dumps(report)


def test_incomplete(tmp_path):
    (tmp_path / "test_sample.py").write_text(_SOURCE, encoding="utf-8")
    for item, message in [
        ("test_skip", "did not pass"),
        ("test_never", "pytest exited"),
    ]:
        report = targeted_trace([f"test_sample.py::{item}"], tmp_path, 30)
        assert not report["complete"]
        assert message in report["diagnostics"][0]


def test_budget(tmp_path):
    assert targeted_trace([], tmp_path, 1)["diagnostics"]
    assert (
        "budget"
        in targeted_trace(["test_foo.py::test_a"], tmp_path, 0)["diagnostics"][0]
    )
    assert (
        "budget"
        in targeted_trace(["test_foo.py::test_a"], tmp_path, 0.01)["diagnostics"][0]
    )


def test_stage_reports(pytester, monkeypatch):

    survey = pytester.path / "survey.json"
    result = pytester.path / "result.json"
    monkeypatch.setenv("PYSAYME_DISCOVERY_OUTPUT", str(survey))
    monkeypatch.setenv("PYSAYME_TARGET_RESULT", str(result))
    monkeypatch.setenv("PYSAYME_TRACE_OUTPUT", str(pytester.path / "calls.jsonl"))
    monkeypatch.setenv("PYSAYME_TRACE_CHILDREN", "0")
    monkeypatch.setenv("PYTEASTRAINER_CHILD", "1")
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    pytester.makepyfile(test_example=_SOURCE)
    for plugin in ("discovery", "trace"):
        trace.settings.cache_clear()
        done = pytester.runpytest_inprocess(
            "-p",
            "pysayme.target",
            "-p",
            f"pysayme.{plugin}",
            "--no-pysayme",
            "-k",
            "test_a",
        )
        done.assert_outcomes(passed=2)
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data["passed"] == [
            "test_example.py::test_a[3]",
            "test_example.py::test_a[4]",
        ]
        if plugin == "discovery":
            assert data["helpers"] == ["test_example:helper"]
            assert survey.is_file()
        else:
            assert data["cross_tests"] == []
    trace.settings.cache_clear()
