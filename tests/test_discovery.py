"""Test helper discovery and consumer attribution."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from pysayme import trace


@pytest.mark.parametrize("workers", [0, 2])
def test_survey(pytester, workers):
    source = """
        import ast
        from pathlib import Path

        def source():
            Path(__file__).read_bytes()
            ast.parse("1 + 1")
            return ast.parse(Path(__file__).read_text(encoding="utf-8"))

        def test_one():
            assert source().body

        def test_two():
            assert source().type_ignores == []
    """
    pytester.makepyfile(source)
    pytester.runpytest_subprocess(
        "-p", "pysayme.discovery", "-n", str(workers)
    ).assert_outcomes(passed=2)
    rows = json.loads(
        (pytester.path / ".pysayme/discovery.json").read_text(encoding="utf-8")
    )
    by_name = {row["name"]: row for row in rows}
    helper = by_name["test_survey.py:source"]
    assert helper["calls"] == 2
    assert helper["consumers"] == [
        "test_survey.py::test_one",
        "test_survey.py::test_two",
    ]
    assert by_name["ast:parse"]["calls"] >= 2
    assert any(name.endswith(":Path.read_text") for name in by_name)
    assert any(
        row["name"].endswith(":Path.read_bytes") and row["fingerprint"] for row in rows
    )
    assert len({row["fingerprint"] for row in rows if row["name"] == "ast:parse"}) >= 2


def test_thread_submission():
    with ThreadPoolExecutor(1) as pool, trace.Trace() as recording:
        recording.scope = "first"
        first = pool.submit(np.convolve, [1, 2], [3, 4])
        recording.scope = "second"
        second = pool.submit(np.convolve, [5, 6], [7, 8])
        assert first.result().tolist() == [3, 10, 8]
        assert second.result().tolist() == [35, 82, 48]
    assert [entry.scope for entry in recording.calls] == ["first", "second"]
