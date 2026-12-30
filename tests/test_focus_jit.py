"""Peak focus across nested, failed and native Numba compilation."""

# pylint: disable=protected-access
import sys
import tracemalloc
import types

import pytest

from conftest import write_tree
from pysayme import peak


@pytest.fixture(name="project")
def fixture_project(tmp_path):
    return write_tree(
        tmp_path,
        {
            "pyproject.toml": "[tool.pysayme]",
            "proj.py": """
        def work(kernel, before, after):
            first = bytearray(before)
            try:
                kernel(1)
            except ValueError:
                pass
            return len(first) + len(bytearray(after))
    """,
        },
    )


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("before,after", [(0, 1 << 20), (1 << 20, 0)])
def test_compilation_is_excluded_and_measurement_resumes(here, before, after, fail):
    focus = peak.Focus("proj.py:work")
    observed = []

    def compile_ir(depth):
        if depth:
            nested(depth - 1)
        observed.append(
            (tracemalloc.is_tracing(), sys.monitoring.get_events(focus.inner))
        )
        bytearray(8 << 20)
        if fail:
            raise ValueError

    nested = types.FunctionType(
        compile_ir.__code__,
        {**globals(), "__name__": "numba.core.compiler"},
        closure=compile_ir.__closure__,
    )
    assert focus.start()
    try:
        assert here.work(nested, before, after) == before + after
        assert observed == [(False, 0)] * (1 if fail else 2)
        assert tracemalloc.is_tracing()
        assert focus.depth == 0
        best = focus.best or {}
        assert best["segmented"]
        assert 1 << 20 <= best["excess"] < 2 << 20
        assert any("Numba" in line for line in peak._focus_lines(best))
    finally:
        focus.stop()


def test_numba_cold_dispatch_then_warm_repeat(here, tmp_path):
    numba = pytest.importorskip("numba")

    @numba.njit
    def kernel(value):
        return value + 1

    focus = peak.Focus("proj.py:work", checkpoint=str(tmp_path / "partial"))
    assert focus.start()
    try:
        here.work(kernel, 0, 1 << 20)
        best = focus.best or {}
        assert best["segmented"] and kernel.signatures
        assert best["live"][0][0] == "proj.py:7"
        here.work(kernel, 0, 1 << 20)
        best = focus.best or {}
        assert best["repeat"] and not best["segmented"]
    finally:
        focus.stop()
