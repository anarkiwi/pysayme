"""Distinguish retained call results from transient and bounded caching."""

import functools
import tracemalloc

import numpy as np
import pytest

from pysayme import retention
from pysayme.cli import main


def test_retention_distinct_keys():
    seen = []

    def allocate(key):
        seen.append(key)
        return np.zeros(1 << 15, dtype=np.uint8)

    cached = functools.lru_cache(None)(allocate)
    rows = retention.growth(cached, 5, 1 << 15, progress=False)
    assert seen == list(range(5))
    assert sum(end - start for _, start, end in rows) >= 4 << 15
    assert not tracemalloc.is_tracing()
    for target in (allocate, functools.lru_cache(2)(allocate)):
        assert not retention.growth(target, 5, 1 << 15, progress=False)


def test_retention_cli(tmp_path, monkeypatch, capsys):
    (tmp_path / "holding.py").write_text(
        "held = []\ndef keep(i): held.append(bytearray(65536))\n"
        "def fail(i): raise ValueError('failed input')\n"
        "def lazy(i): yield i\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    assert main(["retention", "holding:keep", "--runs", "3"]) == 0
    text = capsys.readouterr().out
    assert "holding.py:2" in text and "bytes retained" in text
    for bad in ("unknown", "holding:fail", "holding:lazy"):
        assert main(["retention", bad]) == 2
    assert not tracemalloc.is_tracing()
    with pytest.raises(ValueError):
        retention.growth(test_retention_cli, 2, 1)
    tracemalloc.start()
    try:
        assert main(["retention", "holding:keep"]) == 2
        assert tracemalloc.is_tracing()
    finally:
        tracemalloc.stop()
