"""Distinguish retained call results from transient and bounded caching."""

import functools
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module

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
    assert main(["retention", "holding:keep", "--frames", "1"]) == 0
    text = capsys.readouterr().out
    assert "across the process" in text and "holding.py:2" in text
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


def test_retention_worker_module(tmp_path, monkeypatch):
    (tmp_path / "worker_arrays.py").write_text(
        "import numpy as np\n"
        "def allocate(): return np.zeros(65536, dtype=np.uint8)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    allocate = import_module("worker_arrays").allocate
    held = []
    with ThreadPoolExecutor(max_workers=1) as pool:

        def keep(_):
            held.append(pool.submit(allocate).result())

        rows = retention.growth(keep, 4, 65536, progress=False)
    assert any(
        site.filename == allocate.__code__.co_filename
        and site.lineno == 2
        and end - start >= 3 * 65536
        for site, start, end in rows
    )


def test_retention_plateau(tmp_path, monkeypatch, capsys):
    (tmp_path / "bounded_arrays.py").write_text(
        "from functools import lru_cache\n"
        "import numpy as np\n"
        "@lru_cache(8)\n"
        "def keep(i): return np.zeros(65536, dtype=np.uint8)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    assert main(["retention", "bounded_arrays:keep", "--runs", "12"]) == 0
    output = capsys.readouterr().out
    growing, plateau = output.split("other sites with net growth")
    assert "bounded_arrays.py:4" not in growing
    held = plateau.split("bounded_arrays.py:4: ")[1].split(" bytes still held")[0]
    assert int(held.replace(",", "")) >= 8 * 65536
