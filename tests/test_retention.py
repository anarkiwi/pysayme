"""Distinguish retained call results from transient and bounded caching."""

import functools
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from pysayme import retention
from pysayme.cli import main
from pysayme.retention import _blocks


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


def test_worker_dependency_attribution(tmp_path, monkeypatch):
    (tmp_path / "worker_bytes.py").write_text(
        "from base64 import b64decode\n"
        "def decode(): return b64decode(b'AAAA' * 32768)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    decode = import_module("worker_bytes").decode
    held = []
    with ThreadPoolExecutor(max_workers=1) as pool:

        def keep(_):
            held.append(pool.submit(decode).result())

        rows = retention.growth(keep, 3, 65536, progress=False)
    assert any(
        site.filename == decode.__code__.co_filename
        and site.lineno == 2
        and end - start >= 2 * 98304
        for site, start, end in rows
    )


def test_retention_net_only(tmp_path, monkeypatch, capsys):
    for name in ("first_dep", "second_dep"):
        (tmp_path / f"{name}.py").write_text(
            "import tracemalloc\ntraced = tracemalloc.is_tracing()\n"
        )
    (tmp_path / "net_growth.py").write_text(
        "held = []\ndef keep(i):\n"
        "    import first_dep, second_dep\n"
        "    assert not first_dep.traced and not second_dep.traced\n"
        "    held.append(bytearray(65536))\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    with patch.object(
        tracemalloc, "take_snapshot", wraps=tracemalloc.take_snapshot
    ) as sample:
        assert (
            main(
                [
                    "retention",
                    "net_growth:keep",
                    "--net-only",
                    "--preload",
                    "first_dep",
                    "--preload",
                    "second_dep",
                    "--runs",
                    "6",
                ]
            )
            == 0
        )
    output = capsys.readouterr().out
    assert sample.call_count == 2
    assert len(import_module("net_growth").held) == 6
    assert "first and last" in output and "net_growth.py:5" in output
    assert "every call" not in output


def test_portable_traceback_order():
    stack = (("leaf.py", 7), ("caller.py", 22))
    snapshot = tracemalloc.Snapshot([(0, 123, stack, 2)], 16)
    public = SimpleNamespace(
        traces=list(snapshot.traces), statistics=snapshot.statistics
    )
    assert list(_blocks(public)) == [(stack, 123)]


def test_shared_allocation_is_split_by_caller(tmp_path, monkeypatch, capsys):
    (tmp_path / "shared_alloc.py").write_text(
        "held = []\n"
        "def allocate(): held.append(bytearray(65536))\n"
        "def keep(i):\n"
        "    allocate()\n"
        "    if i < 2: allocate()\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    assert main(["retention", "shared_alloc:keep", "--runs", "4"]) == 0
    growing, plateau = capsys.readouterr().out.split("other sites with net growth")
    assert (
        "shared_alloc.py:2 called from " in growing and "shared_alloc.py:4:" in growing
    )
    assert (
        "shared_alloc.py:2 called from " in plateau and "shared_alloc.py:5:" in plateau
    )
