"""A fake installed distribution ``fakelib`` and a project that duplicates it."""

import importlib
import os
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from textwrap import dedent

import pytest

pytest_plugins = ["pytester", "pysayme.plugin"]

UNRELATED = '''
def unrelated(path, mode):
    """Not in any dependency."""
    with open(path, mode) as fh:
        lines = [ln.rstrip() for ln in fh if not ln.startswith("#")]
    counts = {}
    for ln in lines:
        counts[ln.split("=")[0]] = counts.get(ln.split("=")[0], 0) + 1
    return max(counts, key=counts.get) if counts else None
'''

LIB = {
    "fakelib/__init__.py": """
        from . import dyn, lazy, stars
        from ._core import COLORS, accumulate, transform
        from .util import helper

        __all__ = [
            "COLORS", "STEPS", "TIMEOUT", "accumulate", "dyn", "helper", "lazy",
            "stars", "transform",
        ]
        TIMEOUT = 300
        STEPS = (1, 2, 3, 4)
    """,
    "fakelib/_core.py": """
        COLORS = ("crimson", "teal", "amber")


        def accumulate(values, scale):
            total = 0
            for item in values:
                if item.weight > scale:
                    total += item.weight * scale
                else:
                    total -= item.offset
            return total


        def transform(records, limit):
            out = []
            for rec in records:
                key = rec.name.lower().strip()
                if not key or key in out:
                    continue
                size = len(rec.payload) + rec.header.length
                if size > limit:
                    out.append((key, size // limit, size % limit))
                elif rec.flags & 0x10:
                    out.append((key, rec.flags >> 4, rec.checksum))
                else:
                    out.append((key, 0, rec.checksum ^ size))
            return sorted(out, key=lambda t: t[1])
    """,
    "fakelib/_hidden.py": """
        def secret(rows, width):
            grid = {}
            for row in rows:
                cell = row.cells[width] if width < len(row.cells) else None
                grid.setdefault(row.group, []).append(cell)
            return {k: v for k, v in grid.items() if v and v[0] is not None}
    """,
    "fakelib/util.py": """
        def helper(text, sep):
            parts = text.split(sep)
            return [p.strip().upper() for p in parts if p and p.isidentifier()]
    """,
    "fakelib/stars.py": """
        from ._star import *
    """,
    "fakelib/_star.py": """
        __all__ = ["starred"]


        def starred(words, width):
            lines, cur = [], []
            for w in words:
                if sum(map(len, cur)) + len(w) > width:
                    lines.append(" ".join(cur))
                    cur = []
                cur.append(w)
            return lines + [" ".join(cur)] if cur else lines


        def unlisted(table, key):
            seen = set()
            for row in table:
                k = row.get(key)
                if k in seen:
                    raise KeyError(k)
                seen.add(k)
            return sorted(seen, reverse=True)
    """,
    "fakelib/lazy/__init__.py": """
        import importlib


        def __getattr__(name):
            return getattr(importlib.import_module("._impl", __name__), name)


        __all__ = list(map(str, ("stubbed",)))
    """,
    "fakelib/lazy/__init__.pyi": """
        from ._impl import stubbed as stubbed

        __all__ = ["stubbed"]
    """,
    "fakelib/lazy/_impl.py": """
        def stubbed(items, n):
            buckets = [[] for _ in range(n)]
            for i, it in enumerate(items):
                buckets[hash(it.key) % n].append((i, it.value * 3))
            return [b for b in buckets if len(b) > 1]
    """,
    "fakelib/dyn.py": """
        import functools
        import importlib

        _impl = importlib.import_module("fakelib._dyn").dynamic
        dynamic = functools.wraps(_impl)(lambda *a: _impl(*a))
    """,
    "fakelib/_dyn.py": """
        def dynamic(stream, stop):
            total, count = 0.0, 0
            while count < stop:
                chunk = stream.read(count + 1)
                if not chunk:
                    break
                total += chunk.mean() ** 2
                count += 1
            return total / max(count, 1)
    """,
    "fakelib/ext.py": """
        def overload(fn):
            return lambda impl: impl


        @overload(len)
        def len_impl(seq):
            n = 0
            for item in seq.items:
                if item is not None and item.size:
                    n += item.size // 2
            return n
    """,
    "fakelib/tests/test_x.py": UNRELATED,
    "fakelib/__main__.py": UNRELATED,
}

PROJECT = {
    "pyproject.toml": """
        [project]
        name = "proj"

        [tool.pysayme]
        dists = ["fakelib", "proj"]
        roots = ["proj"]
    """,
    "proj/mod.py": dedent(UNRELATED) + dedent("""
        TIMEOUT = 300
        PALETTE = ("crimson", "teal", "amber")
        SEQ = (1, 2, 3, 4)


        def mysum(xs, factor):
            acc = 0
            for it in xs:
                if it.weight > factor:
                    acc += it.weight * factor
                else:
                    acc -= it.offset
            return acc


        def pipeline(source, cap, verbose, sink):
            if verbose:
                print("starting pipeline", cap, file=sink)
            out = []
            for rec in source:
                key = rec.name.lower().strip()
                if not key or key in out:
                    continue
                size = len(rec.payload) + rec.header.length
                if size > cap:
                    out.append((key, size // cap, size % cap))
                elif rec.flags & 0x10:
                    out.append((key, rec.flags >> 4, rec.checksum))
                else:
                    out.append((key, 0, rec.checksum ^ size))
            ranked = sorted(out, key=lambda t: t[1])
            totals = {name: a * b for name, a, b in ranked if a and b}
            for name, total in sorted(totals.items(), reverse=True):
                sink.write(f"{name}: {total:>12}\\n")
                sink.flush()
            while ranked and ranked[-1][2] < 0:
                ranked.pop()
            return ranked, totals, len(totals) / max(len(ranked), 1)


        def grid_of(lines, col):
            grid = {}
            for row in lines:
                cell = row.cells[col] if col < len(row.cells) else None
                grid.setdefault(row.group, []).append(cell)
            return {k: v for k, v in grid.items() if v and v[0] is not None}
        """),
}

KEYS = {
    "proj/mod.py:mysum -> fakelib:accumulate",
    "proj/mod.py:pipeline -> fakelib:transform",
    "proj/mod.py:TIMEOUT -> fakelib:TIMEOUT",
    "proj/mod.py:PALETTE -> fakelib:COLORS",
}


#: Seconds a process a test starts may take: more than any needs on a busy host, so one
#: that hangs fails its test and not the whole run.
CHILD_TIMEOUT = 300.0


def launch(command, check=False, **kw):
    """``subprocess.run`` of `command`, its output captured as text, ended after
    `CHILD_TIMEOUT` seconds."""
    kw = {"capture_output": True, "text": True, "timeout": CHILD_TIMEOUT, **kw}
    return subprocess.run(command, check=check, **kw)


def until(check, seconds=60.0):
    """Whether `check()` comes true within `seconds`: a wait on a condition another
    thread or process brings about, bounded so a test never waits for ever."""
    end = time.monotonic() + seconds
    while not check():
        if time.monotonic() > end:
            return False
        time.sleep(0.01)
    return True


def unstarved(measure, enough, tries=5):
    """The first of `tries` results of `measure` for which `enough` holds, as a host that
    left the threads under test without a CPU cannot show how they share the GIL; skipped
    where none does."""
    for _ in range(tries):
        got = measure()
        if enough(got):
            return got
    return pytest.skip(f"the host left the threads without a CPU in {tries} runs")


def write_tree(root, files):
    root = Path(root)
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dedent(text).lstrip(), encoding="utf-8")
    return root


def install(site, name, files, requires=()):
    """Write distribution `name`'s `files` and its dist-info, requiring
    `requires`, under `site`."""
    write_tree(site, files)
    info = Path(site, f"{name.replace('-', '_')}-1.0.dist-info")
    info.mkdir()
    needs = "".join(f"Requires-Dist: {r}\n" for r in requires)
    info.joinpath("METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n{needs}", "utf-8"
    )
    record = [f"{rel},," for rel in files] + [f"{info.name}/METADATA,,"]
    info.joinpath("RECORD").write_text("\n".join(record) + "\n", "utf-8")
    return Path(site)


def install_fakelib(site):
    """Write ``fakelib`` and its dist-info under `site`."""
    return install(site, "fakelib", LIB)


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    path = tmp_path / "cache"
    monkeypatch.setenv("PYSAYME_CACHE", str(path))
    return path


@pytest.fixture(name="site")
def fixture_site(tmp_path, monkeypatch):
    """Directory on sys.path holding the installed ``fakelib``."""
    path = install_fakelib(tmp_path / "site")
    monkeypatch.syspath_prepend(str(path))
    monkeypatch.setenv("PYTHONPATH", str(path))
    return path


@pytest.fixture
def project(site, monkeypatch):
    """A project, outside any git work tree, duplicating ``fakelib``."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(site.parent))
    return write_tree(site.parent / "project", PROJECT)


@pytest.fixture(name="here")
def fixture_here(monkeypatch, project):  # pylint: disable=redefined-outer-name
    """The test module's `project` as the working directory, its ``proj`` module
    imported, trace settings its own; tracemalloc as it was, after."""
    from pysayme import trace  # pylint: disable=import-outside-toplevel

    tracing = tracemalloc.is_tracing()
    monkeypatch.chdir(project)
    monkeypatch.delenv("PYSAYME_TRACE_BASE", raising=False)
    trace.use(project / "pyproject.toml")
    monkeypatch.syspath_prepend(str(project))
    sys.modules.pop("proj", None)
    yield importlib.import_module("proj")
    sys.modules.pop("proj", None)
    trace.use("pyproject.toml")
    if not tracing:
        tracemalloc.stop()


def collect(where, out, *options, tests=(), passed=False):
    """``pysayme churn collect --facts out *options -- *tests tests`` in the project at
    `where`; the facts it wrote. With `passed`, the tests must have passed too."""
    from pysayme import churn  # pylint: disable=import-outside-toplevel

    ahead = os.environ.get("PYTHONPATH")  # where pysayme itself comes from, if set
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [str(where), ahead])),
    }
    done = launch(
        [sys.executable, "-m", "pysayme.cli", "churn", "collect", "--facts", str(out),
         *options, "--", *tests, "-q", "-p", "no:cacheprovider", "-p", "no:pysayme",
         "-o", "addopts=", "tests"],
        cwd=where, env=env,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    assert not passed or "(pytest exited 0)" in done.stdout, done.stdout + done.stderr
    return churn.load(out)


def plugin_once(plugin, out):
    """Run a per-test plugin's hooks as an xdist controller (no test), then as a worker
    running one test ``t::x``; the facts it wrote to `out`."""
    from pysayme import churn  # pylint: disable=import-outside-toplevel

    plugin.pytest_sessionfinish(None)
    assert not out.exists()

    class Item:  # pylint: disable=too-few-public-methods
        """A test, as the plugin's hooks see it."""

        nodeid = "t::x"

    hook = plugin.pytest_runtest_protocol(Item(), None)
    next(hook)
    with pytest.raises(StopIteration):
        next(hook)
    plugin.pytest_sessionfinish(None)
    return churn.load(out)
