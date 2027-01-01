"""Behavioural fingerprinting end to end on a fake library and project."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import CHILD_TIMEOUT, install, until, write_tree
from pysayme import behaviour, load_config, probe, report, runtime
from pysayme.cli import main

LIB = {
    "behavelib/__init__.py": """
        from ._impl import (
            checksum, fill, int_cumsum, mean_a, mean_b, pick, ramp, square, tri, unit
        )

        __all__ = [
            "checksum", "fill", "int_cumsum", "mean_a", "mean_b", "pick", "ramp",
            "square", "tri", "unit",
        ]
    """,
    "behavelib/_impl.py": '''
        import numpy as np


        def checksum(data: bytes) -> int:
            out = 0
            for i, b in enumerate(data):
                out = (out * 31 + b * (i + 1)) % 65521
            return out


        def ramp(n: int, reverse=False):
            r = np.arange(n, dtype=float) ** 2
            return r[::-1] if reverse else r


        def pick(x, mode="first"):
            """One end of `x`.

            Parameters
            ----------
            x : array_like
                Values.
            mode : {'first', 'last'}
                Which end.
            """
            return float(x[0] if mode == "first" else x[-1])


        def square(n: int) -> int:
            return n * n


        def tri(n: int) -> int:
            total = 0
            for k in range(n + 1):
                total += k
            return total


        def unit(x: np.ndarray):
            return x / np.linalg.norm(x)


        def mean_a(x: np.ndarray) -> float:
            return float(np.mean(x))


        def mean_b(x: np.ndarray) -> float:
            return float(np.sum(x) / len(x))


        def fill(size: int, value: np.ndarray) -> np.ndarray:
            return np.full_like(value, value, dtype=type(size))


        def int_cumsum(x: np.ndarray) -> np.ndarray:
            return np.cumsum(x.astype(np.int64))
    ''',
}

PROJECT = {
    "pyproject.toml": """
        [tool.pysayme]
        dists = ["behavelib"]
        roots = ["app"]
        self = false
        jobs = 2
        behaviour = true
    """,
    "app/__init__.py": "",
    "app/calc.py": """
        import functools

        import numpy as np

        import behavelib


        def adler_ish(data: bytes) -> int:
            step = lambda acc, pair: (acc * 31 + pair[0] * pair[1]) % 65521
            return functools.reduce(step, enumerate(data, 1), 0)


        def via_lib(data: bytes) -> int:
            return behavelib.checksum(data)


        def descending(n: int):
            return np.array([float(k * k) for k in range(n - 1, -1, -1)])


        def scaled_ramp(n: int):
            return 3.0 * np.arange(n) ** 2


        def avg(x: np.ndarray) -> float:
            return float(sum(x) / len(x))


        def lucky(n: int) -> int:
            return n * n if n in (3, 8, 5, 12) else -1


        def flat(x: np.ndarray) -> int:
            return 7


        def same(x: np.ndarray):
            return x.copy()


        def last(x):
            return float(x[len(x) - 1])


        def normalise(x: np.ndarray):
            return x / np.sqrt((x * x).sum())


        def named(text: str) -> str:
            return text


        def shares(want: int, have: np.ndarray) -> np.ndarray:
            have = np.asarray(have, dtype=np.int64)
            out, left = np.zeros_like(have), int(min(want, have.sum()))
            for rest, at in enumerate(np.argsort(have, kind="stable")):
                out[at] = min(have[at], left // (len(have) - rest))
                left -= int(out[at])
            return out


        def running(x: np.ndarray) -> np.ndarray:
            total, out = 0, []
            for v in x:
                total += int(v)
                out.append(total)
            return np.array(out)


        class Holder:
            @staticmethod
            def sq(n: int) -> int:
                return n**2

            @staticmethod
            def tri(n: int) -> int:
                return sum(range(n + 1))
    """,
}

KEYS = {
    "app/calc.py:adler_ish -> behavelib:checksum",
    "app/calc.py:descending -> behavelib:ramp",
    "app/calc.py:scaled_ramp -> behavelib:ramp",
    "app/calc.py:last -> behavelib:pick",
    "app/calc.py:normalise -> behavelib:unit",
    "app/calc.py:Holder.tri -> behavelib:tri",
    "app/calc.py:running -> behavelib:int_cumsum",
}


@pytest.fixture(name="proj")
def fixture_proj(tmp_path, monkeypatch):
    site = install(tmp_path / "site", "behavelib", LIB)
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    return write_tree(tmp_path / "project", PROJECT)


def test_report(proj):
    cfg = load_config(proj / "pyproject.toml", progress=False)
    found = report(cfg)
    assert set(found) == KEYS
    assert found["app/calc.py:adler_ish -> behavelib:checksum"] == (
        "app/calc.py:8 adler_ish behaves like behavelib:checksum on the probe set"
    )
    descending = found["app/calc.py:descending -> behavelib:ramp"]
    assert "behavelib:ramp(reverse=True) on" in descending
    assert found["app/calc.py:scaled_ramp -> behavelib:ramp"].endswith(" up to scale")
    assert "pick(mode='last')" in found["app/calc.py:last -> behavelib:pick"]
    cfg.ambiguous = True
    extra = report(cfg)
    assert set(extra) - KEYS == {"app/calc.py:avg -> behavelib:mean_a"}
    assert extra["app/calc.py:avg -> behavelib:mean_a"].endswith("(one of 2 alike)")


def test_cli_flag(proj, capsys):
    text = (proj / "pyproject.toml").read_text().replace("behaviour = true", "")
    (proj / "pyproject.toml").write_text(text)
    cfg = str(proj / "pyproject.toml")
    assert main(["--config", cfg]) == 0
    assert main(["--config", cfg, "--behaviour", "--no-introspect"]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[len(KEYS) :] == ["", "summary:", f"  {len(KEYS)} behaviour matches"]


UNRULY = """
    import multiprocessing
    import os
    from multiprocessing import resource_tracker

    HELD = []


    def lock(n: int) -> int:
        HELD.append(multiprocessing.Lock())
        with open(os.environ["LOCK_MARKER"], "wb"):
            pass
        return 3 * n + 1


    def scribble(n: int) -> int:
        fd = resource_tracker._resource_tracker._fd
        if fd is not None:
            os.write(fd, b"scribble" + bytes([10]))
        return 5 * n + 2


    def hang(n: int) -> int:
        lock(n)
        while True:
            n += 1


    def crash(n: int) -> int:
        lock(n)
        os._exit(3)
"""


def session(sid):
    """The pids of the live processes of session `sid`."""
    out = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text(encoding="ascii", errors="replace")
        except OSError:
            continue
        state, _, _, member = fields.rpartition(")")[2].split()[:4]
        if int(member) == sid and state != "Z":
            out.append(int(stat.parent.name))
    return out


def test_children_that_hang_or_die_leave_no_tracker_noise_or_process(proj, tmp_path):
    write_tree(proj, {"app/calc.py": UNRULY})
    code = "import sys; from pysayme.cli import main; sys.exit(main(sys.argv[1:]))"
    with subprocess.Popen(
        [sys.executable, "-c", code, "--config", str(proj / "pyproject.toml")],
        env={
            **os.environ,
            "LOCK_MARKER": str(tmp_path / "lock"),
            "PYTHONPATH": str(tmp_path / "site"),
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as child:
        out, err = child.communicate(timeout=CHILD_TIMEOUT)
    assert child.returncode == 0 and not out, err
    assert (tmp_path / "lock").exists()
    assert "project behaviour" not in err
    assert "resource_tracker" not in err and "Traceback" not in err
    assert until(lambda: not session(child.pid)), session(child.pid)


def test_importable(tmp_path):
    root = write_tree(
        tmp_path, {"pkg/__init__.py": "", "pkg/sub/__init__.py": "", "pkg/sub/m.py": ""}
    )
    root = root.resolve()
    assert behaviour.importable(root / "pkg/sub/m.py") == (str(root), "pkg.sub.m")
    assert behaviour.importable(root / "pkg/sub/__init__.py") == (str(root), "pkg.sub")
    (root / "s.py").write_text("")
    assert behaviour.importable(root / "s.py") == (str(root), str(root / "s.py"))


class FakePool:  # pylint: disable=too-few-public-methods
    """Records the tasks it is given and fingerprints each as `fp`."""

    def __init__(self, fp):
        self.fp, self.tasks = fp, []

    def map(self, tasks, *_):
        self.tasks += tasks
        return [{(b, t): self.fp for b in task[1] for t in task[2]} for task in tasks]


def test_library_fingerprints_cached(cache):
    spec = probe.Spec((probe.UNKNOWN, frozenset({"int"})), ((), (("k", True),)))
    lone = probe.Spec((frozenset({"bytes"}),))
    idx = [
        SimpleNamespace(
            key="k1",
            callables=[runtime.Callable("m:f", spec), runtime.Callable("m:g", lone)],
        )
    ]
    fp = probe.Fingerprint((b"a",), (b"b",), True, True)
    demand = [("f8[]", "int"), ("int", "int"), ("int", "f8[]"), ("bytes",)]
    pool = FakePool(fp)
    got = behaviour.library_fingerprints(idx, demand, pool)
    assert {k[2] for k in got if k[0] == "m:f"} == {("f8[]", "int"), ("int", "int")}
    assert len(got) == 5 and len(pool.tasks) == 2
    assert (cache / "behaviour-k1.pkl").is_file()
    again = FakePool(None)
    assert behaviour.library_fingerprints(idx, demand, again) == got
    assert not again.tasks
    fresh = behaviour.library_fingerprints(idx, demand, FakePool(None), cache=False)
    assert set(fresh) == set(got) and set(fresh.values()) == {None}
