"""Runtime exports: object records, module exports, child isolation, merging."""

# pylint: disable=too-few-public-methods

import functools
import math
import multiprocessing.util
import os
import select
import signal
import subprocess
import sys
import time
import types
from multiprocessing import resource_tracker
from pathlib import Path
from unittest.mock import MagicMock, call

import numpy as np
import psutil
import pytest

from conftest import write_tree
from pysayme import probe, runtime


def plain(a, b):
    return a + b


@functools.wraps(plain)
def wrapper(*a):
    return plain(*a)


class Lying:
    """A class whose ``__module__`` names another module."""

    def method(self):
        return self


Lying.__module__ = "elsewhere"


class Calls:
    """A Python callable instance."""

    def __call__(self):
        return 1


class Empty:
    """A class with no Python methods."""


def test_describe_python_objects():
    here = os.path.realpath(__file__)
    assert runtime.describe(wrapper) == ("def", here, "plain")
    assert runtime.describe(Lying().method) == ("def", here, "Lying.method")
    assert runtime.describe(Lying) == ("class", "elsewhere", "Lying", here, "Lying")
    assert runtime.describe(Empty)[3:] == (None, None)
    assert runtime.describe(math) == ("module", "math")
    for obj in (Calls(), functools.partial(plain, 1), 3, "s"):
        assert runtime.describe(obj) is None


def test_describe_compiled():
    kind, owner, name, typ, sig, doc = runtime.describe(np.sin)
    assert (kind, owner, name, typ) == ("compiled", "numpy", "sin", "ufunc")
    assert sig.startswith("(x, /") and doc.startswith("sin(")
    assert runtime.describe(math.sqrt)[1:4] == (
        "math",
        "sqrt",
        "builtin_function_or_method",
    )
    assert runtime.describe(np.add.reduce)[1] is None
    assert runtime.describe(dict.fromkeys)[4] == "(iterable, value=None, /)"
    assert runtime.describe(getattr)[4] is None
    no_doc = runtime.describe(np.frompyfunc(plain, 2, 1))
    assert no_doc[0] == "compiled" and isinstance(no_doc[5], str)


def test_exports():
    mod = types.ModuleType("m")
    mod.plain, mod._hidden, mod.n = plain, plain, 1

    def broken(name):
        raise RuntimeError(name)

    want = ("plain", runtime.describe(plain), probe.spec(plain))
    assert runtime.exports(mod) == [want]
    mod.__all__ = ["n", "_hidden", "gone", 7, "Lying"]
    mod.__getattr__ = broken
    mod.Lying = Lying
    assert runtime.exports(mod) == [
        ("_hidden", *want[1:]),
        ("Lying", runtime.describe(Lying), None),
    ]


def test_spec_errors(monkeypatch):
    def boom(*_):
        raise RuntimeError

    monkeypatch.setattr(probe, "spec", boom)
    assert runtime.exports(types.SimpleNamespace(__name__="m", f=plain)) == [
        ("f", runtime.describe(plain), None)
    ]


class Misnamed:
    """A class whose ``__module__`` is no name at all."""


Misnamed.__module__ = 5


def choosy(x, mode=None):
    """Summary.

    Parameters
    ----------
    x : int
    mode : {'wrap', ...}, optional
    """
    return x, mode


def test_exports_leave_out_what_cannot_cross_to_the_pool():
    assert (probe.spec(choosy).bindings[1:]) == ((("mode", "wrap"),), (("mode", ...),))
    mod = types.SimpleNamespace(__name__="m", Misnamed=Misnamed, choosy=choosy, f=plain)
    got = runtime.exports(mod)
    assert got == [
        ("choosy", runtime.describe(choosy), None),
        ("f", runtime.describe(plain), probe.spec(plain)),
    ]
    assert runtime.exported("m", got)


def test_exported_takes_only_the_shape_module_exports_answers_in():
    spec = probe.Spec((frozenset(("int",)), probe.UNKNOWN), ((), (("mode", "wrap"),)))
    records = [
        ("module", "math"),
        ("def", "/m.py", "f"),
        ("class", "m", "C", None, None),
        ("class", "m", "C", "/m.py", "C"),
        ("compiled", None, "add", "ufunc", None, ""),
        ("compiled", "numpy", "add", "ufunc", "(x)", "Add."),
    ]
    assert runtime.exported("m", [])
    assert runtime.exported("m", [("n", rec, None) for rec in records])
    assert runtime.exported("m", [("n", records[1], spec)])
    for rec in (
        None,
        (),
        ("def",),
        ("def", "/m.py", 5),
        ("def", "/m.py", "f", "extra"),
        ["def", "/m.py", "f"],
        ("module", None),
        ("other", "x"),
        (5, "x"),
        ("class", "m", "C", None),
        ("compiled", "numpy", "add", "ufunc", "(x)", None),
    ):
        assert not runtime.exported("m", [("n", rec, None)]), rec
    for bad in (
        tuple(spec),
        spec._replace(kinds=[frozenset()]),
        spec._replace(kinds=({"int"},)),
        spec._replace(kinds=(frozenset((5,)),)),
        spec._replace(bindings=[()]),
        spec._replace(bindings=([],)),
        spec._replace(bindings=(("mode",),)),
        spec._replace(bindings=(((5, True),),)),
        spec._replace(bindings=((("mode", True, 1),),)),
        spec._replace(bindings=((("mode", []),),)),
    ):
        assert not runtime.exported("m", [("n", records[1], bad)]), bad
    for out in (None, {}, (), [5], [("n", records[0])], [(5, records[0], None)]):
        assert not runtime.exported("m", out), out


@pytest.fixture(name="rt")
def fixture_rt(tmp_path, monkeypatch):
    path = write_tree(
        tmp_path / "rt",
        {
            "rtmods/__init__.py": "def ok(x):\n    return x\n",
            "rtmods/boom.py": "import os\nos._exit(3)\n",
            "rtmods/hang.py": "import threading\nthreading.Event().wait()\n",
            "rtmods/bad.py": "raise ImportError('no')\n",
            "rtmods/noisy.py": "print('noise')\nimport sys\nprint('x', file=sys.stderr)\n",
            "rtmods/hog.py": "import threading, rtmods.ballast\nthreading.Event().wait()\n",
            "rtmods/ballast.py": "held = b'\\x01' * (96 << 20)\n",
            "rtmods/ballast2.py": "held = b'\\x01' * (96 << 20)\n",
            "rtmods/plain.py": "import rtmods\n",
            "rtmods/stall.py": (
                "import sys, time\n\ndef stall(x):\n"
                "    sys.modules['rtmods.dep'] = None\n    time.sleep(60)\n"
            ),
            "rtmods/dep.py": "",
            "rtmods/victim.py": "import rtmods.dep\n\ndef twice(x):\n    return 2 * x\n",
            "rtmods/spike.py": "x = bytearray(256 << 20)\ndel x\n",
        },
    )
    monkeypatch.syspath_prepend(str(path))
    return path


def seconds_for(task):
    """Seconds to give `task`: a short wait for the module that never finishes importing,
    a generous one for the rest, whose answer the test checks."""
    return 2 if task == "rtmods.hang" else runtime.IMPORT_TIMEOUT


def test_collect_isolates_crashes_and_hangs(rt):
    mods = ["rtmods.boom", "rtmods", "rtmods.hang", "rtmods.bad", "rtmods.noisy"]
    got = runtime.collect(mods, timeout=seconds_for, progress=False)
    assert set(got) == {"rtmods", "rtmods.bad", "rtmods.noisy"}
    here = os.path.realpath(rt / "rtmods/__init__.py")
    assert got["rtmods"] == [("ok", ("def", here, "ok"), probe.spec(rt_ok))]
    assert got["rtmods.bad"] == []


def rt_ok(x):
    return x


@pytest.mark.usefixtures("rt")
def test_workers_isolate_and_reuse():
    tasks = ["rtmods", "rtmods.boom", "rtmods.noisy", "rtmods.hang", "rtmods"]
    with runtime.Workers(runtime.module_exports, 2) as pool:
        got = pool.map(tasks, seconds_for, progress=False)
        assert [g is None for g in got] == [False, True, False, True, False]
        assert pool.map(["rtmods"], seconds_for, progress=False)[0] == got[0]
        assert not pool.map([], seconds_for, progress=False)


@pytest.mark.usefixtures("rt")
def test_workers_end_a_child_past_its_memory(monkeypatch):
    # pylint: disable=protected-access
    budget = child_budget(64 << 20)
    observed = []
    measure = runtime._worker_memory

    def record(pid):
        used = measure(pid)
        observed.append(used)
        return used

    monkeypatch.setattr(runtime, "_worker_memory", record)
    with runtime.Workers(runtime.module_exports, 1, memory=budget) as pool:
        got = pool.map(["rtmods.hog", "rtmods"], PATIENCE, progress=False)
    assert got[0] is None and got[1] is not None
    assert max(observed) > budget


def child_budget(extra):
    """`extra` bytes over what an idle child that has run one task holds."""
    with runtime.Workers(runtime.module_exports, 1) as pool:
        pool.map(["rtmods"], 30, progress=False)
        return runtime.resident(pool._idle[0][0].pid) + extra  # pylint: disable=W0212


@pytest.mark.usefixtures("rt")
def test_workers_verdict_does_not_depend_on_a_childs_history():
    tasks = ["rtmods.ballast", "rtmods.ballast2", "rtmods.plain"]
    budget = child_budget(144 << 20)
    alone = {}
    for t in tasks:
        with runtime.Workers(runtime.module_exports, 1, memory=budget) as pool:
            alone[t] = pool.map([t], 30, progress=False)[0]
    assert None not in alone.values()
    for order in (tasks, tasks[::-1], tasks[1:] + tasks[:1]):
        with runtime.Workers(runtime.module_exports, 1, memory=budget) as pool:
            assert dict(zip(order, pool.map(order, 30, progress=False))) == alone


SEEN = []


def remember(task):
    """`task`'s name and the names of the tasks its child ran before it, after
    sleeping its seconds."""
    name, seconds = task
    SEEN.append(name)
    time.sleep(seconds)
    return tuple(SEEN)


def test_workers_history_does_not_depend_on_lane_speed():
    names = ["a", "b", "c", "d", "e"]
    got = []
    for slow in names[:2]:
        tasks = [(n, 0.5 if n == slow else 0.0) for n in names]
        with runtime.Workers(remember, 2) as pool:
            got.append(pool.map(tasks, 30, progress=False))
    assert got[0] == got[1]
    assert got[0][4] == ("a", "c", "e")


def test_workers_retire_a_child_whose_task_failed(rt):
    def task(module, name):
        return ((str(rt), module, name), ((),), (("int",),), 0)

    stall, victim = task("rtmods.stall", "stall"), task("rtmods.victim", "twice")
    with runtime.Workers(probe.run, 1) as pool:
        alone = pool.map([victim], 30, progress=False)[0]
    with runtime.Workers(probe.run, 1) as pool:
        got = pool.map([stall, victim], 30, progress=False)
    assert alone is not None and got == [None, alone]


@pytest.mark.usefixtures("rt")
def test_workers_raise_a_lanes_error_and_end_the_children(monkeypatch):
    with runtime.Workers(runtime.module_exports, 2) as pool:
        assert pool.map(["rtmods", "rtmods"], 30, progress=False)[0]
        children = [w[0] for w in pool._idle]  # pylint: disable=protected-access
        attempt = pool._attempt  # pylint: disable=protected-access

        def broken(worker, task, seconds):
            if task == "rtmods.noisy":
                raise KeyError("the pool's own")
            return attempt(worker, task, seconds)

        tasks = ["rtmods", "rtmods.noisy", "rtmods.plain", "rtmods.bad"]
        with monkeypatch.context() as patch:
            patch.setattr(pool, "_attempt", broken)
            with pytest.raises(KeyError, match="the pool's own"):
                pool.map(tasks, 30, progress=False)
        assert pool._idle == [None, None]  # pylint: disable=protected-access
        assert not any(child.is_alive() for child in children)
        assert pool.map(tasks, 30, progress=False)[0]


#: Seconds a child gets to do what it certainly does: a failure, not a race.
PATIENCE = 60.0


def awaited(fd):
    """The bytes readable on non-blocking `fd` within PATIENCE: b"" at its end."""
    assert select.select([fd], [], [], PATIENCE)[0], "nothing in time"
    return os.read(fd, 64)


def leaving(task):
    """Whether this child's resource tracker is one it started, outside its session.
    With a path, write there as the child leaves, after `task`'s seconds; with a
    fifo, write to it first."""
    path, seconds, fifo = task

    def leave():
        if fifo:
            os.write(os.open(fifo, os.O_WRONLY), b"leaving")
        time.sleep(seconds)
        Path(path).write_text("left", encoding="ascii")

    if path:
        multiprocessing.util.Finalize(None, leave, exitpriority=0)
    tracker = resource_tracker._resource_tracker._pid  # pylint: disable=W0212
    parent = psutil.Process(tracker).ppid()
    return parent == os.getpid() and os.getsid(tracker) != os.getsid(0) == os.getpid()


def test_an_idle_child_leaves_by_itself_with_a_tracker_of_its_own(tmp_path):
    left = tmp_path / "left"
    with runtime.Workers(leaving, 1) as pool:
        assert pool.map([(str(left), 0.0, "")], 30, progress=False) == [True]
        assert not left.exists()
    assert left.read_text(encoding="ascii") == "left"


def test_an_idle_child_that_does_not_leave_is_killed(tmp_path):
    left, fifo = tmp_path / "left", str(tmp_path / "leaving")
    os.mkfifo(fifo)
    ready = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    stop = runtime.Workers._stop  # pylint: disable=protected-access
    try:
        with runtime.Workers(leaving, 2) as pool:
            pool.map([(str(left), 600.0, fifo), ("", 0.0, "")], 30, progress=False)
            idle = list(pool._idle)  # pylint: disable=protected-access
            pool._idle[:] = [None, None]  # pylint: disable=protected-access
            for _, conn in idle:
                conn.close()
            assert awaited(ready) == b"leaving"
            stop(idle[1], PATIENCE)
            stop(idle[0], 0.05)
    finally:
        os.close(ready)
    assert not left.exists()
    assert [child.exitcode for child, _ in idle] == [-signal.SIGKILL, 0]


SLEEPER = """
import os, sys, time
if sys.argv[2] == "escapes":
    os.setsid()
os.write(os.open(sys.argv[1], os.O_WRONLY), str(os.getpid()).encode())
print("up", flush=True)
time.sleep(600)
"""


def spawning(task):
    """Start a sleeper that announces its pid on `task`'s fifo and holds it open,
    leaving this child's session if `task` says it escapes; once it is up, fail
    or exit if `task` says so."""
    fifo, how = task
    command = [sys.executable, "-c", SLEEPER, fifo, how]
    # pylint: disable-next=consider-using-with
    sleeper = subprocess.Popen(command, stdout=subprocess.PIPE)
    assert sleeper.stdout.readline() == b"up\n"
    if how == "fails":
        raise ValueError(how)
    if how == "exits":
        os._exit(0)
    return how


@pytest.mark.parametrize("how", ["fails", "returns", "escapes"])
def test_what_a_task_started_ends_with_its_child_unless_it_left_the_group(
    how, tmp_path
):
    fifo = str(tmp_path / "sleeper")
    os.mkfifo(fifo)
    held = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    try:
        with runtime.Workers(spawning, 1) as pool:
            got = pool.map([(fifo, how)], PATIENCE, progress=False)
        sleeper = int(awaited(held))
        assert got == [None if how == "fails" else how]
        if how == "escapes":
            assert os.getsid(sleeper) == sleeper
            os.kill(sleeper, signal.SIGKILL)
        assert awaited(held) == b""
    finally:
        os.close(held)


def test_starting_a_child_first_ends_what_a_dead_one_started(tmp_path):
    fifo = str(tmp_path / "sleeper")
    os.mkfifo(fifo)
    held = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    try:
        with runtime.Workers(spawning, 2) as pool:
            # pylint: disable=protected-access
            dead = pool._start()
            assert pool._attempt(dead, (fifo, "exits"), PATIENCE) == (False, None)
            int(awaited(held))
            runtime._wait_exit(dead[0].pid, PATIENCE)
            assert runtime._left(dead[0].pid)
            other = pool._start()
            assert awaited(held) == b""
            assert dead[0].exitcode == 0
            pool._stop(dead)
            pool._stop(other)
    finally:
        os.close(held)


def lingering(task):
    """Announce this child's pid on `task`'s fifo, then sleep."""
    os.write(os.open(task, os.O_WRONLY), f"{os.getpid()} ".encode())
    time.sleep(600)


def interrupted(fifo):
    """Map four tasks that never end onto two children."""
    signal.signal(signal.SIGINT, signal.default_int_handler)
    with runtime.Workers(lingering, 2) as pool:
        pool.map([fifo] * 4, 600, progress=False)


def test_an_interrupt_of_the_caller_ends_every_child(tmp_path):
    fifo = str(tmp_path / "children")
    os.mkfifo(fifo)
    held = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    try:
        with subprocess.Popen(
            [sys.executable, __file__, fifo], start_new_session=True
        ) as caller:
            children = b""
            while len(children.split()) < 2:
                children += awaited(held)
            os.killpg(caller.pid, signal.SIGINT)
            assert caller.wait(PATIENCE) == -signal.SIGINT
        assert awaited(held) == b""
    finally:
        os.close(held)
    assert not any(psutil.pid_exists(int(pid)) for pid in children.split())


def test_workers_raise_when_a_child_cannot_start(monkeypatch):
    with runtime.Workers(rt_ok, 2) as pool:
        monkeypatch.setattr(pool, "_start", lambda: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            pool.map([1, 2, 3], 30, progress=False)


@pytest.mark.usefixtures("rt")
def test_workers_judge_a_tasks_peak_not_a_sample(monkeypatch):
    if not runtime.reset_peak():
        pytest.skip("requires resettable worker peaks")
    monkeypatch.setattr(runtime, "WATCH_S", 10.0)
    budget = child_budget(144 << 20)
    with runtime.Workers(runtime.module_exports, 1, memory=budget) as pool:
        assert pool.map(["rtmods.spike", "rtmods"], 30, progress=False)[0] is None
    with runtime.Workers(runtime.module_exports, 1, memory=1 << 40) as pool:
        assert pool.map(["rtmods.spike"], 30, progress=False)[0] is not None


def test_status_keeps_the_fields_read_before_a_malformed_one(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "_HAS_PROC", True)
    monkeypatch.setattr(sys, "platform", "linux")
    (tmp_path / "7").mkdir()
    (tmp_path / "7" / "status").write_text("Name: x\nVmRSS:\t 2 kB\nVmHWM: many kB\n")
    monkeypatch.setattr(runtime, "PROC", str(tmp_path))
    assert runtime.status(7) == {"VmRSS": 2048}
    assert runtime.resident(7) == 2048 and runtime.peak(7) == 0


def test_memory_reading(tmp_path):
    held = runtime.resident(os.getpid())
    assert runtime.resident(2**22 + 1) == 0
    assert runtime.peak(os.getpid()) >= held > 0
    assert runtime.peak(2**22 + 1) == 0
    assert not runtime.reset_peak(2**22 + 1)
    once = runtime.status()
    assert once["VmHWM"] >= once["VmRSS"] > 0
    assert 0 < runtime.memory_total() <= psutil.virtual_memory().total
    (tmp_path / "max").write_text("max\n")
    (tmp_path / "cap").write_text("1048576\n")
    limit = runtime._limit_bytes  # pylint: disable=protected-access
    assert limit(tmp_path / "max") is None
    assert limit(tmp_path / "cap") == 1 << 20
    assert limit(tmp_path / "missing") is None
    assert runtime.Workers(plain, 3).memory == runtime.memory_total() // 4


def quota_files(tmp_path, v2=None, v1=None):
    """CPU_QUOTA paths under `tmp_path`, holding `v2` (cpu.max) and `v1` (quota, period)."""
    paths = tuple(str(tmp_path / name) for name in ("cpu.max", "quota_us", "period_us"))
    if v2 is not None:
        Path(paths[0]).write_text(v2, encoding="ascii")
    if v1 is not None:
        Path(paths[1]).write_text(v1[0], encoding="ascii")
        Path(paths[2]).write_text(v1[1], encoding="ascii")
    return paths


@pytest.mark.parametrize(
    "v2, v1, want",
    [
        (None, None, 6),
        ("max 100000\n", None, 6),
        ("250000 100000\n", None, 3),
        ("100000 100000\n", None, 1),
        ("900000 100000\n", None, 6),
        ("garbage\n", ("-1\n", "100000\n"), 6),
        (None, ("200000\n", "100000\n"), 2),
        (None, ("x\n", "100000\n"), 6),
    ],
)
def test_cpu_total_is_the_affinity_or_the_cgroup_quota(
    monkeypatch, tmp_path, v2, v1, want
):
    monkeypatch.setattr(os, "process_cpu_count", lambda: 6, raising=False)
    monkeypatch.setattr(runtime, "CPU_QUOTA", quota_files(tmp_path, v2, v1))
    assert runtime.cpu_total() == want


def test_cpu_total_counts_the_cpus_this_process_may_run_on(monkeypatch, tmp_path):
    assert 1 <= runtime.cpu_total() <= os.cpu_count()
    monkeypatch.setattr(runtime, "CPU_QUOTA", quota_files(tmp_path))
    monkeypatch.delattr(os, "process_cpu_count", raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0, 5}, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 72)
    assert runtime.cpu_total() == 2
    with runtime.Workers(plain, 0) as pool:
        assert pool.jobs == 2
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set())
    assert runtime.cpu_total() == 1


def test_introspect_merges_records(monkeypatch, tmp_path):
    impl, pub = tmp_path / "_impl.py", tmp_path / "pub.py"
    entries = [
        (impl, "d/_impl.py", "pkg._impl"),
        (pub, "d/pub.py", "pkg.pub"),
        (tmp_path / "pub.pyi", "d/pub.pyi", "pkg.pub"),
        (tmp_path / "x.py", "d/x.py", "pkg"),
    ]
    impl_path = os.path.realpath(impl)
    other = ("compiled", "other", "f", "ufunc", None, "")
    canned = {
        "pkg": [
            ("f", ("def", impl_path, "f")),
            ("g", ("def", impl_path, "renamed")),
            ("h", ("def", "/elsewhere.py", "h")),
            ("C", ("class", "pkg", "C", impl_path, "C")),
            ("D", ("class", "pkg._impl", "D", None, None)),
            ("E", ("class", "nowhere", "E", None, None)),
            ("sin", ("compiled", "pkg", "sin", "ufunc", "(x)", "sine")),
            ("sqrt", ("compiled", "math", "sqrt", "builtin", None, "")),
            ("g2", ("compiled", None, "g2", "builtin", None, "")),
            ("f2", other),
        ],
        "pkg.pub": [
            ("sin", ("compiled", "pkg", "sin", "ufunc", "(x)", "sine")),
            ("f", ("def", impl_path, "f")),
            ("x", ("def", os.path.realpath(pub), "x")),
        ],
    }

    spec = probe.Spec((probe.UNKNOWN,))
    canned = {
        m: [(n, r, spec if r[0] in ("def", "compiled") else None) for n, r in items]
        for m, items in canned.items()
    }

    def collect(modules, timeout, desc, progress, jobs):
        assert modules == ["pkg", "pkg.pub"] and timeout == runtime.IMPORT_TIMEOUT
        assert (desc, progress, jobs) == ("import", True, 2)
        return canned

    monkeypatch.setattr(runtime, "collect", collect)
    exports, compiled, probed = runtime.introspect(entries, jobs=2)
    assert exports == {
        ("pkg._impl", "f"): {"pkg", "pkg.pub"},
        ("pkg._impl", "C"): {"pkg"},
        ("pkg._impl", "D"): {"pkg"},
    }
    assert compiled == [
        runtime.Compiled("pkg:g2", "builtin", None, ""),
        runtime.Compiled("pkg:sin", "ufunc", "(x)", "sine"),
    ]
    assert probed == [
        runtime.Callable("pkg.pub:x", spec),
        runtime.Callable("pkg:f", spec),
        runtime.Callable("pkg:g", spec),
        runtime.Callable("pkg:g2", spec),
        runtime.Callable("pkg:sin", spec),
    ]


if __name__ == "__main__":
    interrupted(sys.argv[1])


def test_portable_worker_status(monkeypatch):
    # pylint: disable=protected-access
    monkeypatch.delattr(os, "process_cpu_count", raising=False)
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(runtime, "_quota_cpus", lambda: None)
    assert runtime.cpu_total() == os.cpu_count()
    monkeypatch.delattr(os, "waitid", raising=False)
    with subprocess.Popen([sys.executable, "-c", "pass"]) as child:
        runtime._wait_exit(child.pid, PATIENCE)
        assert runtime._left(child.pid) is True
    assert runtime._left(child.pid) is None
    monkeypatch.setattr(sys, "platform", "darwin")
    assert runtime._worker_memory(os.getpid()) > 0
    assert not runtime.status(child.pid)


def test_exit_notification_without_pidfd(monkeypatch):
    # pylint: disable=protected-access
    monkeypatch.delattr(os, "pidfd_open", raising=False)
    events = MagicMock()
    queue = events.kqueue.return_value
    with subprocess.Popen(
        [sys.executable, "-c", "input()"], stdin=subprocess.PIPE
    ) as child:
        runtime._wait_exit(child.pid, PATIENCE, events)
        queue.close.assert_called_once_with()
        events.kevent.assert_called_once_with(
            child.pid, filter=events.KQ_FILTER_PROC, fflags=events.KQ_NOTE_EXIT
        )
        assert queue.control.call_args_list == [
            call([events.kevent.return_value], 0),
            call(None, 1, PATIENCE),
        ]
        child.communicate(b"done\n")


@pytest.mark.parametrize("after", [True, None])
def test_exit_before_kqueue_registration(monkeypatch, after):
    # pylint: disable=protected-access
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delattr(os, "pidfd_open", raising=False)
    monkeypatch.setattr(os, "kill", MagicMock())
    monkeypatch.setattr(os, "killpg", MagicMock(side_effect=PermissionError))
    events = MagicMock()
    queue = events.kqueue.return_value
    queue.control.side_effect = ProcessLookupError
    wait = functools.partial(runtime._wait_exit, events=events)
    monkeypatch.setattr(runtime, "_wait_exit", wait)
    clock = MagicMock(monotonic=MagicMock(side_effect=[0, 1]))
    monkeypatch.setattr(runtime, "time", clock)
    monkeypatch.setattr(
        runtime, "_left", lambda pid: after if clock.sleep.called else False
    )
    runtime._kill(42)
    queue.close.assert_called_once_with()
    clock.sleep.assert_called_once()


def test_exit_lookup_respects_deadline(monkeypatch):
    # pylint: disable=protected-access
    monkeypatch.delattr(os, "pidfd_open", raising=False)
    events = MagicMock()
    events.kqueue.return_value.control.side_effect = ProcessLookupError
    monkeypatch.setattr(runtime, "_left", lambda pid: False)
    clock = MagicMock(monotonic=MagicMock(side_effect=[0, 1, 2]))
    monkeypatch.setattr(runtime, "time", clock)
    runtime._wait_exit(42, 2, events)
    clock.sleep.assert_called_once()


@pytest.mark.parametrize("denied", ["kill", "killpg"])
def test_group_signal_permission_requires_a_dead_leader(monkeypatch, denied):
    # pylint: disable=protected-access
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(os, "kill", MagicMock())
    monkeypatch.setattr(os, "killpg", MagicMock())
    monkeypatch.setattr(os, denied, MagicMock(side_effect=PermissionError))
    wait = MagicMock()
    monkeypatch.setattr(runtime, "_wait_exit", wait)
    monkeypatch.setattr(runtime, "_left", lambda pid: False)
    with pytest.raises(PermissionError):
        runtime._kill(42)
    monkeypatch.setattr(runtime, "_left", lambda pid: True)
    runtime._kill(42)


@pytest.mark.parametrize("after", [True, None])
def test_exit_during_group_signal(monkeypatch, after):
    # pylint: disable=protected-access
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(os, "kill", MagicMock())
    monkeypatch.setattr(os, "killpg", MagicMock(side_effect=PermissionError))
    wait = MagicMock()
    monkeypatch.setattr(runtime, "_wait_exit", wait)
    monkeypatch.setattr(runtime, "_left", MagicMock(side_effect=[False, after]))
    runtime._kill(42)
    wait.assert_called_once_with(42, runtime.LEAVE_S)


def test_import_budget_counts_only_active_workers(monkeypatch):
    monkeypatch.setattr(runtime, "memory_total", lambda: 4096)
    allocations = []

    def record(pool, modules, *_args):
        allocations.append(pool.memory)
        return [[] for _ in modules]

    monkeypatch.setattr(runtime.Workers, "map", record)
    assert runtime.collect(iter(["one"]), jobs=8) == {"one": []}
    assert runtime.collect([], jobs=8) == {}
    assert allocations == [2048]
