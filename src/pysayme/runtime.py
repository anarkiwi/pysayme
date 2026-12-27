"""Public names found by importing a distribution's public modules in child
processes, so library imports cannot pollute, hang or crash the caller, and the
worker pool those children come from."""

from __future__ import annotations

import functools
import importlib
import inspect
import multiprocessing
import multiprocessing.connection  # with popen_spawn_posix: not first imported by a lane
import multiprocessing.popen_spawn_posix
import os
import sys
import tempfile
import threading
import time
import warnings
from collections import defaultdict
from multiprocessing import resource_tracker
from pathlib import Path
from typing import NamedTuple

from tqdm import tqdm

from . import extract, probe, trace

IMPORT_TIMEOUT = 60.0
WATCH_S = 0.05
#: Seconds a child whose pipe has closed is given to leave before it is killed.
LEAVE_S = 5.0
#: Where `status` reads and `reset_peak` writes each process's memory.
PROC = "/proc"
#: Where `cpu_total` reads the cgroup's CPU quota: v2's ``cpu.max``, v1's quota and period.
CPU_QUOTA = (
    "/sys/fs/cgroup/cpu.max",
    "/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
    "/sys/fs/cgroup/cpu/cpu.cfs_period_us",
)
CHILD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
    "MPLBACKEND": "Agg",
}


class Compiled(NamedTuple):
    """A public callable with no Python source: a ufunc, builtin, or Cython or
    Rust function."""

    path: str
    kind: str
    signature: str | None
    doc: str


class Callable(NamedTuple):
    """A public callable that can be probed, under its shortest public path."""

    path: str
    spec: probe.Spec


def _first_line(doc):
    return doc.strip().split("\n", 1)[0].strip() if isinstance(doc, str) else ""


def _signature(obj):
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return None


def _class_code(cls):
    """(file, class qualname) from the first Python method of `cls`, for classes
    whose ``__module__`` names a re-exporting module."""
    for v in vars(cls).values():
        v = getattr(v, "__func__", getattr(v, "fget", v))
        if inspect.isfunction(v):
            owner, _, _ = v.__code__.co_qualname.rpartition(".")
            if owner:
                return os.path.realpath(v.__code__.co_filename), owner
    return None, None


def describe(obj):
    """A picklable record of an exported object: ``("def", file, qualname)``,
    ``("class", module, qualname, file, qualname)``, ``("module", name)``,
    ``("compiled", module, name, kind, signature, doc)``, or None for anything
    else."""
    if inspect.ismodule(obj):
        return "module", obj.__name__
    obj = inspect.unwrap(obj)
    if inspect.ismethod(obj):
        obj = obj.__func__
    if inspect.isfunction(obj):
        code = obj.__code__
        return "def", os.path.realpath(code.co_filename), code.co_qualname
    if inspect.isclass(obj):
        return "class", obj.__module__, obj.__qualname__, *_class_code(obj)
    if (
        not callable(obj)
        or inspect.ismodule(obj)
        or isinstance(obj, functools.partial)
        or inspect.isfunction(getattr(type(obj), "__call__", None))
    ):
        return None
    name = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", "")
    owner = getattr(obj, "__module__", None)
    return (
        "compiled",
        owner if isinstance(owner, str) else None,
        name,
        type(obj).__name__,
        _signature(obj),
        _first_line(getattr(obj, "__doc__", None)),
    )


def _spec(rec, obj, module):
    if rec[0] not in ("def", "compiled"):
        return None
    try:
        return probe.spec(obj, module)
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def exports(mod):
    """[(name, record, probe Spec or None)] of `mod`'s ``__all__``, else its public
    names. Submodules count only when ``__all__`` names them: any other binding
    of one may be left by whatever imported it before."""
    names = getattr(mod, "__all__", None)
    listed = isinstance(names, (list, tuple))
    if not listed:
        names = [n for n in vars(mod) if not n.startswith("_")]
    out = []
    for n in names:
        try:
            obj = getattr(mod, n)
            rec = describe(obj)
        except Exception:  # pylint: disable=broad-exception-caught
            continue
        if rec is not None and rec[0] == "module" and not listed:
            continue
        if rec is not None and isinstance(n, str):
            out.append((n, rec, _spec(rec, obj, mod.__name__)))
    return out


def module_exports(name):
    try:
        return exports(importlib.import_module(name))
    except BaseException:  # pylint: disable=broad-exception-caught
        return []


def _limit_bytes(path):
    try:
        text = Path(path).read_text(encoding="ascii").strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def memory_total():
    """Bytes of memory this process may use: the machine's, or its cgroup's limit
    where that is lower."""
    total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    for path in (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ):
        cap = _limit_bytes(path)
        if cap:
            total = min(total, cap)
    return total


def _quota_cpus():
    """CPUs the cgroup's quota allows, rounded up, or None where it sets none."""
    v2, v1_quota, v1_period = CPU_QUOTA
    try:
        quota, period = Path(v2).read_text(encoding="ascii").split()
    except (OSError, ValueError):
        try:
            quota = Path(v1_quota).read_text(encoding="ascii").strip()
            period = Path(v1_period).read_text(encoding="ascii").strip()
        except OSError:
            return None
    try:
        quota, period = int(quota), int(period)
    except ValueError:
        return None
    return -(-quota // period) if quota > 0 and period > 0 else None


def cpu_total():
    """CPUs this process may run on: those its affinity allows, or its cgroup's
    CPU quota where that is lower; never fewer than one."""
    if hasattr(os, "process_cpu_count"):
        total = os.process_cpu_count() or 1
    else:
        total = len(os.sched_getaffinity(0)) or 1
    quota = _quota_cpus()
    return max(1, min(total, quota) if quota else total)


def status(pid="self") -> dict:
    """``VmRSS`` and ``VmHWM`` of process `pid`, in bytes; none that cannot be read."""
    out = {}
    try:
        with open(f"{PROC}/{pid}/status", encoding="ascii") as lines:
            for line in lines:
                name, _, value = line.partition(":")
                if name in ("VmRSS", "VmHWM"):
                    out[name] = int(value.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return out


def resident(pid="self"):
    """Resident bytes of process `pid`, 0 once it has gone."""
    return status(pid).get("VmRSS", 0)


def peak(pid="self"):
    """Most resident bytes process `pid` has held since its start or its last
    `reset_peak`, 0 once it has gone."""
    return status(pid).get("VmHWM", 0)


def reset_peak(pid="self") -> bool:
    """Start process `pid`'s `peak` again from its present resident memory; whether it
    could be."""
    try:
        with open(f"{PROC}/{pid}/clear_refs", "w", encoding="ascii") as out:
            out.write("5")
    except OSError:
        return False
    return True


def _own_tracker():
    """Give up the resource tracker this spawned child was handed, its parent's: one
    of this child's own starts when it first needs one. What the child registers,
    or writes to that descriptor, then never reaches the parent's tracker, and is
    cleaned up by its own when the child is killed."""
    tracker = resource_tracker._resource_tracker  # pylint: disable=protected-access
    fd = tracker._fd  # pylint: disable=protected-access
    tracker._fd = tracker._pid = None  # pylint: disable=protected-access
    if fd is not None:
        os.close(fd)


def _serve(fn, home, conn):
    devnull = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(devnull, fd)
    _own_tracker()
    warnings.simplefilter("ignore")
    os.chdir(home)
    while True:
        try:
            task = conn.recv()
        except EOFError:
            break
        try:
            out = fn(task)
        except BaseException:  # pylint: disable=broad-exception-caught
            out = None
        conn.send(out)


class Workers:
    """Spawned children, isolated from the caller's output, working directory and
    thread pools, that run `fn` on tasks. A task fails when its child dies,
    overruns its timeout, reaches more than `memory` resident bytes while it runs,
    or `fn` answers None; it then yields None, and its child, which may hold a half
    done import or other broken state, is ended so a fresh child takes the next
    task. A child reused from earlier tasks carries their imports and state, so a
    task that fails in one runs again in a fresh child, whose verdict stands.
    An error of the pool's own, such as a child that cannot be started, fails no
    task: `map` ends the children it has running and raises it.
    `memory` defaults to an even share of `memory_total()` between the children
    and the caller."""

    def __init__(self, fn, jobs=1, memory=None):
        self.fn, self.jobs = fn, max(1, jobs or cpu_total())
        self.memory = memory or memory_total() // (self.jobs + 1)
        self._ctx = multiprocessing.get_context("spawn")
        self._home = tempfile.TemporaryDirectory(  # pylint: disable=consider-using-with
            prefix="pysayme-"
        )
        self._lock = threading.Lock()
        self._idle = [None] * self.jobs

    def _start(self):
        recv, send = self._ctx.Pipe()
        args = (self.fn, self._home.name, send)
        child = self._ctx.Process(target=_serve, args=args, daemon=True)
        with self._lock:
            saved = trace.swap(CHILD_ENV)
            try:
                child.start()
            finally:
                trace.restore(saved)
        send.close()
        return child, recv

    def _wait(self, worker, seconds):
        """True once `worker` has answered within `seconds`; False if it has not, or
        if its peak resident memory passes the budget first."""
        deadline = time.monotonic() + seconds
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            if worker[1].poll(min(WATCH_S, left)):
                return True
            if peak(worker[0].pid) > self.memory:
                return False

    def _attempt(self, worker, task, seconds):
        """`(done, result)` of `task` on `worker`: done when it answered a result
        other than None within `seconds` and its peak resident memory over the
        task stayed in budget."""
        pid = worker[0].pid
        reset_peak(pid)
        try:
            worker[1].send(task)
            if not self._wait(worker, seconds):
                return False, None
            out = worker[1].recv()
        except (EOFError, OSError):
            return False, None
        return out is not None and peak(pid) <= self.memory, out

    def _run(self, worker, task, seconds):
        """`(worker or None, result)` of `task`, on `worker` if it is given and in
        budget, else on a fresh child; a failure on a reused child is run again on a
        fresh one. An error ends the child it was given or started."""
        try:
            if worker is not None and resident(worker[0].pid) > self.memory:
                self._stop(worker)
                worker = None
            fresh = worker is None
            worker = worker or self._start()
            done, out = self._attempt(worker, task, seconds)
            if done:
                return worker, out
            self._stop(worker)
            worker = None
        except BaseException:
            if worker is not None:
                self._stop(worker)
            raise
        return (None, None) if fresh else self._run(None, task, seconds)

    @staticmethod
    def _stop(worker, leave=0.0):
        """End `worker`: its pipe closed, which a child waiting for a task leaves
        on, running its finalizers, given `leave` seconds; then killed."""
        child, conn = worker
        conn.close()
        child.join(leave)
        if child.is_alive():
            child.kill()
            child.join()

    def map(self, tasks, timeout, desc="work", progress=True, unit="task"):
        """[result or None] of each of `tasks`; `timeout` is seconds, or a function
        of the task giving them. Lane `k` of `n` runs tasks `k, k + n, ...` in turn
        on its own child, so the tasks each child has run before a task are fixed
        by the task list, not by how fast the lanes go."""
        tasks = list(tasks)
        out = [None] * len(tasks)
        limit = timeout if callable(timeout) else lambda _: timeout
        opts = {"desc": desc, "unit": unit, "leave": False, "file": sys.stderr}
        n = min(self.jobs, len(tasks))
        failed = []

        def lane(k, shown):
            worker, self._idle[k] = self._idle[k], None
            try:
                for i in range(k, len(tasks), n):
                    if failed:
                        break
                    worker, out[i] = self._run(worker, tasks[i], limit(tasks[i]))
                    shown.update()
            except BaseException as e:  # pylint: disable=broad-exception-caught
                failed.append(e)
            else:
                self._idle[k] = worker

        with tqdm(total=len(tasks), disable=not progress, **opts) as shown:
            lanes = [threading.Thread(target=lane, args=(k, shown)) for k in range(n)]
            for t in lanes:
                t.start()
            for t in lanes:
                t.join()
        if failed:
            self._end()
            raise failed[0]
        return out

    def _end(self):
        """End the idle children, which share `LEAVE_S` to leave in."""
        idle = [w for w in self._idle if w is not None]
        self._idle = [None] * self.jobs
        for _, conn in idle:
            conn.close()
        deadline = time.monotonic() + LEAVE_S
        for worker in idle:
            self._stop(worker, max(0.0, deadline - time.monotonic()))

    def close(self):
        self._end()
        self._home.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def collect(modules, timeout=IMPORT_TIMEOUT, desc="import", progress=True, jobs=1):
    """{module: [(name, record, spec)]} of each of `modules` imported in a spawned
    child; one that times out, kills its child or takes it over its memory is
    left out, where one whose import raises exports nothing."""
    with Workers(module_exports, jobs) as pool:
        got = pool.map(modules, timeout, desc, progress, "module")
    return {m: g for m, g in zip(modules, got) if g is not None}


def _rank(path, api=None):
    """Sort key of a public path: API modules (all, without `api`) first, then
    shorter."""
    outside = api is not None and path.partition(":")[0] not in api
    return int(outside), path.count("."), path


def public_modules(entries):
    """The public modules of (path, display, module) `entries`, sorted so that
    modules of one subpackage are imported by the same child in turn."""
    return sorted({m for _, _, m in entries if m and not extract.private_module(m)})


def introspect(entries, timeout=IMPORT_TIMEOUT, desc="import", progress=True, jobs=1):
    """({(module, name): exporting modules}, [Compiled], [Callable]) of a
    distribution's (path, display, module) `entries`: the public modules that bind
    each of its top-level definitions under its own name, its compiled public
    callables, and its public callables that can be probed."""
    collected = collect(public_modules(entries), timeout, desc, progress, jobs)
    return resolve(entries, collected)


def links(collected):
    """{(module, submodule)} of the modules `collected` {module: [(name, record,
    spec)]} export by name."""
    return {
        (mod, rec[1])
        for mod, items in collected.items()
        for _, rec, _ in items
        if rec[0] == "module"
    }


def resolve(entries, collected, api=None):
    """introspect()'s result from `collected` {module: [(name, record, spec)]}.
    With `api` (sources.api_modules), callables are named by an API module where
    one exports them, and probeable ones that none exports are left out."""
    files = {os.path.realpath(p): m for p, _, m in entries if str(p).endswith(".py")}
    known = {m for _, _, m in entries}
    tops = {m.split(".", 1)[0] for m in known}
    found = defaultdict(set)
    compiled, probed = {}, {}
    for mod, items in collected.items():
        for name, rec, spec in items:
            path = f"{mod}:{name}"
            if rec[0] == "module":
                continue
            if rec[0] == "compiled":
                owner = rec[1]
                if owner is None or owner.split(".", 1)[0] in tops:
                    _keep(compiled, rec[1:4], Compiled(path, *rec[3:]), api)
                    _keep(probed, rec[1:4], spec and Callable(path, spec), api)
                continue
            if rec[0] == "def":
                src, qual = files.get(rec[1]), rec[2]
                if src is not None:
                    _keep(probed, rec[1:], spec and Callable(path, spec), api)
            elif rec[3] in files:
                src, qual = files[rec[3]], rec[4]
            else:
                src, qual = (rec[1], rec[2]) if rec[1] in known else (None, None)
            if src is not None and qual == name and src != mod:
                found[src, name].add(mod)
    probed = [c for c in probed.values() if _rank(c.path, api)[0] == 0]
    return dict(found), sorted(compiled.values()), sorted(probed)


def _keep(table, ident, item, api=None):
    """Record `item` under `ident` unless one with a better path (_rank) is
    there."""
    old = table.get(ident)
    if item and (old is None or _rank(item.path, api) < _rank(old.path, api)):
        table[ident] = item
