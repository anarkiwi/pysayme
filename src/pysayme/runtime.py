"""Public names found by importing a distribution's public modules in child
processes, so library imports cannot pollute, hang or crash the caller, and the
worker pool those children come from."""

from __future__ import annotations

import functools
import importlib
import inspect
import json
import multiprocessing
import multiprocessing.connection  # with popen_spawn_posix: not first imported by a lane
import multiprocessing.popen_spawn_posix
import os
import pickle
import resource
import secrets
import select
import signal
import struct
import sys
import tempfile
import threading
import time
import warnings
from collections import defaultdict
from contextlib import closing
from multiprocessing import resource_tracker
from pathlib import Path
from typing import NamedTuple

import psutil
from tqdm import tqdm

from . import extract, probe, trace

IMPORT_TIMEOUT = 60.0
WATCH_S = 0.05
#: Seconds a child whose pipe has closed is given to leave before it is killed.
LEAVE_S = 5.0
#: The length that goes before each message between the pool and a child.
FRAME = struct.Struct(">I")
#: Most bytes of one answer the pool reads from a child.
FRAME_MAX = 1 << 24
#: Where `status` reads and `reset_peak` writes each process's memory.
PROC = "/proc"
_HAS_PROC = os.path.isdir(PROC)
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
    signature = _signature(obj)
    doc = _first_line(getattr(obj, "__doc__", None))
    numpy = sys.modules.get("numpy")
    if type(obj).__name__ == "ufunc" and numpy and vars(numpy).get(name) is obj:
        owner = owner or "numpy"
        if signature in (None, "(*args, **kwargs)") and doc.startswith(name + "("):
            signature = doc[len(name) :].replace("[,", ",").replace("])", ")")
    return (
        "compiled",
        owner if isinstance(owner, str) else None,
        name,
        type(obj).__name__,
        signature,
        doc,
    )


#: The types of a `describe` record's fields after its kind.
_TEXT, _MAYBE = str, (str, type(None))
RECORDS = {
    "module": (_TEXT,),
    "def": (_TEXT, _TEXT),
    "class": (_TEXT, _TEXT, _MAYBE, _MAYBE),
    "compiled": (_MAYBE, _TEXT, _TEXT, _MAYBE, _TEXT),
}


def _is_record(rec):
    """Whether `rec` is a record `describe` documents."""
    if not isinstance(rec, tuple) or not rec or not isinstance(rec[0], str):
        return False
    form = RECORDS.get(rec[0], ())
    return len(rec) == 1 + len(form) and all(map(isinstance, rec[1:], form))


def _hashable(x):
    try:
        hash(x)
    except TypeError:
        return False
    return True


def _is_spec(spec):
    """Whether `spec` is a probe Spec of hashable kinds and keyword bindings."""
    return (
        isinstance(spec, probe.Spec)
        and isinstance(spec.kinds, tuple)
        and all(isinstance(k, frozenset) for k in spec.kinds)
        and all(isinstance(v, str) for k in spec.kinds for v in k)
        and isinstance(spec.bindings, tuple)
        and all(isinstance(b, tuple) for b in spec.bindings)
        and all(
            isinstance(pair, tuple) and len(pair) == 2 and isinstance(pair[0], str)
            for b in spec.bindings
            for pair in b
        )
        and _hashable(spec.bindings)
    )


def exported(_module, out):
    """Whether `out` has the shape `module_exports` answers in."""
    return isinstance(out, list) and all(
        isinstance(item, tuple)
        and len(item) == 3
        and isinstance(item[0], str)
        and _is_record(item[1])
        and (item[2] is None or _is_spec(item[2]))
        for item in out
    )


def _spec(rec, obj, module):
    """The probe Spec of an exported "def" or "compiled" object, None where it has
    none or one that cannot cross to the pool."""
    if rec[0] not in ("def", "compiled"):
        return None
    try:
        spec = probe.spec(obj, module)
        _pack(spec)
        return spec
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
        if _is_record(rec) and rec[0] == "module" and not listed:
            continue
        if _is_record(rec) and isinstance(n, str):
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
    total = psutil.virtual_memory().total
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
    elif hasattr(os, "sched_getaffinity"):
        total = len(os.sched_getaffinity(0)) or 1
    else:
        total = os.cpu_count() or 1
    quota = _quota_cpus()
    return max(1, min(total, quota) if quota else total)


def status(pid="self") -> dict:
    """``VmRSS`` and ``VmHWM`` of process `pid`, in bytes; none that cannot be read."""
    if sys.platform == "darwin" or not _HAS_PROC:
        try:
            proc = psutil.Process(None if pid == "self" else pid)
            values = {"VmRSS": proc.memory_info().rss}
            if proc.pid == os.getpid():
                high = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                values["VmHWM"] = high if sys.platform == "darwin" else high * 1024
            return values
        except psutil.Error:
            return {}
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


def _worker_memory(pid):
    """Budget against sampled RSS where the kernel exposes no peak."""
    return resident(pid) if sys.platform == "darwin" or not _HAS_PROC else peak(pid)


def reset_peak(pid="self") -> bool:
    """Start process `pid`'s `peak` again from its present resident memory; whether it
    could be."""
    if not _HAS_PROC or sys.platform == "darwin":
        return False
    try:
        with open(f"{PROC}/{pid}/clear_refs", "w", encoding="ascii") as out:
            out.write("5")
    except OSError:
        return False
    return True


def _drop_tracker():
    """Give up the resource tracker this spawned child was handed, its parent's, so
    the next it needs is one of its own (`_serve` starts it). What the child
    registers, or writes to that descriptor, then never reaches the parent's
    tracker, and is cleaned up by its own when the child is killed."""
    tracker = resource_tracker._resource_tracker  # pylint: disable=protected-access
    fd = tracker._fd  # pylint: disable=protected-access
    tracker._fd = tracker._pid = None  # pylint: disable=protected-access
    if fd is not None:
        os.close(fd)


#: Held by every start and end of a pool child, so that what `multiprocessing`
#: reaps when it starts a process is only children whose groups `_LIVE` let it kill.
_LOCK = threading.RLock()
#: The pid of each pool child started and not yet ended.
_LIVE = set()


def _left(pid):
    """Whether child `pid` has exited and is yet to be reaped; None once it has
    been reaped, when its pid names nothing of ours."""
    if not hasattr(os, "waitid") or not hasattr(os, "WNOWAIT"):
        try:
            proc = psutil.Process(pid)
            if proc.ppid() != os.getpid():
                return None
            return proc.status() == psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return None
    flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
    try:
        return os.waitid(os.P_PID, pid, flags) is not None
    except ChildProcessError:
        return None


def _wait_exit(pid, seconds, events=select):
    """Wait for exit without reaping the process group leader."""
    deadline = time.monotonic() + seconds
    try:
        if hasattr(os, "pidfd_open"):
            with _LOCK:
                if _left(pid) is not False:
                    return
                watch = os.pidfd_open(pid)
            try:
                events.select([watch], [], [], seconds)
            finally:
                os.close(watch)
        elif hasattr(events, "kqueue"):
            with closing(events.kqueue()) as queue:
                with _LOCK:
                    if _left(pid) is not False:
                        return
                    event = events.kevent(
                        pid, filter=events.KQ_FILTER_PROC, fflags=events.KQ_NOTE_EXIT
                    )
                    queue.control([event], 0)
                queue.control(None, 1, seconds)
    except ProcessLookupError:
        # kqueue can lose sight of an exiting child before it is waitable.
        delay = 0.001
        while _left(pid) is False:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(delay, remaining))
            delay = min(2 * delay, WATCH_S)


def _kill(pid):
    """SIGKILL child `pid`, which is yet to be reaped, then its process group:
    every process it started that did not leave the group. A fork cannot outrun a
    pending SIGKILL, so what the child started before it died is in the group
    when the group is signalled; a child killed before it made its group ran no
    task and has none."""
    for send in (os.kill, os.killpg):
        try:
            send(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            if sys.platform != "darwin":
                raise
            # Darwin may deny a signal while the leader is exiting.
            if _left(pid) is False:
                _wait_exit(pid, LEAVE_S)
            if _left(pid) is False:
                raise


_TAGS = {
    tuple: "t",
    set: "s",
    frozenset: "f",
    probe.Spec: "Spec",
    probe.Fingerprint: "Fingerprint",
}
_NAMED = {tag: cls for cls, tag in _TAGS.items() if len(tag) > 1}
_MAKE = {"t": tuple, "s": set, "f": frozenset, "d": dict, **_NAMED}


def _pack(x):
    """`x` as JSON values `_unpack` reads back as equal ones of the same types:
    None, bools, numbers, str, bytes, lists, tuples, sets, frozensets, dicts,
    and probe Specs and Fingerprints. Anything else is a KeyError."""
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, list):
        return [_pack(v) for v in x]
    if isinstance(x, bytes):
        return {"b": x.hex()}
    if isinstance(x, complex):
        return {"c": [x.real, x.imag]}
    if isinstance(x, dict):
        return {"d": [[_pack(k), _pack(v)] for k, v in x.items()]}
    return {_TAGS[type(x)]: [_pack(v) for v in x]}


def _unpack(x):
    """The value `_pack` made JSON `x` from. `x` may be anything JSON holds: one
    `_pack` never gives raises, and none constructs more than the types
    `_pack` names."""
    if isinstance(x, list):
        return [_unpack(v) for v in x]
    if not isinstance(x, dict):
        return x
    ((tag, body),) = x.items()
    if tag == "b":
        return bytes.fromhex(body)
    if tag == "c":
        real, imag = map(float, body)
        return complex(real, imag)
    items = [_unpack(v) for v in body]
    return _NAMED[tag](*items) if tag in _NAMED else _MAKE[tag](items)


def _frame(data):
    return FRAME.pack(len(data)) + data


def _read(fd, n):
    """The next `n` bytes of blocking `fd`, fewer where it ends first."""
    got = bytearray()
    while len(got) < n:
        chunk = os.read(fd, n - len(got))
        if not chunk:
            break
        got += chunk
    return bytes(got)


def _write(fd, data):
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def _only(fd):
    """Close every descriptor of this spawned child but `fd`, with stdio on
    ``/dev/null``: the pipes its parent watches it by, the stdin `multiprocessing`
    opened, and anything else it was handed."""
    devnull = os.open(os.devnull, os.O_RDWR)
    for std in (0, 1, 2):
        os.dup2(devnull, std)
    os.closerange(3, fd)
    os.closerange(fd + 1, os.sysconf("SC_OPEN_MAX"))
    sys.stdin = open(  # pylint: disable=consider-using-with
        0, encoding="utf-8", closefd=False
    )


def _serve(fn, home, conn):
    """Answer each (token, task) frame read from `conn` with a frame of JSON
    ``[token, packed fn(task)]``, None where `fn` raises or its result cannot be
    packed, until `conn` ends. Before the first task this child starts its own
    resource tracker and then leads a session of its own, which the tracker is
    not in: ending the session's process group ends what `fn` started and leaves
    the tracker to clean up."""
    fd = conn.fileno()
    _drop_tracker()
    _only(fd)
    resource_tracker.ensure_running()
    os.setsid()
    warnings.simplefilter("ignore")
    os.chdir(home)
    while True:
        head = _read(fd, FRAME.size)
        if len(head) < FRAME.size:
            break
        token, task = pickle.loads(_read(fd, *FRAME.unpack(head)))
        try:
            out = _pack(fn(task))
        except BaseException:  # pylint: disable=broad-exception-caught
            out = None
        _write(fd, _frame(json.dumps([token, out]).encode()))


class Workers:
    """Spawned children, isolated from the caller's output, working directory,
    descriptors and thread pools, that run `fn` on tasks. A task fails when its
    child dies, overruns its timeout, reaches more than `memory` resident bytes
    while it runs, `fn` answers None, or what the child sends is not a whole
    answer to the task that `valid(task, result)` accepts; it then yields None,
    and its child, which may hold a half done import or other broken state, is
    ended so a fresh child takes the next task. A child reused from earlier
    tasks carries their imports and state, so a task that fails in one runs
    again in a fresh child, whose verdict stands.
    An error of the pool's own, such as a child that cannot be started, fails no
    task: `map` ends the children it has running and raises it, as it does when
    the caller is interrupted (Ctrl-C reaches the caller alone: each child leads
    its own session).
    Ending a child kills its process group: the processes a task started, unless
    they left the group (``setsid``, ``setpgid``, ``start_new_session``).
    Nothing a child sends is trusted: it is read as bytes against the task's
    deadline and decoded as JSON (`_unpack`), never unpickled.
    `memory` defaults to an even share of `memory_total()` between the children
    and the caller."""

    def __init__(self, fn, jobs=1, memory=None, valid=None):
        self.fn, self.jobs = fn, max(1, jobs or cpu_total())
        self.valid = valid or (lambda task, result: True)
        self.memory = memory or memory_total() // (self.jobs + 1)
        self._ctx = multiprocessing.get_context("spawn")
        self._home = tempfile.TemporaryDirectory(  # pylint: disable=consider-using-with
            prefix="pysayme-"
        )
        self._halt = threading.Event()
        self._idle = [None] * self.jobs

    def _start(self):
        recv, send = self._ctx.Pipe()
        args = (self.fn, self._home.name, send)
        child = self._ctx.Process(target=_serve, args=args, daemon=True)
        with _LOCK:
            for pid in _LIVE:
                if _left(pid):
                    _kill(pid)
            saved = trace.swap(CHILD_ENV)
            try:
                child.start()
            finally:
                trace.restore(saved)
            _LIVE.add(child.pid)
        send.close()
        os.set_blocking(recv.fileno(), False)
        return child, recv

    @staticmethod
    def _put(conn, data, deadline):
        """Whether all of `data` was written to `conn` before `deadline`."""
        view = memoryview(data)
        while view:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([], [conn], [], left)[1]:
                return False
            try:
                view = view[os.write(conn.fileno(), view) :]
            except BlockingIOError:
                continue
        return True

    def _get(self, worker, deadline):
        """The frame `worker` sends next, or None if before it is whole `deadline`
        passes, the child's peak resident memory passes the budget, its end
        closes, the frame's length is over `FRAME_MAX`, or the pool is halted."""
        child, conn = worker
        got, want, body = bytearray(), FRAME.size, False
        while len(got) < want or not body:
            if len(got) == want:
                (want,), body = FRAME.unpack(got), True
                got.clear()
                if want > FRAME_MAX:
                    return None
                continue
            left = deadline - time.monotonic()
            if left <= 0 or self._halt.is_set():
                return None
            if select.select([conn], [], [], min(WATCH_S, left))[0]:
                try:
                    chunk = os.read(conn.fileno(), want - len(got))
                except BlockingIOError:
                    continue
                if not chunk:
                    return None
                got += chunk
            elif _worker_memory(child.pid) > self.memory:
                return None
        return bytes(got)

    def _answer(self, frame, token, task):
        """The result in `frame`, or None unless it is JSON of `token` and a
        packed result that `valid` accepts for `task`."""
        try:
            sent, out = json.loads(frame)
            out = _unpack(out)
            return out if sent == token and self.valid(task, out) else None
        except Exception:  # pylint: disable=broad-exception-caught
            return None

    def _attempt(self, worker, task, seconds):
        """`(done, result)` of `task` on `worker`: done when it answered a result
        other than None within `seconds` and its peak resident memory over the
        task stayed in budget."""
        child, conn = worker
        reset_peak(child.pid)
        token = secrets.token_hex(8)
        deadline = time.monotonic() + seconds
        try:
            if not self._put(conn, _frame(pickle.dumps((token, task))), deadline):
                return False, None
            frame = self._get(worker, deadline)
        except OSError:
            return False, None
        out = None if frame is None else self._answer(frame, token, task)
        return out is not None and _worker_memory(child.pid) <= self.memory, out

    def _run(self, worker, task, seconds):
        """`(worker or None, result)` of `task`, on `worker` if it is given and in
        budget, else on a fresh child; a failure on a reused child is run again on a
        fresh one unless the pool is halted. An error ends the child it was given
        or started."""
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
        if fresh or self._halt.is_set():
            return None, None
        return self._run(None, task, seconds)

    @staticmethod
    def _stop(worker, leave=0.0):
        """End `worker`: its pipe closed, which a child waiting for a task leaves
        on, running its finalizers, given `leave` seconds; then it and its process
        group killed, whether or not it left. The wait is on the process itself,
        which the child cannot signal early, and the child is reaped only after
        the kill, so the group's id is the child's until then."""
        child, conn = worker
        conn.close()
        if leave > 0:
            _wait_exit(child.pid, leave)
        with _LOCK:
            _LIVE.discard(child.pid)
            if _left(child.pid) is not None:
                _kill(child.pid)
        child.join()

    def map(self, tasks, timeout, desc="work", progress=True, unit="task"):
        """[result or None] of each of `tasks`; `timeout` is seconds, or a function
        of the task giving them. Lane `k` of `n` runs tasks `k, k + n, ...` in turn
        on its own child, so the tasks each child has run before a task are fixed
        by the task list, not by how fast the lanes go. An exception in the caller
        while it waits (KeyboardInterrupt) halts the lanes: each fails the task it
        is on and ends that task's child, and the idle children are ended."""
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
                    if failed or self._halt.is_set():
                        break
                    worker, out[i] = self._run(worker, tasks[i], limit(tasks[i]))
                    shown.update()
            except BaseException as e:  # pylint: disable=broad-exception-caught
                failed.append(e)
            else:
                self._idle[k] = worker

        with tqdm(
            total=len(tasks), disable=None if progress else True, **opts
        ) as shown:
            lanes = [threading.Thread(target=lane, args=(k, shown)) for k in range(n)]
            self._halt.clear()
            for t in lanes:
                t.start()
            try:
                for t in lanes:
                    t.join()
            except BaseException:
                self._halt.set()
                for t in lanes:
                    t.join()
                self._end()
                raise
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
    modules = list(modules)
    if not modules:
        return {}
    with Workers(
        module_exports, min(jobs or cpu_total(), len(modules)), valid=exported
    ) as pool:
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
