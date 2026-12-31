"""The probes backend (docs/efficiency/memory.md): what changing a returned array
changes downstream.

``PYSAYME_PROBES=<facts>`` and ``-p pysayme.probes`` run each test in isolated children:
once to observe it and once more for each counterfactual. The array a project function
returned to a project caller is changed in place as it returns, and every value project
code returns afterwards is digested, with the test's outcome:

- **void**: the whole array filled with each of `FILLS` in turn;
- **halves**: one half of it along an axis (the first three), filled the same way;
- **round**: a ``float64`` or ``complex128`` rounded through ``float32`` or ``complex64``.

Each run is compared with the observed one, leaving out the probed function's own returns
and the functions whose digests two observed runs disagree on. A probe record says, per
test and array, whether every value returned downstream (``same``) or every non-float value
(``decisions``: indices, counts, masks, shapes) and the outcome held. Nothing is judged
here: whether an array is dead, half unread or wider than its tests need is a policy's
(`pysayme.policy`).

A fresh pytest interpreter replays the selected node on macOS and when forking
is unsafe. Only a single-threaded Linux process can use the fork shortcut.
External effects can escape the child. A failed, skipped, or inconclusive observation
or a dead child invalidates the test's probes.
Up to `PER_TEST` arrays a test (the largest first), and each array in up to `PER_FUNC`
tests, are probed.
"""

from __future__ import annotations

# pylint: disable=protected-access

import hashlib
import io
import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import batched
from operator import itemgetter
from pathlib import Path

import numpy as np
import pytest
from _pytest.runner import runtestprotocol

from . import arraylike, churn, naming, policy, probe_time, recovery, trace
from .arraylike import isa
from .arrays import arguments, returned

_REPLAY = "PYSAYME_PROBE_REPLAY"
ENV = "PYSAYME_PROBES"
BACKEND = "probes"
VOID_ONLY = ENV + "_VOID_ONLY"
JOBS = ENV + "_JOBS"
WARMUP = ENV + "_WARMUP"
#: Smallest array, in bytes, probed.
MIN_BYTES = policy.PROBES_MIN_BYTES
#: Arrays probed in one test (the largest first), and tests each array is probed in.
PER_TEST = 6
PER_FUNC = 2
#: Members of a container, and levels of fields, digested.
MEMBERS = 256
DEPTH = 3
#: The fills a region must survive to count as unread. NaN alone is not enough: it makes
#: every comparison false, so a threshold that was false anyway holds. Zero and a huge
#: finite value push a threshold each way, but any constant fails a test of a peak against
#: the median, so the last is a comb: huge every `COMB` elements, zero between.
FILLS = ("nan", "zero", "big", "comb")
COMB = 7
#: Axes whose halves are probed.
AXES = 3


def header(floor: int = MIN_BYTES, void_only=False) -> dict:
    metrics = ["void"] if void_only else ["void", "partial", "precision"]
    exact = churn.exactness(dict.fromkeys(metrics, "probed"))
    caps = {
        "per_test": PER_TEST,
        "per_func": PER_FUNC,
        "axes": 0 if void_only else AXES,
        "timeout": probe_time.TIMEOUT,
    }
    return churn.run_header(
        BACKEND, floor, caps, exact, metrics,
        fills=list(FILLS), comb=COMB,
    )  # fmt: skip


# -- digests ---------------------------------------------------------------------------------


def _array(value: np.ndarray, full, decision, depth) -> bool:
    tag = f"a{value.dtype.str}{value.shape}".encode()
    full.update(tag)
    decision.update(tag)
    if value.dtype.hasobject:
        out = False
        for one in value.reshape(-1)[:MEMBERS]:
            out |= _digest(one, full, decision, depth + 1)
        return out
    data = np.ascontiguousarray(value).view(np.uint8).reshape(-1)
    full.update(data)
    if value.dtype.kind in "fc":
        return False
    decision.update(data)
    return True


def _other(value, full, decision, depth) -> bool:
    """A tensor or another library's array: its host view's bytes, or for one on a
    device only its dtype, shape and device (its values are never copied to the host).
    """
    held = arraylike.host(value)
    if held is not None:
        return _array(held, full, decision, depth)
    tag = f"d{arraylike.dtype(value)}{arraylike.shape(value)}{arraylike.device(value)}"
    full.update(tag.encode())
    decision.update(tag.encode())
    return False


def _members(value, full, decision, depth) -> bool:
    if isa(value, (set, frozenset)):
        items = sorted(value, key=repr)
    else:
        items = list(value)
    tag = f"{type(value).__name__}{len(value)}".encode()
    full.update(tag)
    decision.update(tag)
    out = True
    for one in items[:MEMBERS]:
        out &= _digest(one, full, decision, depth + 1)
    return out or not value


# pylint: disable-next=too-many-return-statements
def _digest(value, full, decision, depth=0) -> bool:
    """Fold `value` into `full` (every byte) and `decision` (every non-float byte, and the
    dtype and shape of float arrays); whether it held a non-float leaf."""
    if isa(value, np.ndarray):
        return _array(value, full, decision, depth)
    if arraylike.is_array(value):
        return _other(value, full, decision, depth)
    if isa(value, (float, complex, np.floating, np.complexfloating)):
        full.update(repr(value).encode())
        decision.update(b"f")
        return False
    if value is None or isa(value, (bool, int, str, bytes, np.integer, np.bool_)):
        text = repr(value).encode()
        full.update(text)
        decision.update(text)
        return True
    if isa(value, (tuple, list, set, frozenset)):
        return _members(value, full, decision, depth)
    if isa(value, dict):
        tag = f"d{len(value)}".encode()
        full.update(tag)
        decision.update(tag)
        out = False
        for k, one in list(value.items())[:MEMBERS]:
            _digest(k, full, decision, depth + 1)
            out |= _digest(one, full, decision, depth + 1)
        return out
    name = type(value).__name__.encode()
    full.update(name)
    decision.update(name)
    fields = arraylike.record_fields(value)
    if fields is None:
        fields = arraylike.fields(value)
    if depth < DEPTH and fields is not None:
        out = False
        for k, one in list(fields.items())[:MEMBERS]:
            full.update(str(k).encode())
            out |= _digest(one, full, decision, depth + 1)
        return out
    return True


def digest(value) -> tuple[str, str, bool]:
    """``(full, decision, has_decision)`` of a returned value."""
    full, decision = hashlib.blake2b(digest_size=12), hashlib.blake2b(digest_size=12)
    try:
        has = _digest(value, full, decision)
    except Exception:  # pylint: disable=broad-exception-caught
        return "?", "?", False
    return full.hexdigest(), decision.hexdigest(), has


# -- perturbations ---------------------------------------------------------------------------


def _region(value: np.ndarray, where: str):
    if where == "void":
        return value
    _, axis, half = where.split(":")
    axis = int(axis)
    if axis >= value.ndim or value.shape[axis] < 2:
        return None
    mid = value.shape[axis] // 2
    cut = slice(0, mid) if half == "lo" else slice(mid, None)
    return value[(slice(None),) * axis + (cut,)]


def _comb(region: np.ndarray, peak) -> None:
    region[...] = 0
    region[np.unravel_index(np.arange(0, region.size, COMB), region.shape)] = peak


def _fill(region: np.ndarray, kind: str, fill: str) -> bool:
    if kind in "fc":
        if fill == "nan":
            region[...] = np.nan
        elif fill == "zero":
            region[...] = 0
        elif fill == "comb":
            _comb(region, 1e30)
        else:
            with np.errstate(all="ignore"):
                peak = np.nanmax(np.abs(region)) if region.size else 0.0
            region[...] = 1e6 * (float(peak) + 1.0) if np.isfinite(peak) else 1e30
    elif kind == "b":
        np.logical_not(region, out=region)
    elif kind in "iu":
        if fill == "nan":
            region += 1
        elif fill == "zero":
            region[...] = 0
        elif fill == "comb":
            _comb(region, np.iinfo(region.dtype).max // 2)
        else:
            region[...] = np.iinfo(region.dtype).max // 2
    else:
        return False
    return True


def perturb(value: np.ndarray, probe: str) -> bool:
    """Change `value` in place as `probe` says (``round``, or ``<where>@<fill>``: where is
    ``void`` or ``half:<axis>:<lo|hi>``, fill one of `FILLS`); whether it could be."""
    if not value.flags.writeable or value.dtype.hasobject or not value.size:
        return False
    if probe == "round":
        narrow = {"f8": np.float32, "c16": np.complex64}.get(value.dtype.str[1:])
        if narrow is None:
            return False
        with np.errstate(all="ignore"):
            value[...] = value.astype(narrow)
        return True
    where, _, fill = probe.partition("@")
    region = _region(value, where)
    if region is None or not region.size:
        return False
    return _fill(region, value.dtype.kind, fill or "nan")


# -- the watch -------------------------------------------------------------------------------


class Watch(trace.Tool):
    """``PY_RETURN`` of project code: every value returned is digested, the arrays returned
    to project callers are noted (the candidates), and given a `target` ``(func, index,
    probe)``, the target's returns are changed."""

    def __init__(self, target=None, min_bytes=MIN_BYTES, scratch=None):
        self.scratch = scratch
        self.outputs = {}
        self._write_names = {}
        self.site = None
        self.destination = None
        self.import_write = False
        self.target = target
        self.min_bytes = min_bytes
        self.prints: list = []
        self.candidates: dict = {}
        self.applied = 0
        self.tool = None
        self.names = naming.Names()
        self.workers = {threading.current_thread(): 0}
        self.lock = threading.Lock()
        self.skip = None

    def _temporary(self, path, site=None):
        if self.scratch is None:
            return False
        try:
            resolved = Path(os.fsdecode(path)).resolve()
            if not resolved.is_relative_to(self.scratch):
                return False
            try:
                info = resolved.stat()
            except FileNotFoundError:
                pass
            else:
                if stat.S_ISDIR(info.st_mode):  # TemporaryFile opens its directory.
                    return True
                if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
                    return False
            self.outputs[resolved] = site
            return True
        except (ValueError, OSError, RuntimeError):
            return False

    def _private_fd(self, fd, site):
        if self.scratch is None:
            return False
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
                return False
            path = Path(os.readlink(f"/proc/self/fd/{fd}"))
        except OSError:
            for path in self.outputs.copy():
                try:
                    if path.resolve() == path and os.path.samefile(path, fd):
                        return True
                except OSError:
                    continue
            return False
        if not info.st_nlink:
            return path.is_relative_to(self.scratch)
        return self._temporary(path, site)

    def _block(self, site, path):
        if self.site is None:
            self.site = site
            self.destination = os.fsdecode(path)
            frame = sys._getframe(1)
            while frame and frame.f_code is not _observe.__code__:
                if frame.f_globals.get("__name__") == "importlib._bootstrap":
                    self.import_write = True
                    break
                frame = frame.f_back
        self.skip = "file_write"
        raise PermissionError("file output during a PySayMe probe")

    def files(self):
        """Content fingerprints of temporary outputs still present at teardown."""
        digests = {}
        for path, site in self.outputs.items():
            try:
                if path.resolve() != path or not stat.S_ISREG(path.stat().st_mode):
                    self.site, self.destination = site, str(path)
                    return None
                with path.open("rb") as stream:
                    key = str(path.relative_to(self.scratch))
                    digests[key] = hashlib.file_digest(stream, "blake2b").hexdigest()
            except FileNotFoundError:
                continue
            except OSError:
                self.site, self.destination = site, str(path)
                return None
        return digests

    def _writer(self, code):
        """Guard local tests and fixtures even when excluded from return profiling."""
        path = code.co_filename
        if path not in self._write_names:
            rel = self.name(code)
            if not rel and trace.project_file(path):
                local = trace.relative(path, self.names.base)
                if not local.startswith("../"):
                    rel = local
            self._write_names[path] = rel
        return self._write_names[path]

    def audit(self, event, args):
        """Intercept Python file writes from project code in the disposable child."""
        if self.tool is None or event != "open":
            return
        path, _, flags = args
        if isinstance(path, int) or not flags & (
            os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC
        ):
            return
        frame = sys._getframe(1)
        while frame:
            if rel := self._writer(frame.f_code):
                site = f"{rel}:{frame.f_lineno}"
                if not self._temporary(path, site):
                    self._block(site, path)
                return
            frame = frame.f_back

    def name(self, code) -> str:
        """The project-relative path of `code`'s file, test code included
        (`naming.Names.scoped`)."""
        return self.names.scoped(code.co_filename)

    def returned(self, code, _offset, value):
        try:
            if self.skip:
                return None
            rel = self.name(code)
            if not rel or trace.accessor(code):
                return sys.monitoring.DISABLE
            func = f"{rel}:{code.co_qualname}"
            frame = sys._getframe(1)
            self.seen(func, frame, code, value)
        except Exception:  # pylint: disable=broad-exception-caught
            pass
        return None

    def seen(self, func, frame, code, value) -> None:
        """One return of project function `func` from `frame`."""
        applied = 0
        if self.target is not None and func == self.target[0]:
            _, index, probe = self.target
            for at, one in _hosted(value):
                if at == index and _own(frame, code, one) and perturb(one, probe):
                    applied += 1
            result = (None, None, False)
        else:
            result = digest(value)
        with self.lock:
            self.applied += applied
            worker = self.workers.setdefault(
                threading.current_thread(), len(self.workers)
            )
            self.prints.append((func, *result, worker))
            if self.target is None:
                self._note(func, frame, code, value)

    def _note(self, func, frame, code, value) -> None:
        caller = frame.f_back
        rel = self.name(caller.f_code) if caller is not None else ""
        if not rel or trace.testing(rel) or trace.testing(func.partition(":")[0]):
            return
        for at, one in _hosted(value):
            if one.nbytes < self.min_bytes or one.dtype.hasobject:
                continue
            if not _own(frame, code, one):
                continue
            got = self.candidates.setdefault(
                (func, at), {"bytes": 0, "dtype": one.dtype.str, "ndim": one.ndim,
                             "shape": one.shape, "first": len(self.prints) - 1}
            )  # fmt: skip
            if one.nbytes > got["bytes"]:
                got.update(bytes=one.nbytes, shape=one.shape, ndim=one.ndim)

    def called(self, code, _offset, function, arg):
        """Block direct writes through handles opened before the test."""
        if not (rel := self._writer(code)):
            return sys.monitoring.DISABLE
        if function is os.write:
            fd = arg
        elif isa(
            function, (types.BuiltinMethodType, types.MethodDescriptorType)
        ) and function.__name__ in ("write", "writelines"):
            stream = getattr(function, "__self__", arg)
            if not isinstance(stream, io.IOBase):
                return None
            try:
                fd = stream.fileno()
            except (OSError, ValueError):
                return None
        else:
            return None
        if isinstance(fd, int) and fd > 2:
            site = f"{rel}:{sys._getframe(1).f_lineno}"
            if not self._private_fd(fd, site):
                try:
                    destination = os.readlink(f"/proc/self/fd/{fd}")
                except OSError:
                    destination = f"fd {fd}"
                self._block(site, destination)
        return None

    def start(self) -> bool:
        events = sys.monitoring.events
        self.tool = trace.watch(
            "pysayme.probes",
            {events.PY_RETURN: self.returned, events.CALL: self.called},
        )
        return self.tool is not None


def _hosted(value) -> list:
    """`returned`, each array as its `arraylike.host` view: a CPU tensor's or another
    library's memory as an ``ndarray``. An array on a device is left out: it is never
    copied to the host to be probed."""
    out = []
    for at, one in returned(value):
        held = arraylike.host(one)
        if held is not None:
            out.append((at, held))
    return out


def _own(frame, code, value) -> bool:
    """Whether `value` is the function's own: writeable, and no argument shares its
    memory."""
    given = [arraylike.host(one) for one in arguments(frame, code)]
    given = [one for one in given if one is not None]
    return value.flags.writeable and not any(
        np.may_share_memory(value, one) for one in given
    )


# -- isolated runs ---------------------------------------------------------------------------


def _can_fork() -> bool:
    """Fork only when the OS confirms that no other thread is running."""
    if (
        sys.platform != "linux"
        or not hasattr(os, "fork")
        or threading.active_count() != 1
    ):
        return False
    try:
        return len(os.listdir("/proc/self/task")) == 1
    except OSError:
        return False


def single_threaded() -> None:
    """In a forked child: torch's intra-op work on this thread alone. The OpenMP team the
    parent started (torch's, MKL's inside it) is not in the child, and a parallel region
    there waits for it until the alarm; torch's own DataLoader workers do the same."""
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        torch.set_num_threads(1)
    except Exception:  # pylint: disable=broad-exception-caught
        pass


def _observe(item, target, min_bytes, nextitem, directory):
    scratch = directory.resolve() / "work"
    tempfile.tempdir = os.environ["TMPDIR"] = str(scratch)
    factory = getattr(item.config, "_tmp_path_factory", None)
    if factory is not None:
        factory._basetemp = scratch
    watch = Watch(target, min_bytes, scratch)
    sys.addaudithook(watch.audit)
    if not watch.start():
        raise RuntimeError("No monitoring tool available for probes")
    try:
        reports = runtestprotocol(item, log=False, nextitem=nextitem)
    finally:
        watch.stop()
    return json.dumps(
        {
            "skip": watch.skip,
            "files": watch.files(),
            "site": watch.site,
            "destination": watch.destination,
            "import_write": watch.import_write,
            "outcome": [(r.when, r.outcome) for r in reports],
            "passed": all(r.outcome == "passed" for r in reports),
            "prints": watch.prints,
            "candidates": list(watch.candidates.items()),
            "applied": watch.applied,
        }
    ).encode()


class _Inconclusive(Exception):
    """A replay could not produce a verdict."""

    def __init__(self, reason, **details):
        super().__init__(reason)
        self.details = details

    def record(self, item, **target):
        """A skipped test or array, with the first blocked write when known."""
        return {
            "kind": "probe_skip", "test": item.nodeid, "why": str(self),
            **self.details, **target,
        }  # fmt: skip


class _Died(_Inconclusive):
    """A lost replay invalidates all probes of its test."""

    def __init__(self):
        super().__init__("died")


class Replay:  # pylint: disable=too-few-public-methods
    """A fresh pytest session observing just the requested test."""

    def __init__(self, path, nodeid, target, floor):
        self.path, self.nodeid = Path(path), nodeid
        self.target, self.floor = target, floor

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_protocol(
        self, item, nextitem
    ):  # pylint: disable=unused-argument
        if item.nodeid == self.nodeid:
            self.path.write_bytes(
                _observe(item, self.target, self.floor, None, self.path.parent)
            )
        return True


def _fresh(item, target, min_bytes, directory, deadline=None):
    config = item.config
    root = config.rootpath
    output = Path(directory, "run.json")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TMPDIR"] = str(directory / "work")
    for key in (
        ENV,
        "PYTEST_ADDOPTS",
        "PYTEST_XDIST_WORKER",
        "PYTEST_XDIST_WORKER_COUNT",
    ):
        env.pop(key, None)
    env[_REPLAY] = json.dumps([str(output), item.nodeid, target, min_bytes])
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "pysayme.probes",
        "-p",
        "no:pysayme",
        "-p",
        "no:cacheprovider",
        "-o",
        "addopts=",
        "--tb=no",
        "--rootdir",
        str(root),
        str(root / item.nodeid),
    ]
    if config.inipath:
        command.extend(["-c", str(config.inipath)])
    timeout = probe_time.TIMEOUT
    if deadline is not None:
        timeout = min(timeout, max(0, deadline - time.monotonic()))
    try:
        subprocess.run(
            command,
            cwd=config.invocation_params.dir,
            env=env,
            timeout=timeout,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return output.read_bytes()
    except (OSError, subprocess.SubprocessError):
        return None


def _fork(item, target, min_bytes, directory, deadline=None):
    sys.stdout.flush()
    sys.stderr.flush()
    out, write = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the child's coverage is not collected
        code = 0
        try:
            os.close(out)
            signal.alarm(probe_time.TIMEOUT)
            single_threaded()
            sys.dont_write_bytecode = True
            os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
            with os.fdopen(write, "wb") as stream:
                stream.write(_observe(item, target, min_bytes, item, directory))
        except BaseException:  # pylint: disable=broad-exception-caught
            code = 1
        finally:
            os._exit(code)
    os.close(write)
    return probe_time.receive(out, pid, deadline)


def run(item, target=None, min_bytes=MIN_BYTES, *, fresh=False, budget=None):
    """Observe one isolated run of a test, returning None if it died."""
    execute = _fresh if fresh or not _can_fork() else _fork
    with tempfile.TemporaryDirectory() as directory:
        Path(directory, "work").mkdir()
        options = {"deadline": budget.deadline} if budget and budget.deadline else {}
        payload = execute(item, target, min_bytes, Path(directory), **options)
    if not payload and budget and budget.expired():
        raise _Inconclusive("budget")
    if not payload:
        return None
    try:
        result = json.loads(payload)
        result["candidates"] = {tuple(k): v for k, v in result["candidates"]}
    except (ValueError, KeyError, TypeError):
        return None
    if result["skip"] or result.get("files", {}) is None:
        fields = ("site", "destination")
        details = {k: result[k] for k in fields if result.get(k) is not None}
        if result.get("import_write"):
            details.update(import_write=True, warmup=os.environ.get(WARMUP) == "1")
        raise _Inconclusive(result["skip"] or "file_write", **details)
    return result


def _sequences(result, left_out, *fields):
    """Group ordered returns by thread, independent of worker completion order."""
    project = itemgetter(0, *fields)
    groups = defaultdict(list)
    for row in result["prints"]:
        if row[0] not in left_out:
            groups[row[4] if len(row) > 4 else 0].append(project(row))
    main = groups.pop(0, [])
    return [main, *sorted(groups.values(), key=lambda seq: ([p[0] for p in seq], seq))]


def unstable(one, two):
    """Functions with different values, or None if the observed control flow changed."""
    if one["outcome"] != two["outcome"]:
        return None
    left = _sequences(one, (), 1, 2)
    right = _sequences(two, (), 1, 2)
    if len(left) != len(right):
        return None
    changed = set()
    for x, y in zip(left, right):
        if [p[0] for p in x] != [p[0] for p in y]:
            return None
        changed.update(a[0] for a, b in zip(x, y) if a != b)
    return changed


def _regrouped(base, got, left_out=()):
    """Did the same worker calls get split among threads differently?"""

    def groups(result):
        workers = defaultdict(list)
        for row in result["prints"]:
            if len(row) > 4 and row[4] and row[0] not in left_out:
                workers[row[4]].append(row[0])
        return sorted(sorted(group) for group in workers.values())

    left, right = groups(base), groups(got)
    return left != right and Counter(
        name for group in left for name in group
    ) == Counter(name for group in right for name in group)


def compare(base, got, func, left_out) -> tuple[bool, bool] | None:
    """Full and decision agreement, or None when worker scheduling obscures it."""
    if got is None:
        return False, False
    if base.get("files", {}) is None or got.get("files", {}) is None:
        raise _Inconclusive("file_write")
    if base["outcome"] != got["outcome"] or base.get("files", {}) != got.get(
        "files", {}
    ):
        return False, False
    left = left_out | {func}
    if _regrouped(base, got):
        return None
    result = tuple(
        _sequences(base, left, field) == _sequences(got, left, field)
        for field in (1, 2)
    )
    return None if not all(result) and _regrouped(base, got, left) else result


def _not_passed(outcome) -> str:
    """``failed`` if any phase of a run failed, else ``skipped``."""
    return "failed" if any(how == "failed" for _, how in outcome) else "skipped"


class Prober:
    """The probes of a process's tests, as records."""

    def __init__(
        self,
        min_bytes=MIN_BYTES,
        per_test=PER_TEST,
        per_func=PER_FUNC,
        *,
        void_only=False,
        jobs=1,
        budget=None,
        fresh=False,
    ):
        self.void_only = void_only
        self.min_bytes = min_bytes
        self.per_test, self.per_func = per_test, per_func
        self.counts: dict = defaultdict(int)
        self.rows: list = []
        self.jobs = jobs
        self.budget = probe_time.Budget(budget)
        self.run = partial(run, fresh=fresh or jobs > 1, budget=self.budget)

    def _run(self, item, target=None):
        if self.budget.expired():
            raise _Inconclusive("budget")
        result = self.run(item, target, self.min_bytes)
        if result is None:
            raise _Died()
        return result

    def _variant(self, item, base, left_out, target):
        for _ in range(2):
            got = self._run(item, target)
            if not got["applied"]:
                return None
            same = compare(base, got, target[0], left_out)
            if same is not None:
                full, decisions = same
                return decisions if target[2] == "round" else full
        raise _Inconclusive("unstable")

    @staticmethod
    def _batch(function, targets, jobs):
        """Return results in input order. A lost replay invalidates the entire test."""
        if jobs == 1 or len(targets) < 2:
            return list(map(function, targets))
        with ThreadPoolExecutor(max_workers=min(jobs, len(targets))) as pool:
            pending = [pool.submit(function, change) for change in targets]
        for future in pending:
            if isinstance(future.exception(), _Died):
                future.result()
        return [future.result() for future in pending]

    def _unread(self, item, target, where, base, left_out):
        """Parallelize whole-array fills, then independent halves with serial fills."""
        fills = FILLS[:1] if base["candidates"][target]["dtype"][1:] == "b1" else FILLS
        variant = partial(self._variant, item, base, left_out)
        jobs = min(self.jobs, len(fills)) if where == "void" else 1
        for batch in batched(fills, jobs):
            targets = [(*target, f"{where}@{fill}") for fill in batch]
            for same in self._batch(variant, targets, jobs):
                if not same:
                    return same
        return True

    def probe(self, item) -> None:
        """Probe `item`: one record per array probed, or one that says why none was."""
        self.budget.begin()
        try:
            self._probe(item)
        except _Inconclusive as exc:
            self.rows.append(exc.record(item))
        finally:
            self.budget.finish()

    def _baseline(self, item, base):
        for _ in range(2):
            again = self._run(item)
            if (
                base.get("files", {}) is None
                or base.get("files", {}) != again.get("files", {})
                or base["outcome"] != again["outcome"]
            ):
                break
            if not _regrouped(base, again):
                changed = unstable(base, again)
                if changed is not None:
                    return changed
                break
        raise _Inconclusive("unstable")

    def _probe(self, item):
        base = self._run(item)
        if not base["passed"]:
            why = _not_passed(base["outcome"])
            self.rows.append({"kind": "probe_skip", "test": item.nodeid, "why": why})
            return
        chosen = sorted(
            (
                (k, v)
                for k, v in base["candidates"].items()
                if self.counts[k] < self.per_func
            ),
            key=lambda kv: (-kv[1]["bytes"], churn.output_item(kv)),
        )[: self.per_test]
        if not chosen:
            return
        cumulative = self.budget.estimate(
            item, chosen, self.jobs, self.void_only, len(FILLS), AXES
        )
        left_out = self._baseline(item, base)
        started = time.monotonic()
        rows = []
        completed = []
        for key, got in chosen:
            func, at = key
            try:
                rows.append(self._array(item, base, left_out, func, at, got))
                completed.append(key)
            except _Died:
                raise
            except _Inconclusive as exc:
                rows.append(exc.record(item, func=func, index=at))
            self.budget.progress(item, cumulative, started, len(rows))
        self.rows.extend(rows)
        for key in completed:
            self.counts[key] += 1

    def _array(self, item, base, left_out, func, at, got) -> dict:
        after = [
            p
            for p in base["prints"][got["first"] + 1 :]
            if p[0] not in left_out | {func}
        ]
        record = {
            "kind": "probe", "test": item.nodeid, "func": func, "index": at,
            "bytes": got["bytes"], "dtype": got["dtype"], "shape": list(got["shape"]),
            "downstream": len(after), "decisions": sum(1 for p in after if p[3]),
            "unstable": sorted(left_out), "applied": True, "void": None, "halves": {},
            "round": None,
        }  # fmt: skip
        void = self._unread(item, (func, at), "void", base, left_out)
        if void is None:
            record["applied"] = False
            return record
        record["void"] = void
        if void or self.void_only:
            return record

        def region(name):
            if name == "round":
                return self._variant(item, base, left_out, (func, at, name))
            return self._unread(item, (func, at), f"half:{name}", base, left_out)

        names = [
            f"{axis}:{half}"
            for axis in range(min(got["ndim"], AXES))
            for half in ("lo", "hi")
        ]
        if got["dtype"][1:] in ("f8", "c16"):
            names.append("round")
        for name, same in zip(names, self._batch(region, names, self.jobs)):
            if name == "round":
                record["round"] = same
            elif same is not None:
                record["halves"][name] = same
        return record

    def records(self) -> list[dict]:
        return [header(self.min_bytes, self.void_only), *self.rows]


# -- the plugin ------------------------------------------------------------------------------


class Plugin:
    """Run guarded probes before or after the ordinary test."""

    def __init__(self, path, min_bytes=MIN_BYTES):
        self.path = path
        self.journal = recovery.Journal()
        self.warmup = os.environ.get(WARMUP) == "1"
        self.prober = Prober(
            min_bytes,
            fresh=self.warmup,
            void_only=os.environ.get(VOID_ONLY) == "1",
            jobs=int(os.environ.get(JOBS, "1")),
            budget=float(os.environ.get(probe_time.BUDGET, "0")) or None,
        )
        self.count = 0

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_protocol(
        self, item, nextitem
    ):  # pylint: disable=unused-argument
        self.count += 1
        self.journal.begin(item.nodeid)
        if not self.warmup:
            self.prober.probe(item)
        yield
        if self.warmup:
            self.prober.probe(item)
        self.journal.complete(self.prober)

    @pytest.hookimpl(optionalhook=True)
    def pytest_handlecrashitem(self, crashitem):
        """Preserve worker loss even when another xdist worker writes valid facts."""
        self.prober.rows.append(
            {"kind": "probe_skip", "test": crashitem, "why": "died"}
        )

    def pytest_sessionfinish(self, session):  # pylint: disable=unused-argument
        if self.count or self.prober.rows:
            self.journal.publish(self.path, self.prober.records())


def pytest_configure(config):
    replay = os.environ.pop(_REPLAY, None)
    if replay:
        config.pluginmanager.register(Replay(*json.loads(replay)), "pysayme-replay")
    else:
        churn.configure(config, ENV, MIN_BYTES, Plugin, "pysayme-probes")
