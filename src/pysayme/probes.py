"""The probes backend (docs/efficiency/memory.md): what changing a returned array
changes downstream.

``PYSAYME_PROBES=<facts>`` and ``-p pysayme.probes`` run each test first in forked children:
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

The children are forked after collection and after the test's session and module fixtures
are set up. External effects can escape the child. A test is probed
only when its observed run passed (a ``probe_skip`` says ``failed`` or ``skipped``
otherwise). Forking while other threads run can deadlock the child (a thread pool's lock,
held by a thread the child does not have): a test is not probed, and ``probe_skip`` says
``threads``, when the process runs threads it did not run before the first test, Python's
(`threading`) or native ones (``/proc/self/task``), such as torch's or OpenMP's pools.
Up to `PER_TEST` arrays a test (the largest first), and each array in up to `PER_FUNC`
tests, are probed.
"""

from __future__ import annotations

# pylint: disable=protected-access

import hashlib
import os
import pickle
import select
import signal
import sys
import threading
import time
from collections import defaultdict

import numpy as np
import pytest
from _pytest.runner import runtestprotocol

from . import arraylike, churn, naming, policy, trace
from .arraylike import isa
from .arrays import returned

_THREAD_START = threading.Thread.start.__code__
ENV = "PYSAYME_PROBES"
BACKEND = "probes"
#: Smallest array, in bytes, probed.
MIN_BYTES = policy.PROBES_MIN_BYTES
#: Arrays probed in one test (the largest first), and tests each array is probed in.
PER_TEST = 6
PER_FUNC = 2
#: Seconds a forked run may take.
TIMEOUT = 120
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
EXACTNESS = churn.exactness(
    {
        "void": "probed",  # every fill, in each test probed
        "partial": "probed",
        "precision": "probed",  # rounded once, in each test probed
    }
)


def header(floor: int = MIN_BYTES) -> dict:
    caps = {
        "per_test": PER_TEST,
        "per_func": PER_FUNC,
        "axes": AXES,
        "timeout": TIMEOUT,
    }
    return churn.run_header(
        BACKEND, floor, caps, EXACTNESS, ["void", "partial", "precision"],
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

    def __init__(self, target=None, min_bytes=MIN_BYTES):
        self.target = target
        self.min_bytes = min_bytes
        self.prints: list = []
        self.candidates: dict = {}
        self.applied = 0
        self.tool = None
        self.names = naming.Names()
        self.owner = threading.get_ident()
        self.skip = None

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
            if self.name(frame.f_code):
                self.skip = "file_write"
                raise PermissionError("file output during a PySayMe probe")
            frame = frame.f_back

    def name(self, code) -> str:
        """The project-relative path of `code`'s file, test code included
        (`naming.Names.scoped`)."""
        return self.names.scoped(code.co_filename)

    def returned(self, code, _offset, value):
        try:
            if threading.get_ident() != self.owner or code is _THREAD_START:
                self.skip = "threaded"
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
        if self.target is not None and func == self.target[0]:
            _, index, probe = self.target
            for at, one in _hosted(value):
                if at == index and _own(frame, code, one) and perturb(one, probe):
                    self.applied += 1
        self.prints.append((func, *digest(value)))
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

    def start(self) -> bool:
        events = sys.monitoring.events
        self.tool = trace.watch("pysayme.probes", {events.PY_RETURN: self.returned})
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
    f_locals = frame.f_locals
    given = [arraylike.host(f_locals.get(n)) for n in naming.parameters(code)]
    given = [one for one in given if one is not None]
    return value.flags.writeable and not any(
        np.may_share_memory(value, one) for one in given
    )


# -- forked runs -----------------------------------------------------------------------------

_TASKS = "/proc/self/task"


def threads() -> tuple[int | None, dict]:
    """The native threads of this process (None where ``/proc`` cannot say), and its
    Python threads alive: ``ident -> name``."""
    try:
        native = len(os.listdir(_TASKS))
    except OSError:
        native = None
    return native, {t.ident: t.name for t in threading.enumerate()}


class Threads:  # pylint: disable=too-few-public-methods
    """The threads a process ran before its first test, and those it runs since: forking
    with the latter running is not safe."""

    def __init__(self):
        self.native, self.python = threads()

    def since(self) -> dict | None:
        """``{"native": n, "python": [names]}`` of the threads started since, None if
        none was."""
        native, python = threads()
        more = 0
        if native is not None and self.native is not None:
            more = max(native - self.native, 0)
        names = sorted(
            name for ident, name in python.items() if ident not in self.python
        )
        if not more and not names:
            return None
        return {"native": more, "python": names}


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


def _child(item, target, min_bytes, write) -> None:
    signal.alarm(TIMEOUT)
    single_threaded()
    watch = Watch(target, min_bytes)
    sys.addaudithook(watch.audit)
    watch.start()
    try:
        reports = runtestprotocol(item, log=False, nextitem=item)
    finally:
        watch.stop()
    payload = pickle.dumps(
        {
            "skip": watch.skip,
            "outcome": tuple((r.when, r.outcome) for r in reports),
            "passed": all(r.outcome == "passed" for r in reports),
            "prints": watch.prints,
            "candidates": watch.candidates,
            "applied": watch.applied,
        }
    )
    view = memoryview(payload)
    while view:
        view = view[os.write(write, view) :]


class _Inconclusive(Exception):
    """One run invalidates the test's entire set of counterfactuals."""


def run(item, target=None, min_bytes=MIN_BYTES):
    """The forked run of `item`, observed or with `target` changed; None if it died."""
    _require_fork()
    sys.stdout.flush()
    sys.stderr.flush()
    out, write = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the child's coverage is not collected
        code = 0
        try:
            os.close(out)
            _child(item, target, min_bytes, write)
        except BaseException:  # pylint: disable=broad-exception-caught
            code = 1
        finally:
            os._exit(code)
    os.close(write)
    chunks, deadline = [], time.monotonic() + TIMEOUT + 5
    while True:
        ready, _, _ = select.select(
            [out], [], [], max(0.0, deadline - time.monotonic())
        )
        if not ready:
            os.kill(pid, signal.SIGKILL)
            break
        chunk = os.read(out, 1 << 20)
        if not chunk:
            break
        chunks.append(chunk)
    os.close(out)
    os.waitpid(pid, 0)
    try:
        result = pickle.loads(b"".join(chunks))
    except Exception:  # pylint: disable=broad-exception-caught
        return None
    if result["skip"]:
        raise _Inconclusive(result["skip"])
    return result


def unstable(one, two):
    """The functions whose digests differ between two observed runs; None if their
    sequences of returns differ."""
    if [p[0] for p in one["prints"]] != [p[0] for p in two["prints"]]:
        return None
    return {a[0] for a, b in zip(one["prints"], two["prints"]) if a[1:3] != b[1:3]}


def compare(base, got, func, left_out) -> tuple[bool, bool]:
    """``(every value the same, every non-float value the same)`` of a changed run
    against the observed one, leaving out `func`'s own returns and `left_out`; both
    False if the outcome or the sequence of returns changed."""
    if got is None or base["outcome"] != got["outcome"]:
        return False, False
    left = left_out | {func}
    one = [p for p in base["prints"] if p[0] not in left]
    two = [p for p in got["prints"] if p[0] not in left]
    if [p[0] for p in one] != [p[0] for p in two]:
        return False, False
    return (
        all(a[1] == b[1] for a, b in zip(one, two)),
        all(a[2] == b[2] for a, b in zip(one, two)),
    )


def _not_passed(outcome) -> str:
    """``failed`` if any phase of a run failed, else ``skipped``."""
    return "failed" if any(how == "failed" for _, how in outcome) else "skipped"


class Prober:
    """The probes of a process's tests, as records."""

    def __init__(self, min_bytes=MIN_BYTES, per_test=PER_TEST, per_func=PER_FUNC):
        self.min_bytes = min_bytes
        self.per_test, self.per_func = per_test, per_func
        self.counts: dict = defaultdict(int)
        self.rows: list = []
        self.run = run
        self.threads: Threads | None = None

    def _unread(self, item, target, where, base, left_out):
        """Whether every fill of `where` in the target's returns left the run as observed
        (the fills after the first only while it holds); None if none could be applied.
        """
        func, at = target
        for fill in FILLS:
            got = self.run(item, (func, at, f"{where}@{fill}"), self.min_bytes)
            if got is None or not got["applied"]:
                return None
            if not compare(base, got, func, left_out)[0]:
                return False
        return True

    def probe(self, item) -> None:
        """Probe `item`: one record per array probed, or one that says why none was."""
        if self.threads is None:
            self.threads = Threads()
        running = self.threads.since()
        if running is not None:
            self.rows.append(
                {"kind": "probe_skip", "test": item.nodeid, "why": "threads",
                 "threads": running}
            )  # fmt: skip
            return
        try:
            self._probe(item)
        except _Inconclusive as exc:
            self.rows.append(
                {"kind": "probe_skip", "test": item.nodeid, "why": str(exc)}
            )

    def _probe(self, item):
        base = self.run(item, None, self.min_bytes)
        if base is None or not base["passed"]:
            why = "died" if base is None else _not_passed(base["outcome"])
            self.rows.append({"kind": "probe_skip", "test": item.nodeid, "why": why})
            return
        chosen = sorted(
            (
                (k, v)
                for k, v in base["candidates"].items()
                if self.counts[k] < self.per_func
            ),
            key=lambda kv: (-kv[1]["bytes"], kv[0]),
        )[: self.per_test]
        if not chosen:
            return
        again = self.run(item, None, self.min_bytes)
        left_out = None if again is None else unstable(base, again)
        if left_out is None:
            self.rows.append(
                {"kind": "probe_skip", "test": item.nodeid, "why": "unstable"}
            )
            return
        rows = [
            self._array(item, base, left_out, func, at, got)
            for (func, at), got in chosen
        ]
        self.rows.extend(rows)
        for key, _ in chosen:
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
        if void:
            return record
        for axis in range(min(got["ndim"], AXES)):
            for half in ("lo", "hi"):
                name = f"{axis}:{half}"
                one = self._unread(item, (func, at), f"half:{name}", base, left_out)
                if one is not None:
                    record["halves"][name] = one
        if got["dtype"][1:] in ("f8", "c16"):
            rounded = self.run(item, (func, at, "round"), self.min_bytes)
            if rounded is not None and rounded["applied"]:
                record["round"] = compare(base, rounded, func, left_out)[1]
        return record

    def records(self) -> list[dict]:
        return [header(self.min_bytes), *self.rows]


# -- the plugin ------------------------------------------------------------------------------


class Plugin:
    """Probes each test before it runs as usual; the facts appended to `path` at the
    session's end."""

    def __init__(self, path, min_bytes=MIN_BYTES):
        self.path = path
        self.prober = Prober(min_bytes)
        self.count = 0

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_protocol(
        self, item, nextitem
    ):  # pylint: disable=unused-argument
        self.count += 1
        self.prober.probe(item)

    def pytest_sessionfinish(self, session):  # pylint: disable=unused-argument
        if self.count:  # not an xdist controller: its workers ran the tests
            churn.append(self.path, self.prober.records())


def _require_fork():
    if sys.platform == "darwin":
        raise pytest.UsageError(
            "pysayme probes cannot safely fork on macOS. Use --backend arrays."
        )
    if not hasattr(os, "fork"):
        raise pytest.UsageError("pysayme churn collect --backend probes needs os.fork")


def pytest_configure(config):
    if os.environ.get(ENV):
        _require_fork()
    churn.configure(config, ENV, MIN_BYTES, Plugin, "pysayme-probes")
