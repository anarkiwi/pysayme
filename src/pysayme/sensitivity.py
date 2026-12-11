"""Counterfactual sensitivity: what an array a project function returns changes downstream.

A linter reads the code; this changes a value and watches what happens. Each test is run
in forked children, once to observe it and once more for each counterfactual: the array a
project function returned to a project caller is perturbed in place as it returns (filled
with NaN, or one half of it along an axis, or rounded through ``float32``), and every value
project code returns afterwards is digested, with the test's outcome. Compared with the
observed run:

- nothing downstream changed, and the test's outcome neither: the array is **void**, its
  computation dead in that test (``void:``);
- nothing changed when one half along an axis was filled: that half is never read, so it
  need not be computed or held (``partial:``);
- rounded through ``float32``, every non-float value downstream (each index, count, mask,
  shape, decision) and the outcome held: the tests demand no more than ``float32`` there
  (``precision:``), which a dtype check on the values alone (``narrow:``) cannot say.

The children are forked from the worker after collection and after the test's session and
module fixtures are set up, so nothing a probe does reaches the parent or another probe.
A test is probed only when it passed when observed, and only through the digests that two
observed runs agree on.
"""

from __future__ import annotations

# pylint: disable=protected-access,too-many-branches,too-many-return-statements

import hashlib
import json
import os
import pickle
import select
import signal
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
from _pytest.runner import runtestprotocol

from . import trace

ENV = "PYSAYME_SENSITIVITY"
VOID = "void:"
PARTIAL = "partial:"
PRECISION = "precision:"
KEYS = (VOID, PARTIAL, PRECISION)
#: Smallest array, in bytes, probed.
MIN_BYTES = 1 << 16
#: Arrays probed in one test (the largest first), and tests each array is probed in.
PER_TEST = 6
PER_FUNC = 2
#: Seconds a forked run may take.
TIMEOUT = 120
#: Members of a container, and levels of attributes, digested.
MEMBERS = 256
DEPTH = 3
_TOOL_IDS = (4, 3, 2, 5)
_TESTING = ("tests", "test", "testing")


def _testing(rel: str) -> bool:
    parts = Path(rel).parts
    name = parts[-1] if parts else ""
    return (
        any(p in _TESTING for p in parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


# -- digests ---------------------------------------------------------------------------------


def _digest(value, full, decision, depth=0) -> bool:
    """Fold `value` into `full` (every byte) and `decision` (every non-float byte, and the
    dtype and shape of float arrays); whether it held a non-float leaf."""
    if isinstance(value, np.ndarray):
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
    if isinstance(value, (float, complex, np.floating, np.complexfloating)):
        full.update(repr(value).encode())
        decision.update(b"f")
        return False
    if value is None or isinstance(
        value, (bool, int, str, bytes, np.integer, np.bool_)
    ):
        text = repr(value).encode()
        full.update(text)
        decision.update(text)
        return True
    if isinstance(value, (tuple, list, set, frozenset)):
        items = (
            value
            if not isinstance(value, (set, frozenset))
            else sorted(value, key=repr)
        )
        tag = f"{type(value).__name__}{len(value)}".encode()
        full.update(tag)
        decision.update(tag)
        out = True
        for one in list(items)[:MEMBERS]:
            out &= _digest(one, full, decision, depth + 1)
        return out or not value
    if isinstance(value, dict):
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
    if depth < DEPTH:
        fields = getattr(value, "__dict__", None)
        if isinstance(fields, dict) and not isinstance(value, type):
            out = False
            for k, one in list(fields.items())[:MEMBERS]:
                full.update(str(k).encode())
                out |= _digest(one, full, decision, depth + 1)
            return out
    return True


def digest(value) -> tuple[str, str, bool]:
    """`(full, decision, has_decision)` of a returned value."""
    full, decision = hashlib.blake2b(digest_size=12), hashlib.blake2b(digest_size=12)
    try:
        has = _digest(value, full, decision)
    except Exception:  # pylint: disable=broad-exception-caught
        return "?", "?", False
    return full.hexdigest(), decision.hexdigest(), has


# -- perturbations ---------------------------------------------------------------------------


#: The fills a region must survive to be unread. NaN alone is not enough: it makes every
#: comparison false, so a threshold that was false anyway holds. Zero and a huge finite
#: value push a threshold each way, but any constant fails a test of a peak against the
#: median (a detector), so the last is a comb: huge every `COMB` elements, zero between.
FILLS = ("nan", "zero", "big", "comb")
COMB = 7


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
    """Change `value` in place as `probe` says (``round``, or ``<where>@<fill>``, where is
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


class _Watch:
    """A ``sys.monitoring`` tool on ``PY_RETURN`` of project code: it digests every value
    returned, notes the arrays returned to project callers (the candidates), and, given a
    `target` ``(func, index, probe)``, perturbs the target's returns."""

    def __init__(self, target=None, min_bytes=MIN_BYTES):
        self.target = target
        self.min_bytes = min_bytes
        self.prints: list = []
        self.candidates: dict = {}
        self.applied = 0
        self.tool = None
        self.files: dict = {}
        self.base = trace.settings()["base"]

    def _name(self, code):
        rel = self.files.get(code.co_filename)
        if rel is None:
            rel = (
                trace._relative(code.co_filename, self.base)
                if trace._project(code.co_filename)
                else ""
            )
            self.files[code.co_filename] = rel
        return rel

    def _returned(self, code, _offset, value):
        try:
            rel = self._name(code)
            if not rel:
                return sys.monitoring.DISABLE
            func = f"{rel}:{code.co_qualname}"
            frame = sys._getframe(1)
            if self.target is not None and func == self.target[0]:
                self._perturb(frame, code, value)
            full, decision, has = digest(value)
            self.prints.append((func, full, decision, has))
            if self.target is None:
                self._note(func, frame, code, value)
        except Exception:  # pylint: disable=broad-exception-caught
            pass
        return None

    def _held(self, value):
        if isinstance(value, np.ndarray):
            return [(-1, value)]
        if type(value) is tuple:  # pylint: disable=unidiomatic-typecheck
            return [
                (i, one) for i, one in enumerate(value) if isinstance(one, np.ndarray)
            ]
        return []

    @staticmethod
    def _arguments(frame, code):
        names = code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
        f_locals = frame.f_locals
        return [f_locals[n] for n in names if isinstance(f_locals.get(n), np.ndarray)]

    def _own(self, frame, code, value):
        """Whether `value` is the function's own: no argument shares its memory."""
        return value.flags.writeable and not any(
            np.may_share_memory(value, one) for one in self._arguments(frame, code)
        )

    def _perturb(self, frame, code, value):
        _, index, probe = self.target
        for at, one in self._held(value):
            if at == index and self._own(frame, code, one) and perturb(one, probe):
                self.applied += 1

    def _note(self, func, frame, code, value):
        caller = frame.f_back
        if caller is None:
            return
        rel = self._name(caller.f_code)
        if not rel or _testing(rel) or _testing(func.partition(":")[0]):
            return
        for at, one in self._held(value):
            if one.nbytes < self.min_bytes or one.dtype.hasobject:
                continue
            if not self._own(frame, code, one):
                continue
            got = self.candidates.setdefault(
                (func, at), {"bytes": 0, "dtype": one.dtype.str, "ndim": one.ndim,
                             "shape": one.shape, "first": len(self.prints) - 1}
            )  # fmt: skip
            if one.nbytes > got["bytes"]:
                got.update(bytes=one.nbytes, shape=one.shape, ndim=one.ndim)

    def start(self):
        monitoring = sys.monitoring
        for tool in _TOOL_IDS:
            try:
                monitoring.use_tool_id(tool, "pysayme.sensitivity")
            except ValueError:
                continue
            monitoring.register_callback(
                tool, monitoring.events.PY_RETURN, self._returned
            )
            monitoring.set_events(tool, monitoring.events.PY_RETURN)
            monitoring.restart_events()
            self.tool = tool
            return True
        return False

    def stop(self):
        if self.tool is None:
            return
        monitoring = sys.monitoring
        monitoring.set_events(self.tool, 0)
        monitoring.register_callback(self.tool, monitoring.events.PY_RETURN, None)
        monitoring.free_tool_id(self.tool)
        self.tool = None


# -- forked runs -----------------------------------------------------------------------------


def _child(item, target, min_bytes, write):

    signal.alarm(TIMEOUT)
    watch = _Watch(target, min_bytes)
    watch.start()
    try:
        reports = runtestprotocol(item, log=False, nextitem=item)
    finally:
        watch.stop()
    outcome = tuple((r.when, r.outcome) for r in reports)
    payload = pickle.dumps(
        {
            "outcome": outcome,
            "passed": all(r.outcome == "passed" for r in reports),
            "prints": watch.prints,
            "candidates": watch.candidates,
            "applied": watch.applied,
        }
    )
    view = memoryview(payload)
    while view:
        view = view[os.write(write, view) :]


def run(item, target=None, min_bytes=MIN_BYTES):
    """The forked run of `item`, observed or with `target` perturbed; None if it died."""
    sys.stdout.flush()
    sys.stderr.flush()
    out, write = os.pipe()
    pid = os.fork()
    if pid == 0:
        code = 0
        try:
            os.close(out)
            _child(item, target, min_bytes, write)
        except BaseException:  # pylint: disable=broad-exception-caught
            code = 1
        finally:
            os._exit(code)  # pylint: disable=protected-access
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
        return pickle.loads(b"".join(chunks))
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def _unstable(one, two):
    """Functions whose digests differ between two observed runs; None if their sequences
    of returns differ."""
    if [p[0] for p in one["prints"]] != [p[0] for p in two["prints"]]:
        return None
    return {a[0] for a, b in zip(one["prints"], two["prints"]) if a[1:3] != b[1:3]}


def compare(base, got, func, unstable):
    """`(all_same, decisions_same)` of a perturbed run against the observed one, leaving
    out the target's own returns and the unstable functions."""
    if got is None or base["outcome"] != got["outcome"]:
        return False, False
    left = unstable | {func}
    one = [p for p in base["prints"] if p[0] not in left]
    two = [p for p in got["prints"] if p[0] not in left]
    if [p[0] for p in one] != [p[0] for p in two]:
        return False, False
    return (
        all(a[1] == b[1] for a, b in zip(one, two)),
        all(a[2] == b[2] for a, b in zip(one, two)),
    )


def _unread(item, target, where, base, unstable, min_bytes):
    """Whether every fill of `where` in the target's returns left the run as observed
    (the fills after the first only while it holds); None if none could be applied."""
    func, at = target
    for fill in FILLS:
        got = run(item, (func, at, f"{where}@{fill}"), min_bytes)
        if got is None or not got["applied"]:
            return None
        if not compare(base, got, func, unstable)[0]:
            return False
    return True


def _downstream(base, func, first, unstable):
    after = [p for p in base["prints"][first + 1 :] if p[0] not in unstable | {func}]
    return len(after), sum(1 for p in after if p[3])


def probe_item(
    item, min_bytes=MIN_BYTES, counts=None, per_test=PER_TEST, per_func=PER_FUNC
):
    """The records of probing `item`: one per array probed."""
    counts = counts if counts is not None else defaultdict(int)
    base = run(item, None, min_bytes)
    if base is None or not base["passed"] or not base["candidates"]:
        return []
    chosen = sorted(
        ((k, v) for k, v in base["candidates"].items() if counts[k] < per_func),
        key=lambda kv: (-kv[1]["bytes"], kv[0]),
    )[:per_test]
    if not chosen:
        return []
    again = run(item, None, min_bytes)
    unstable = None if again is None else _unstable(base, again)
    if unstable is None:
        return [{"test": item.nodeid, "unstable": True}]
    out = []
    for (func, at), got in chosen:
        counts[(func, at)] += 1
        downstream, decisions = _downstream(base, func, got["first"], unstable)
        record = {
            "test": item.nodeid, "func": func, "index": at, "bytes": got["bytes"],
            "dtype": got["dtype"], "shape": list(got["shape"]),
            "downstream": downstream, "decisions": decisions,
        }  # fmt: skip
        void = _unread(item, (func, at), "void", base, unstable, min_bytes)
        if void is None:
            record["applied"] = False
            out.append(record)
            continue
        record["void"] = void
        if not record["void"]:
            halves = {}
            for axis in range(min(got["ndim"], 3)):
                for half in ("lo", "hi"):
                    name = f"{axis}:{half}"
                    one = _unread(
                        item, (func, at), f"half:{name}", base, unstable, min_bytes
                    )
                    if one is not None:
                        halves[name] = one
            record["halves"] = halves
            if got["dtype"][1:] in ("f8", "c16"):
                rounded = run(item, (func, at, "round"), min_bytes)
                if rounded is not None and rounded["applied"]:
                    record["round"] = compare(base, rounded, func, unstable)[1]
        out.append(record)
    return out


# -- the plugin ------------------------------------------------------------------------------


class Plugin:  # pylint: disable=too-few-public-methods
    """Probes each test before it runs as usual, appending records to `path`."""

    def __init__(self, path, min_bytes=MIN_BYTES):
        self.path = path
        self.min_bytes = min_bytes
        self.counts: dict = defaultdict(int)

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_protocol(
        self, item, nextitem
    ):  # pylint: disable=unused-argument
        records = probe_item(item, self.min_bytes, self.counts)
        if records:
            with open(self.path, "a", encoding="utf-8") as out:
                out.write("".join(json.dumps(r) + "\n" for r in records))


def pytest_configure(config):
    path = os.environ.get(ENV)
    if path and hasattr(os, "fork"):
        min_bytes = int(os.environ.get(ENV + "_MIN_BYTES", MIN_BYTES))
        config.pluginmanager.register(Plugin(path, min_bytes), "pysayme-sensitivity")


# -- judging ---------------------------------------------------------------------------------


def read(path) -> list[dict]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _mb(n):
    return f"{n / 1e6:.1f} MB" if n >= 1e5 else f"{n / 1e3:.0f} kB"


def judge(records, min_bytes=MIN_BYTES):  # pylint: disable=too-many-branches
    """`({key: message}, notices)` of the probe records: ``void:`` and ``partial:`` keys
    are findings; ``precision:`` lines are advice in the notices, as the tests are the
    only oracle for how much precision is needed.

    A verdict holds only when it held in every test the array was probed in, and only
    where something project code returned after the array could have changed (a void or a
    partial array needs downstream returns; a precision, downstream non-float values).
    """
    by = defaultdict(list)
    unstable = 0
    for r in records:
        if r.get("unstable"):
            unstable += 1
        elif r.get("applied", True):
            by[(r["func"], r["index"])].append(r)
    found, notes = {}, []
    for (func, index), rs in sorted(by.items()):
        where = f"{func}[{index}]" if index >= 0 else func
        size = max(r["bytes"] for r in rs)
        if size < min_bytes:
            continue
        tests = len(rs)
        shape = "x".join(map(str, rs[0]["shape"]))
        if all(r.get("void") and r["downstream"] for r in rs):
            key = f"{VOID}{where}"
            found[key] = (
                f"{where} returns an array ({rs[0]['dtype']} {shape}, up to {_mb(size)}) "
                "that changes nothing: under every fill (NaN, zero, huge, a comb), "
                "every value project code returned after it and the test's outcome were "
                f"the same in {tests} tests: its computation is dead there; drop it or "
                f"compute it on demand [{key}]"
            )
            continue
        halves = set.intersection(
            *({h for h, same in r.get("halves", {}).items() if same} for r in rs)
        )
        if halves and all(r["downstream"] for r in rs):
            for name in sorted(halves):
                axis, half = name.split(":")
                which = "first" if half == "lo" else "second"
                key = f"{PARTIAL}{where} -> axis {axis} {which} half"
                found[key] = (
                    f"{where} returns an array ({rs[0]['dtype']} {shape}, up to "
                    f"{_mb(size)}) whose {which} half along axis {axis} is never read: "
                    f"under every fill, nothing downstream changed in {tests} tests; "
                    f"compute and keep only the half used [{key}]"
                )
        if all(r.get("round") and r["decisions"] for r in rs):
            narrow = "float32" if rs[0]["dtype"][1:] == "f8" else "complex64"
            stored = np.dtype(rs[0]["dtype"]).name
            key = f"{PRECISION}{where} -> {stored}:{narrow}"
            line = (
                f"{where} returns {stored} ({shape}, up to {_mb(size)}) that the tests "
                f"do not need: rounded through {narrow}, every non-float value project "
                f"code returned after it ({min(r['decisions'] for r in rs)}+ indices, "
                f"masks, counts, shapes) and the outcome held in {tests} tests "
                f"[{key}]"
            )
            notes.append((tests >= 2, size, line))
    text = []
    if unstable:
        text.append(f"{unstable} tests left out: two observed runs differed")
    if notes:
        held = sum(1 for many, _, _ in notes if many)
        text.append(
            f"Advice, not gated: {len(notes)} arrays whose precision the tests cannot "
            f"tell from the narrower type ({held} in two or more tests; the largest "
            "first). The width may be the tests' blind spot rather than the code's waste:"
        )
        text += [
            f"  {line}" for _, _, line in sorted(notes, key=lambda t: (-t[0], -t[1]))
        ]
    return found, "\n".join(text)
