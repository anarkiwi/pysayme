"""The arrays backend of the memory facts (docs/churn.md): what project functions return.

``PYSAYME_ARRAYS=<facts>`` and ``-p pysayme.arrays`` watch each return of a project function
on the main thread (``sys.monitoring`` ``PY_RETURN``; tests' own functions and generators
are left out). An array of at least `MIN_BYTES`, returned bare (position -1) or as a tuple
member (its index), is measured:

- its bytes and dtype, and whether its dtype is one of the arrays the call was handed
  (``inherited``: then the width is the caller's, not the function's choice);
- the narrowest dtype that holds every value exactly (``fits``, joined over calls): a
  smaller integer type or bool for integers, ``float32`` for a ``float64`` that round-trips
  through it, the real part's type for a complex array with no imaginary part. A float is
  never offered an integer type;
- its least and greatest finite values, how many returns held a NaN or infinity, and how
  many distinct values the first `DISTINCT_SAMPLE` elements hold (at most `DISTINCT_MAX`
  counted);
- the least and greatest finite values per element count (``ranges``), for the first
  `SIZES` counts seen; returns at a count past them are counted (``ranges_dropped``);
- the returns whose every element is equal (``constant``), and per axis of an array of two
  or more dimensions, the returns at which that axis was longer than one and those at which
  every slice along it was equal (a broadcast made real);
- for a view, the bytes of the buffer under it over its own (``view_ratio``);
- the live arrays an earlier return of any project function left that hold the same values
  in other memory (a ``replica``). Each is compared with the newest `CANDIDATES` live arrays
  of its dtype and shape, held by weak reference, by value now.

Views anywhere in a returned value (a tuple, list or dict member, an object's field,
`DEPTH` levels down) of a buffer at least `RETAIN_FLOOR` times their size are candidates
for ``retain``: every `CHECK` returns and between tests, a candidate still alive whose
buffer only candidate views hold is confirmed, and the bytes it keeps alive for nothing
(``drag``) are added. Who holds the buffer is read from its reference count, calibrated at
import (`trace.holders`), never assumed.

Digesting and comparing arrays allocates and takes time, so this runs as its own pass,
never with the ``tracemalloc`` or memray backends. Nothing is judged here: that is a
policy's (`pysayme.policy`).
"""

from __future__ import annotations

# pylint: disable=too-many-instance-attributes

import collections
import sys
import threading
import types
import weakref

import numpy as np

from . import __version__, churn, trace
from .allocs import top_tests
from .peak import _Names

ENV = "PYSAYME_ARRAYS"
BACKEND = "arrays"
#: The fewest bytes a returned array must hold to be measured.
MIN_BYTES = 4096
#: Live returned arrays of one dtype and shape a new one is compared with, newest first;
#: signatures held before the dead ones are swept.
CANDIDATES, LIVE = 32, 4096
#: How many times its views' size a buffer must be for them to be retention candidates,
#: and the least bytes it must hold.
RETAIN_FLOOR, RETAIN_BUFFER = 2, 4096
#: Project returns between retention checks; candidates held at once (weakly); members of a
#: returned container searched for views, and how deep.
CHECK, HELD, MEMBERS, DEPTH = 64, 512, 32, 3
#: Elements whose distinct values are counted, and the most counted.
DISTINCT_SAMPLE, DISTINCT_MAX = 1 << 16, 256
#: Element counts a value range is kept for, per function, position and dtype.
SIZES = 32
#: Elements compared first, before a whole array is.
SAMPLE = 1024
#: Integer dtypes tried, narrowest first.
_INTS = (np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32)
_GENERATOR = 0x20 | 0x80 | 0x100 | 0x200
_VARARGS, _VARKEYWORDS = 0x04, 0x08  # inspect.CO_VARARGS, inspect.CO_VARKEYWORDS
_MAIN = threading.main_thread().ident
_ident = threading.get_ident
EXACTNESS = churn.exactness(
    {
        "dtype": "exact",
        "fits": "exact",  # every element checked
        "range": "exact",  # finite values
        "ranges": "bounded",  # the first SIZES element counts
        "distinct": "sampled",  # the first DISTINCT_SAMPLE elements, at most DISTINCT_MAX
        "constant_axes": "exact",
        "view_ratio": "exact",
        "replicas": "bounded",  # the CANDIDATES newest live arrays of a dtype and shape
        "retained": "sampled",  # checked every CHECK returns and between tests
    }
)


def header(tool: str, floor: int = MIN_BYTES) -> dict:
    return {
        "kind": "run", "schema": churn.SCHEMA, "tool": tool,
        "versions": churn.versions(), "backend": BACKEND, "floor": floor,
        "caps": {"candidates": CANDIDATES, "distinct_sample": DISTINCT_SAMPLE,
                 "distinct_max": DISTINCT_MAX, "sizes": SIZES,
                 "retain_floor": RETAIN_FLOOR,
                 "retain_check": CHECK, "retain_held": HELD},
        "exactness": EXACTNESS, "metrics": ["bytes"],
    }  # fmt: skip


# -- measuring one array ---------------------------------------------------------------------


def exact(value: np.ndarray, narrow) -> bool:
    """Whether `value` round-trips through dtype `narrow` unchanged, a sample first."""
    flat = value.reshape(-1)
    for part in (flat[:SAMPLE], flat):
        with np.errstate(all="ignore"):
            back = part.astype(narrow).astype(value.dtype)
        if not np.array_equal(back, part, equal_nan=True):
            return False
    return True


def fits(value: np.ndarray) -> str:  # pylint: disable=too-many-return-statements
    """The narrowest dtype (as ``dtype.str``) that holds every value of `value` exactly."""
    kind = value.dtype.kind
    if value.size == 0:
        return value.dtype.str
    if kind in "iu":
        low, high = int(value.min()), int(value.max())
        if low >= 0 and high <= 1:
            return np.dtype(np.bool_).str
        for one in _INTS:
            info = np.iinfo(one)
            if info.min <= low and high <= info.max:
                found = np.dtype(one)
                return found.str if found.itemsize < value.itemsize else value.dtype.str
        return value.dtype.str
    if kind == "f" and value.itemsize > 4:
        return "<f4" if exact(value, np.float32) else value.dtype.str
    if kind == "c":
        if not value.imag.any():
            return fits(np.ascontiguousarray(value.real))
        if value.itemsize > 8 and exact(value, np.complex64):
            return np.dtype(np.complex64).str
    return value.dtype.str


def _constant(flat: np.ndarray) -> bool:
    nan = flat.dtype.kind in "fc"
    return bool(flat.size) and np.array_equal(
        flat, np.broadcast_to(flat[0], flat.shape), equal_nan=nan
    )


def repeated(value: np.ndarray, axis: int) -> bool:
    """Whether every slice of `value` along `axis` equals its first (NaN equal to NaN): the
    array is a broadcast made real along that axis. The second slice is compared first.
    """
    first = np.take(value, [0], axis=axis)
    nan = value.dtype.kind in "fc"
    if not np.array_equal(np.take(value, [1], axis=axis), first, equal_nan=nan):
        return False
    return np.array_equal(value, np.broadcast_to(first, value.shape), equal_nan=nan)


def root_bytes(view: np.ndarray) -> int:
    """The bytes of the buffer `view` lies in: its base array's, or the ``bytes``,
    ``bytearray`` or ``memoryview`` under it; 0 for a file mapping or a buffer of unknown
    size (they cost no resident memory, or cannot be told)."""
    base = view.base
    while isinstance(base, np.ndarray) and not base.flags.owndata:
        if base.base is None:
            break
        base = base.base
    if isinstance(base, np.memmap):
        return 0
    if isinstance(base, np.ndarray):
        return base.nbytes
    if isinstance(base, memoryview):
        return 0 if type(base.obj).__name__ == "mmap" else base.nbytes
    if isinstance(base, (bytes, bytearray)):
        return len(base)
    return 0


def views(value, where: str = "", depth: int = 0, out=None) -> list:
    """``(where, array)`` of the arrays in a returned value that are views of another
    buffer: the value itself (``""``), a member (``[i]``, ``[*]`` for a list's,
    ``['key']``) or a field (``.name``), `DEPTH` levels down."""
    out = [] if out is None else out
    if isinstance(value, np.ndarray):
        if value.base is not None and not value.dtype.hasobject:
            out.append((where, value))
        return out
    if depth >= DEPTH or len(out) >= MEMBERS:
        return out
    if isinstance(value, tuple):
        members = [(f"{where}[{at}]", one) for at, one in enumerate(value[:MEMBERS])]
    elif isinstance(value, list):  # its members are alike: one name for them all
        members = [(f"{where}[*]", one) for one in value[:MEMBERS]]
    elif isinstance(value, dict):
        members = [
            (f"{where}[{key!r}]", one)
            for key, one in list(value.items())[:MEMBERS]
            if isinstance(key, (str, int))
        ]
    elif isinstance(value, (str, bytes, int, float, complex, type, types.ModuleType)):
        members = []
    else:
        fields = getattr(value, "__dict__", None)
        fields = fields if isinstance(fields, dict) else {}
        members = [(f"{where}.{k}", one) for k, one in list(fields.items())[:MEMBERS]]
    for name, one in members:
        views(one, name, depth + 1, out)
    return out


def returned(value) -> list:
    """``(position, array)`` of the arrays a function returned: itself (-1), or the
    members of a tuple."""
    if isinstance(value, np.ndarray):
        return [(-1, value)]
    if type(value) is tuple:  # pylint: disable=unidiomatic-typecheck
        return [
            (at, one) for at, one in enumerate(value) if isinstance(one, np.ndarray)
        ]
    return []


def handed(frame, code) -> set:
    """The dtypes (as ``dtype.str``) of the arrays a returning frame was handed: its
    arguments, and the arrays in a list, tuple or dict argument."""
    count = code.co_argcount + code.co_kwonlyargcount
    count += bool(code.co_flags & _VARARGS) + bool(code.co_flags & _VARKEYWORDS)
    seen = set()
    f_locals = frame.f_locals
    for name in code.co_varnames[:count]:
        value = f_locals.get(name)
        if isinstance(value, dict):
            parts = value.values()
        elif isinstance(value, (list, tuple)):
            parts = value
        else:
            parts = (value,)
        seen.update(one.dtype.str for one in parts if isinstance(one, np.ndarray))
    return seen


def equal(one: np.ndarray, other: np.ndarray) -> bool:
    """Whether two arrays of one dtype and shape hold the same values, a sample first."""
    left, right = one.reshape(-1), other.reshape(-1)
    nan = left.dtype.kind in "fc"
    return all(
        np.array_equal(left[:at], right[:at], equal_nan=nan)
        for at in (SAMPLE, left.size)
    )


# -- the facts of a process ------------------------------------------------------------------


def _profile() -> dict:
    return {
        "calls": 0, "bytes": churn.Histogram(), "fits": None, "min": None, "max": None,
        "nonfinite": 0, "distinct": 0, "inherited": 0, "constant": 0, "axes": {},
        "views": 0, "view_ratio": None, "ranges": {}, "ranges_dropped": 0,
        "tests": collections.Counter(),
    }  # fmt: skip


class Recorder:
    """The facts of a process's returns, as they are made."""

    def __init__(self, floor: int = MIN_BYTES):
        self.floor = floor
        self.scope = "-"
        self.arrays: dict = {}  # (func, index, dtype) -> profile
        self.replicas: dict = {}  # (func, index, held) -> [count, bytes]
        self.retained: dict = {}  # (func, where) -> profile
        self.live: dict = {}  # (dtype, shape) -> [(weakref, func)]
        self.pending: dict = {}  # id(view) -> (weakref, (func, where))
        self.returns = 0

    def add(self, func: str, value, given=frozenset()) -> None:
        """Measure what one call of `func` returned; `given`: the dtypes it was handed."""
        self.returns += 1
        for at, array in returned(value):
            if array.nbytes >= self.floor and not array.dtype.hasobject:
                self._array(func, at, array, array.dtype.str in given)
        found = views(value)
        if found:
            self._candidates(func, found)
        if self.returns % CHECK == 0:
            self.check()

    def _array(self, func: str, at: int, array: np.ndarray, inherited: bool) -> None:
        got = self.arrays.get((func, at, array.dtype.str))
        if got is None:
            got = self.arrays[(func, at, array.dtype.str)] = _profile()
        got["calls"] += 1
        got["bytes"].add(array.nbytes, self.scope)
        got["tests"][self.scope] += array.nbytes
        got["inherited"] += inherited
        narrow = fits(array)
        got["fits"] = (
            narrow if got["fits"] is None else churn.wider(got["fits"], narrow)
        )
        self._values(got, array)
        self._structure(got, array)
        if array.base is not None:
            got["views"] += 1
            root = root_bytes(array)
            if root:
                ratio = root / max(array.nbytes, 1)
                got["view_ratio"] = max(got["view_ratio"] or 0, ratio)
        self._replica(func, at, array)

    @staticmethod
    def _values(got: dict, array: np.ndarray) -> None:
        """The least and greatest finite values, overall and at the return's element
        count; NaN or infinity seen; distinct values."""
        if array.dtype.kind not in "biuf" or not array.size:
            return
        flat = array.reshape(-1)
        if flat.dtype.kind == "f":
            finite = np.isfinite(flat)
            if not finite.all():
                got["nonfinite"] += 1
                flat = flat[finite]
        if flat.size:
            low, high = flat.min().item(), flat.max().item()
            got["min"] = low if got["min"] is None else min(got["min"], low)
            got["max"] = high if got["max"] is None else max(got["max"], high)
            size = str(array.size)
            if size in got["ranges"] or len(got["ranges"]) < SIZES:
                churn.widen(got["ranges"], size, low, high)
            else:
                got["ranges_dropped"] += 1
        sample = array.reshape(-1)[:DISTINCT_SAMPLE]
        count = min(np.unique(sample).size, DISTINCT_MAX + 1)
        got["distinct"] = max(got["distinct"], count)

    @staticmethod
    def _structure(got: dict, array: np.ndarray) -> None:
        if not array.size:
            return
        if _constant(array.reshape(-1)):
            got["constant"] += 1
            return
        if array.ndim < 2:
            return
        for axis, length in enumerate(array.shape):
            if length > 1:
                counts = got["axes"].setdefault(str(axis), [0, 0])
                counts[0] += 1
                counts[1] += repeated(array, axis)

    def _replica(self, func: str, at: int, array: np.ndarray) -> None:
        """Compare with the live returned arrays of its dtype and shape, newest first, by
        value now; one equal to it in other memory makes it a replica."""
        signature = (array.dtype.str, array.shape)
        live = [
            (ref, f) for ref, f in self.live.get(signature, ()) if ref() is not None
        ]
        match = None
        for ref, held in reversed(live):
            other = ref()
            if other is array or np.may_share_memory(other, array):
                self.live[signature] = live
                return
            if match is None and equal(other, array):
                match = held
            del other
        if match is not None and not _constant(array.reshape(-1)):
            got = self.replicas.setdefault((func, at, match), [0, 0])
            got[0] += 1
            got[1] = max(got[1], array.nbytes)
        try:
            live.append((weakref.ref(array), func))
        except TypeError:  # pragma: no cover - every ndarray takes a weak reference
            return
        self.live[signature] = live[-CANDIDATES:]
        if len(self.live) > LIVE:
            self.live = {
                key: refs
                for key, refs in self.live.items()
                if any(ref() is not None for ref, _ in refs)
            }

    def _candidates(self, func: str, found: list) -> None:
        """The returned views of a buffer at least `RETAIN_FLOOR` times their size, each
        noted once however many functions pass it on: the innermost's."""
        for where, view in found:
            size = root_bytes(view)
            if size < max(RETAIN_FLOOR * view.nbytes, RETAIN_BUFFER):
                continue
            held = self.pending.get(id(view))
            if held is not None and held[0]() is view:
                continue
            got = self.retained.setdefault(
                (func, where),
                {"calls": 0, "view": 0, "root": 0, "held": 0, "drag": 0,
                 "ratio": None, "test": "-"},
            )  # fmt: skip
            got["calls"] += 1
            if size > got["root"]:
                got["root"], got["view"] = size, view.nbytes
            if len(self.pending) < HELD:
                self.pending[id(view)] = (weakref.ref(view), (func, where))

    def check(self) -> None:
        """Confirm the candidate views still alive whose buffer only candidate views
        hold: its other holders gone, the buffer stays alive for their sake alone."""
        groups: dict = collections.defaultdict(list)
        alive = {}
        for key, (ref, where) in self.pending.items():
            view = ref()
            if view is not None:
                alive[key] = (ref, where)
                groups[id(view.base)].append((view, where))
            del view
        self.pending = alive
        for members in groups.values():
            if trace.holders(members[0][0].base) != len(members):
                continue
            size = root_bytes(members[0][0])
            kept = sum(view.nbytes for view, _ in members)
            if size < RETAIN_FLOOR * kept:
                continue
            for where in {where for _, where in members}:
                got = self.retained[where]
                got["held"] += 1
                got["drag"] += size - kept
                got["ratio"] = max(got["ratio"] or 0, size / max(kept, 1))
                got["test"] = self.scope
        del groups

    def lines(self, tool: str) -> list[dict]:
        self.check()
        out = [header(tool, self.floor)]
        for (func, at, dtype), got in sorted(self.arrays.items()):
            out.append(
                {"kind": "array", "func": func, "index": at, "dtype": dtype,
                 **{k: v for k, v in got.items() if k not in ("bytes", "tests")},
                 "bytes": got["bytes"].to_json(), "tests": top_tests(got["tests"])}
            )  # fmt: skip
        for (func, at, held), (count, size) in sorted(self.replicas.items()):
            out.append(
                {"kind": "replica", "func": func, "index": at, "held": held,
                 "count": count, "bytes": size}
            )  # fmt: skip
        for (func, where), got in sorted(self.retained.items()):
            out.append({"kind": "retain", "func": func, "where": where, **got})
        return out


# -- the watch -------------------------------------------------------------------------------


class Watch(trace.Tool):
    """``PY_RETURN`` of project functions, on the main thread, into a `Recorder`."""

    def __init__(self, floor: int = MIN_BYTES):
        self.names = _Names()
        self.facts = Recorder(floor)
        self.tool = None
        self.busy = False

    def returned(self, code, _offset, value):
        if code.co_flags & _GENERATOR:
            return sys.monitoring.DISABLE
        rel = self.names.project(code.co_filename)
        if not rel:
            return sys.monitoring.DISABLE
        if self.busy or _ident() != _MAIN:
            return None
        self.busy = True
        try:
            frame = sys._getframe(1)  # pylint: disable=protected-access
            given = handed(frame, code) if returned(value) else ()
            del frame
            self.facts.add(f"{rel}:{code.co_qualname}", value, given)
        except Exception:  # pylint: disable=broad-exception-caught
            pass  # a watch is never the reason a test fails
        finally:
            self.busy = False
        return None

    def start(self) -> bool:
        events = sys.monitoring.events
        self.tool = trace.watch("pysayme.arrays", {events.PY_RETURN: self.returned})
        return self.tool is not None


class Plugin:
    """The watch over the session; the facts appended to `path` when it ends."""

    def __init__(self, path: str, floor: int):
        self.path = path
        self.watch = Watch(floor)
        self.count = 0

    def pytest_sessionstart(self, session):  # pylint: disable=unused-argument
        self.watch.start()

    def pytest_runtest_setup(self, item):
        self.count += 1
        if self.watch.facts.pending:
            self.watch.facts.check()
        self.watch.facts.scope = item.nodeid

    def pytest_sessionfinish(self, session):  # pylint: disable=unused-argument
        self.watch.stop()
        if self.count:  # not an xdist controller: its workers ran the tests
            churn.append(self.path, self.watch.facts.lines(__version__))


def pytest_configure(config):
    churn.configure(config, ENV, MIN_BYTES, Plugin, "pysayme-arrays")
