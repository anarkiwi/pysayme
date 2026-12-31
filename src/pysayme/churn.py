"""Memory facts: what a watched test run measured, with no judgement applied.

The facts file is JSON Lines. Every writer (each xdist worker appends to the same file, or
writes its own) starts with a ``run`` header; the other records follow it:

- ``run``: the schema version, the tool's version, Python's and the array libraries',
  the backend, the recording floor (calls whose excess is under it leave no record but
  still count as the later calls a first call is compared with), the caps on call records,
  and, per metric, whether this backend measures it exactly, bounds it, or cannot see it.
- ``function``: one project function in one process: its calls over the floor, the call
  records dropped by the caps, and per input-size bucket (powers of two of the input's
  bytes) a `Histogram` of each metric.
- ``call``: one call over the floor, with its measurements and its provenance as facts
  (`CALL_FIELDS`). Not every call is kept: see `CAPS`.
- ``tracemalloc``: a test that drove ``tracemalloc`` itself, and what it did.
- ``totals``: one function in one process, over every call, over the floor or not: the
  calls, the bytes of their inputs and their excesses summed. What ``volume`` is divided by.

The memray backend (`pysayme.allocs`) writes its own header and the ``site``, ``volume`` and
``test`` records described there. A file may hold both backends' records; so may the files
`load` merges, for the same tests run twice.

`load` merges any number of files (and the workers in each) into `Facts`. Judgements,
rankings and exit codes are a policy's (`pysayme.policy`), never this module's. `diff`
compares two runs' facts measure by measure (`measures`), against the run-to-run spread
``churn collect --repeat`` records (`noise`), and leaves the thresholds to its reader.
"""

from __future__ import annotations

import fcntl
import functools
import hashlib
import json
import linecache
import math
import os
import platform
from importlib import metadata
from pathlib import Path

import numpy as np

from .about import __version__
from .compare import (  # pylint: disable=unused-import
    TEST_COUNTS,
    delta_row,
    diff,
    measures,
    noise,
    number,
    position,
)

SCHEMA = 1
BACKEND = "tracemalloc"
#: Metrics a ``function`` record keeps a histogram of, per input-size bucket.
METRICS = ("excess", "over", "kept", "input", "result")
#: Every metric a ``run`` header states the exactness of (docs/efficiency/memory.md).
ALL_METRICS = (
    "peak", "over", "kept", "input", "result", "volume", "mapped", "allocations",
    "lifetime", "outlived", "byte_seconds", "dtype", "fits", "range", "ranges",
    "distinct", "constant_axes", "view_ratio", "replicas", "retained", "void", "partial",
    "precision", "faults", "rss_peak", "arena", "copies", "conversions", "stalls",
    "stalled", "max_stall", "contended", "gil_waiting", "serialized",
)  # fmt: skip


def exactness(known: dict) -> dict:
    """Each of `ALL_METRICS`: what a backend says of it (`known`), else ``absent``."""
    return {metric: known.get(metric, "absent") for metric in ALL_METRICS}


#: What the tracemalloc backend can say of each metric in docs/efficiency/memory.md.
EXACTNESS = exactness(
    {
        "peak": "exact",  # `excess`: the high-water mark above the call's start
        "over": "exact",
        "kept": "exact",  # less the arrays only the returning frame held
        "input": "exact",  # arrays of any array-API library, in containers and fields
        "result": "exact",
    }
)
#: Required fields of a ``call`` record. Optional fields include startup and rss_peak.
CALL_FIELDS = (
    "func", "test", "excess", "over", "given", "made", "kept", "within",
    "first_at_size", "later", "imported", "seq",
)  # fmt: skip
#: Calls kept per function and process. Firsts and imports beyond the caps
#: compete as ordinary calls. The largest observed RSS is kept independently.
CAPS = {
    "sizes": 1024,
    "firsts": 64,
    "imported": 64,
    "rss_peak": 1,
    "ordinary": "max over; max ratio per 2^k over",
}
#: Counts a memray ``site`` record sums, a ``volume`` record's, and a ``test`` record's.
SITE_SUMS = (
    "volume", "mapped", "allocations", "freed", "outlived", "outlived_allocations",
)  # fmt: skip
VOLUME = ("self", "self_allocations", "inclusive", "inclusive_allocations")
#: Counts an ``array`` record sums, and those it keeps the largest of.
ARRAY_SUMS = ("calls", "nonfinite", "inherited", "constant", "views")
ARRAY_MAX = ("distinct", "view_ratio")
#: Counts a ``process`` record holds, of which a test run twice keeps the larger.
PROCESS_COUNTS = ("minor_faults", "major_faults", "rss_start", "rss_end", "rss_peak")
#: What a ``gil`` record holds, of which a test run twice keeps the larger.
GIL_COUNTS = (
    "wall", "ticks", "threads", "stalls", "stalled", "max_stall", "contended",
    "contended_stalled", "cpu", "python_cpu", "samples", "running", "queued", "parked",
    "gil_waiting", "serialized",
)  # fmt: skip
#: What ``gil_site`` and ``gil_wait_site`` records count; a repeat keeps the larger.
GIL_SITE_COUNTS = ("count", "stalled", "max_stall")
GIL_WAIT_COUNTS = ("samples", "waited")
#: Counts a ``retain`` record sums, and those it keeps the largest of.
RETAIN_SUMS = ("calls", "held", "drag")
#: The `measures` metrics that count events; every other one is in bytes.
COUNT_METRICS = frozenset(
    ("calls", "all_calls", "allocations", "count", "minor_faults", "major_faults",
     "stalls", "samples")
)  # fmt: skip
#: The `measures` metrics in seconds.
TIME_METRICS = frozenset(
    ("stalled", "max_stall", "contended_stalled", "gil_waiting", "serialized", "waited")
)  # fmt: skip
#: The floor of the size a call's memory is compared with (`ratio`).
RATIO_FLOOR = 1 << 16


@functools.cache
def versions() -> dict:
    """The versions of Python and of the numeric libraries installed, read from their
    metadata: a process that is ending (a followed worker writing its facts) cannot
    import one it has not imported yet."""
    out = {"python": platform.python_version()}
    for name in ("numpy", "scipy"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


def run_header(
    backend: str, floor: int, caps: dict, exact: dict, metrics, **extra
) -> dict:
    """The ``run`` record every backend's facts start with: the schema, pysayme's and the
    libraries' versions, the `backend`, its recording `floor`, any `extra` fields of the
    backend's own, its `caps`, what it can say of each metric (`exact`, from `exactness`)
    and the `metrics` it measures."""
    return {
        "kind": "run", "schema": SCHEMA, "tool": __version__, "versions": versions(),
        "backend": backend, "floor": floor, **extra, "caps": caps,
        "exactness": exact, "metrics": list(metrics),
    }  # fmt: skip


def header(floor: int, rss: bool = False) -> dict:
    """The tracemalloc backend's `run_header`."""
    exact = {**EXACTNESS, "rss_peak": "sampled"} if rss else EXACTNESS
    metrics = (*METRICS, "rss_peak") if rss else METRICS
    return run_header(BACKEND, floor, CAPS, exact, metrics)


#: Tests a record keeps by size (`top_tests`); the rest are summed under ``"..."``.
TESTS = 8


def top_tests(tests: dict, keep: int = TESTS) -> dict:
    """The `keep` tests with the most of what `tests` (test -> size) counts, and the rest
    summed under ``"..."``."""
    order = sorted(tests.items(), key=lambda t: (-t[1], t[0]))
    out = dict(order[:keep])
    rest = sum(v for _, v in order[keep:])
    if rest:
        out["..."] = out.get("...", 0) + rest
    return out


def append(path, lines) -> None:
    """Append `lines` (records) to the facts file at `path`, as one block: an exclusive lock
    keeps two processes' records (xdist workers) from interleaving."""
    text = "".join(json.dumps(one) + "\n" for one in lines)
    with open(path, "a", encoding="utf-8") as out:
        fcntl.flock(out, fcntl.LOCK_EX)
        try:
            out.write(text)
            out.flush()
        finally:
            fcntl.flock(out, fcntl.LOCK_UN)


def read_records(path) -> list[dict]:
    """The JSON records of a JSON Lines file, one per line; none if it cannot be read."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def floor_env(env: str) -> str:
    """The variable that overrides the floor of the backend whose facts file `env` names."""
    return env + "_MIN_BYTES"


def configure(config, env: str, floor: int, plugin, name: str):
    """Register ``plugin(path, floor)`` with pytest as `name` when the variable `env` names
    a facts file, and return it; ``<env>_MIN_BYTES`` overrides `floor`."""
    path = os.environ.get(env)
    if not path:
        return None
    floor = int(os.environ.get(floor_env(env), floor))
    made = plugin(path, floor)
    config.pluginmanager.register(made, name)
    return made


def line_key(filename: str, lineno: int, shown: str) -> str:
    """``shown:lineno#hash``: a line, and a short hash of its stripped source, so two runs
    can be compared across edits that move it without changing it."""
    text = linecache.getline(filename, lineno).strip()
    digest = hashlib.blake2b(text.encode(), digest_size=4).hexdigest()
    return f"{shown}#{digest}"


def mb(n) -> str:
    """Format byte counts in megabytes or kilobytes for smaller values."""
    return f"{n / 1e6:.1f} MB" if abs(n) >= 1e5 else f"{n / 1e3:.0f} kB"


def bucket(n: int) -> int:
    """The input-size bucket of `n` bytes: 0 for none, else ``bit_length`` (powers of 2)."""
    return int(n).bit_length() if n > 0 else 0


def ratio(row: dict) -> float:
    """``over`` for the call's size: the larger of its inputs and result, at least
    `RATIO_FLOOR`. A policy's measure, kept here so every policy computes it alike."""
    return row["over"] / max(row["given"], row["made"], RATIO_FLOOR)


# -- histograms ------------------------------------------------------------------------------


def _bin(value: float) -> int:
    """Power-of-√2 bins, signed: 0 holds values under 1 in magnitude."""
    size = abs(value)
    if size < 1:
        return 0
    at = int(math.floor(2 * math.log2(size))) + 1
    return at if value > 0 else -at


def _edge(at: int) -> float:
    """The upper edge of bin `at`."""
    if at == 0:
        return 1.0
    top = 2 ** (abs(at) / 2)
    return top if at > 0 else -(2 ** ((abs(at) - 1) / 2))


class Histogram:
    """Counts in power-of-√2 bins, with the exact count, sum, minimum and maximum, and
    the test that set the maximum. Two merge exactly."""

    def __init__(self):
        self.bins: dict = {}
        self.count = 0
        self.total = 0
        self.low = None
        self.high = None
        self.high_test = None

    def add(self, value, test=None) -> None:
        at = _bin(value)
        self.bins[at] = self.bins.get(at, 0) + 1
        self.count += 1
        self.total += value
        if self.low is None or value < self.low:
            self.low = value
        if self.high is None or value > self.high:
            self.high, self.high_test = value, test

    def merge(self, other: "Histogram") -> "Histogram":
        for at, n in other.bins.items():
            self.bins[at] = self.bins.get(at, 0) + n
        self.count += other.count
        self.total += other.total
        if other.low is not None and (self.low is None or other.low < self.low):
            self.low = other.low
        if other.high is not None and (self.high is None or other.high > self.high):
            self.high, self.high_test = other.high, other.high_test
        return self

    def percentile(self, p: float):
        """Return the percentile bin ceiling, exact endpoints or None when empty."""
        if not self.count:
            return None
        if p >= 100:
            return self.high
        if p <= 0:
            return self.low
        rank = math.ceil(self.count * p / 100)
        seen = 0
        for at in sorted(self.bins):
            seen += self.bins[at]
            if seen >= rank:
                return min(max(_edge(at), self.low), self.high)
        return self.high

    def to_json(self) -> dict:
        return {
            "bins": {str(k): v for k, v in sorted(self.bins.items())},
            "count": self.count, "sum": self.total, "min": self.low, "max": self.high,
            "max_test": self.high_test,
        }  # fmt: skip

    @classmethod
    def from_json(cls, data: dict) -> "Histogram":
        out = cls()
        out.bins = {int(k): v for k, v in data["bins"].items()}
        out.count, out.total = data["count"], data["sum"]
        out.low, out.high, out.high_test = data["min"], data["max"], data["max_test"]
        return out


# -- writing ---------------------------------------------------------------------------------


class Recorder:
    """A process's facts as a survey makes them: histograms of every call over the floor
    and the call records `CAPS` keeps."""

    def __init__(self, floor: int):
        self.floor = floor
        self.funcs: dict = {}
        self.totals: dict = {}
        self.seq = 0
        self.rss = False
        self.updated = set()

    def _func(self, func: str) -> dict:
        got = self.funcs.get(func)
        if got is None:
            got = self.funcs[func] = {
                "calls": 0, "dropped": 0, "sizes": {}, "seen": set(), "firsts": [],
                "imported": [], "most": None, "steep": {}, "resident": None,
            }  # fmt: skip
        return got

    def known(self, func: str):
        return self.funcs.get(func)

    def add(self, call: dict) -> None:
        """One call over the floor, `CALL_FIELDS` but ``first_at_size``, ``later`` and
        ``seq``, which are filled here."""
        got = self._func(call["func"])
        got["calls"] += 1
        self.seq += 1
        call["seq"], call["later"] = self.seq, None
        sizes = got["sizes"].setdefault(bucket(call["given"]), {})
        values = {
            "excess": call["excess"], "over": call["over"], "kept": call["kept"],
            "input": call["given"], "result": call["made"],
        }  # fmt: skip
        for metric, value in values.items():
            sizes.setdefault(metric, Histogram()).add(value, call["test"])
        held = got["resident"]
        if (rss := call.get("rss_peak")) is not None:
            if held is None or rss > held["rss_peak"]:
                got["resident"] = call
                self.rss = True
        first = call["given"] not in got["seen"] and len(got["seen"]) < CAPS["sizes"]
        if first:
            got["seen"].add(call["given"])
        call["first_at_size"] = first
        startup = call["imported"] or call.get("startup")
        if first and len(got["firsts"]) < CAPS["firsts"]:
            call["later"] = math.inf
            got["firsts"].append(call)
        elif startup and len(got["imported"]) < CAPS["imported"]:
            got["imported"].append(call)
        else:
            if first or startup:
                got["dropped"] += 1
            self._ordinary(got, call)

    @staticmethod
    def _ordinary(got, call) -> None:
        if got["most"] is None or call["over"] > got["most"]["over"]:
            got["most"] = call
        at = bucket(max(call["over"], 0))
        held = got["steep"].get(at)
        if held is None or ratio(call) > ratio(held):
            got["steep"][at] = call

    def later(self, func: str, given: int, excess: int) -> None:
        """Any call of `func`, over the floor or not: the first calls with an input no
        larger than `given` note the least excess a later call held."""
        self.updated.add(func)
        total = self.totals.get(func)
        if total is None:
            total = self.totals[func] = [0, 0, 0]
        total[0] += 1
        total[1] += given
        total[2] += excess
        got = self.funcs.get(func)
        if got is not None:
            for first in got["firsts"]:
                if given >= first["given"] and excess < first["later"]:
                    first["later"] = excess

    def checkpoint(self, touched):
        recent = Recorder(self.floor)
        recent.rss = self.rss
        for func in self.updated:
            recent.totals[func] = self.totals[func]
            if func in self.funcs:
                recent.funcs[func] = self.funcs[func]
        self.updated.clear()
        return recent.records(touched)

    def records(self, touched=()) -> list[dict]:
        """The facts records: a ``run`` header, the functions' and calls', then
        `touched`, the records of the tests that drove ``tracemalloc``."""
        out = [header(self.floor, self.rss)]
        for func, got in self.funcs.items():
            out.append(
                {"kind": "function", "func": func, "calls": got["calls"],
                 "dropped": got["dropped"],
                 "sizes": {str(at): {m: h.to_json() for m, h in hists.items()}
                           for at, hists in sorted(got["sizes"].items())}}
            )  # fmt: skip
            kept = {id(c): c for c in got["firsts"] + got["imported"]}
            for one in [got["resident"], got["most"], *got["steep"].values()]:
                if one is not None:
                    kept[id(one)] = one
            for call in sorted(kept.values(), key=lambda c: c["seq"]):
                later = call["later"]
                row = {"kind": "call", **{k: call[k] for k in CALL_FIELDS}}
                if call.get("rss_peak") is not None:
                    row["rss_peak"] = call["rss_peak"]
                if call.get("startup"):
                    row["startup"] = call["startup"]
                row["later"] = None if later is None or later == math.inf else later
                out.append(row)
        for func, (calls, given, excess) in sorted(self.totals.items()):
            out.append(
                {"kind": "totals", "func": func, "calls": calls, "input": given,
                 "excess": excess}
            )  # fmt: skip
        return out + list(touched)


# -- reading ---------------------------------------------------------------------------------


def output_key(func, index, *rest):
    """Order integer output indexes numerically before container paths."""
    return func, isinstance(index, str), index, *rest


def output_item(item):
    """Sort a facts mapping item by its output key."""
    return output_key(*item[0])


class Facts:
    """The records of one or more facts files, merged: `headers`, `funcs` (function ->
    calls, dropped and per-bucket histograms, summed over processes), `calls` (every call
    record, in file order, each with the ``worker`` it came from), `touched`, `totals`
    (function -> calls, input and excess over every call), and the memray backend's
    `sites` ((line, dependency line) -> its counts and histograms), `volumes` (function ->
    self and inclusive bytes and allocations) and `tests` (node id -> its counts), and the
    arrays backend's `arrays` ((function, position, dtype) -> what its returns held; its
    ``ranges``, element count -> least and greatest value, the union over processes),
    `replicas` ((function, position, earlier function) -> count and bytes) and `retained`
    ((function, where) -> its views' buffers), and the probes backend's `probes` (each
    ``probe`` record, with its ``worker``) and `skipped` (the tests not probed, and why),
    and the process backend's `processes` (node id -> its counters), and `workers` (the
    ``process`` records of the worker processes tests started, any backend), and the copies
    backend's `copies` ((line, function, callable, from, to) -> calls and bytes), the gil
    backend's `gils` (node id -> its ``gil`` record) and `gil_free` (the same, from a
    free-threaded build), `gil_sites` and `gil_waits` ((line, node id) -> its ``gil_site``
    or ``gil_wait_site`` record) and `gil_workers` (the worker processes' ``gil``
    records), and
    run-to-run noise from repeated collections. `noise` maps each key and metric
    to its spread. `noise_runs` gives the maximum repeat count.
    """

    def __init__(self):
        self.headers: list = []
        self.funcs: dict = {}
        self.calls: list = []
        self.surveys: list = []
        self.touched: list = []
        self.totals: dict = {}
        self.sites: dict = {}
        self.volumes: dict = {}
        self.tests: dict = {}
        self.arrays: dict = {}
        self.replicas: dict = {}
        self.retained: dict = {}
        self.probes: list = []
        self.skipped: list = []
        self.processes: dict = {}
        self.workers: list = []
        self.copies: dict = {}
        self.kernels: dict = {}
        self.gils: dict = {}
        self.gil_free: dict = {}
        self.gil_sites: dict = {}
        self.gil_waits: dict = {}
        self.gil_workers: list = []
        self.noise: dict = {}
        self.noise_runs = 0

    def backends(self) -> set:
        return {h.get("backend") for h in self.headers}

    def samplers(self) -> set:
        """The samplers of the gil backend's headers, ``heartbeat`` where none is named."""
        return {
            h.get("sampler", "heartbeat")
            for h in self.headers
            if h.get("backend") == "gil"
        }

    def add(self, record: dict, worker: int) -> None:
        handle = {
            "run": self._run, "function": self._function,
            "call": lambda r: self.calls.append({**r, "worker": worker}),
            "tracemalloc": self.touched.append, "totals": self._totals,
            "site": self._site, "volume": self._volume, "test": self._test,
            "array": self._array, "replica": self._replica, "retain": self._retain,
            "probe": lambda r: self.probes.append({**r, "worker": worker}),
            "probe_skip": self.skipped.append, "process": self._process,
            "copy": self._copy, "noise": self._noise, "noise_run": self._noise_run,
            "kernel": self._kernel, "gil": self._gil, "gil_site": self._gil_site,
            "gil_wait_site": self._gil_wait_site, "resident_survey": self.surveys.append,
        }.get(record.get("kind"))  # fmt: skip
        if handle is not None:  # a kind a later schema adds is skipped
            handle(record)

    def _run(self, record: dict) -> None:
        if record.get("schema") != SCHEMA:
            raise ValueError(f"facts schema {record.get('schema')}, not {SCHEMA}")
        self.headers.append(record)

    def _function(self, record: dict) -> None:
        got = self.funcs.setdefault(
            record["func"], {"calls": 0, "dropped": 0, "sizes": {}}
        )
        got["calls"] += record["calls"]
        got["dropped"] += record["dropped"]
        for at, hists in record["sizes"].items():
            held = got["sizes"].setdefault(int(at), {})
            for metric, data in hists.items():
                one = Histogram.from_json(data)
                if metric in held:
                    held[metric].merge(one)
                else:
                    held[metric] = one

    def _totals(self, record: dict) -> None:
        got = self.totals.setdefault(record["func"], [0, 0, 0])
        got[0] += record["calls"]
        got[1] += record["input"]
        got[2] += record["excess"]

    def _volume(self, record: dict) -> None:
        got = self.volumes.setdefault(record["func"], dict.fromkeys(VOLUME, 0))
        for k in VOLUME:
            got[k] += record[k]

    def _site(self, record: dict) -> None:
        key = (record["line"], record["within"])
        got = self.sites.get(key)
        if got is None:
            got = self.sites[key] = {
                "line": record["line"], "within": record["within"],
                "func": record["func"], **dict.fromkeys(SITE_SUMS, 0),
                "size": Histogram(), "lifetime": Histogram(), "tests": {},
            }  # fmt: skip
        for k in SITE_SUMS:
            got[k] += record[k]
        for k in ("size", "lifetime"):
            got[k].merge(Histogram.from_json(record[k]))
        _add_tests(got["tests"], record["tests"])

    def _test(self, record: dict) -> None:
        got = self.tests.get(record["test"])
        if got is None or not got.get("tracked"):
            self.tests[record["test"]] = dict(record)
            return
        if record.get("tracked"):  # the same test in two runs: the larger, each count
            for k in (*TEST_COUNTS, "allocating_threads"):
                if k in record:
                    got[k] = max(got.get(k, 0), record[k])

    def _array(self, record: dict) -> None:
        key = (record["func"], record["index"], record["dtype"])
        got = self.arrays.get(key)
        if got is None:
            got = self.arrays[key] = {
                **{k: record[k] for k in ("func", "index", "dtype", "fits")},
                **dict.fromkeys(ARRAY_SUMS, 0), **dict.fromkeys(ARRAY_MAX),
                "min": None, "max": None, "bytes": Histogram(), "tests": {},
                "axes": {}, "ranges": {}, "ranges_dropped": 0, "device": "",
                "values": "",
            }  # fmt: skip
        elif record["fits"] != got["fits"]:
            got["fits"] = wider(got["fits"], record["fits"])
        # Older facts have neither: numpy's arrays, every value read.
        for k in ("device", "values"):
            got[k] = _joined(got[k], record.get(k, "cpu" if k == "device" else ""))
        got["kernel"] = sorted(
            set(got.get("kernel", ())) | set(record.get("kernel", ()))
        )
        for k in ARRAY_SUMS:
            got[k] += record[k]
        for k in ARRAY_MAX:
            got[k] = _most(got[k], record[k], max)
        got["min"] = _most(got["min"], record["min"], min)
        got["max"] = _most(got["max"], record["max"], max)
        for size, (low, high) in record.get(
            "ranges", {}
        ).items():  # older facts have none
            widen(got["ranges"], int(size), low, high)
        got["ranges_dropped"] += record.get("ranges_dropped", 0)
        got["bytes"].merge(Histogram.from_json(record["bytes"]))
        for axis, (seen, held) in record["axes"].items():
            was = got["axes"].setdefault(axis, [0, 0])
            was[0] += seen
            was[1] += held
        _add_tests(got["tests"], record["tests"])

    def _replica(self, record: dict) -> None:
        key = (record["func"], record["index"], record["held"])
        got = self.replicas.setdefault(key, {"count": 0, "bytes": 0})
        got["count"] += record["count"]
        got["bytes"] = max(got["bytes"], record["bytes"])

    def _retain(self, record: dict) -> None:
        key = (record["func"], record["where"])
        got = self.retained.get(key)
        if got is None:
            got = self.retained[key] = {
                "func": record["func"], "where": record["where"],
                **dict.fromkeys(RETAIN_SUMS, 0), "view": 0, "root": 0, "ratio": None,
                "test": "-",
            }  # fmt: skip
        for k in RETAIN_SUMS:
            got[k] += record[k]
        if record["root"] > got["root"]:
            got["root"], got["view"] = record["root"], record["view"]
        if record["ratio"] is not None and record["ratio"] > (got["ratio"] or 0):
            got["ratio"], got["test"] = record["ratio"], record["test"]

    def returned(self, func: str | None = None) -> list[dict]:
        """The ``array`` facts merged, of `func` or of every function, each with
        ``narrower`` (whether ``fits`` is narrower than its dtype), ``constant_axes`` (the
        axes every return longer than one along was repeated on) and ``replicas`` (the
        earlier functions whose live returns it repeated: name -> count)."""
        out = []
        for (name, at, dtype), got in sorted(self.arrays.items(), key=output_item):
            if func is not None and name != func:
                continue
            twins = {
                held: one["count"]
                for (other, index, held), one in self.replicas.items()
                if other == name and index == at
            }
            out.append(
                {**got, "narrower": _narrower(got["fits"], dtype),
                 "constant_axes": sorted(
                     int(a) for a, (seen, held) in got["axes"].items()
                     if seen and seen == held),
                 "replicas": twins}
            )  # fmt: skip
        return out

    def _process(self, record: dict) -> None:
        """The same test in two runs keeps the larger of each count it has in both. A
        worker process's own record (it names its `parent`) is kept apart, in `workers`.
        """
        _per_test(record, self.processes, self.workers, PROCESS_COUNTS)

    def _gil(self, record: dict) -> None:
        """The same test in two runs keeps the larger of each count, ``failed`` if either
        failed, ``parallelism`` from the merged ``cpu`` and ``wall``. A free-threaded
        build's record goes in `gil_free`, a worker process's (it names its `parent`) in
        `gil_workers`."""
        tests = self.gil_free if record.get("free_threaded") else self.gils
        _per_test(record, tests, self.gil_workers, GIL_COUNTS)
        got = tests.get(record["test"])
        if got is None or "parent" in record:
            return
        got["failed"] = bool(got.get("failed") or record.get("failed"))
        if number(got.get("cpu")) is not None and got["wall"] > 0:
            got["parallelism"] = got["cpu"] / got["wall"]

    def _gil_site(self, record: dict) -> None:
        """The same line and test twice (two runs, or a worker and its test) keeps the
        larger of each count."""
        _per_line(self.gil_sites, record, GIL_SITE_COUNTS)

    def _gil_wait_site(self, record: dict) -> None:
        """As `_gil_site`, for the lines threads waited for the GIL on."""
        _per_line(self.gil_waits, record, GIL_WAIT_COUNTS)

    def gil_lines(self) -> list[dict]:
        """Per line a stall was charged to, over every test: its ``source``, whether it is
        ``project`` code, the stalls (``count``), their total (``stalled``) and longest
        (``max_stall``) in seconds, and ``tests`` (node id -> seconds stalled there)."""
        return _lines(self.gil_sites, GIL_SITE_COUNTS, "stalled")

    def gil_wait_lines(self) -> list[dict]:
        """Per line threads waited for the GIL on, over every test: its ``source``,
        whether it is ``project`` code, the waits sampled there (``samples``), the
        thread-seconds waited (``waited``), and ``tests`` (node id -> seconds)."""
        return _lines(self.gil_waits, GIL_WAIT_COUNTS, "waited")

    def _noise(self, record: dict) -> None:
        key = (record["key"], record["metric"])
        held = self.noise.get(key)
        if held is None:
            self.noise[key] = dict(record)
        else:
            low = min(held["min"], record["min"])
            high = max(held["max"], record["max"])
            held.update(
                min=low,
                max=high,
                spread=high - low,
                runs=max(held["runs"], record["runs"]),
            )

    def _noise_run(self, record: dict) -> None:
        self.noise_runs = max(self.noise_runs, record["runs"])

    def _kernel(self, record: dict) -> None:
        key = (record["line"], record["func"], record["kernel"])
        got = self.kernels.setdefault(
            key,
            {"line": key[0], "func": key[1], "kernel": key[2], "calls": 0, "tests": {}},
        )
        got["calls"] += record["calls"]
        _add_tests(got["tests"], record["tests"])

    def _copy(self, record: dict) -> None:
        key = tuple(record[k] for k in ("line", "func", "callable", "from", "to"))
        got = self.copies.get(key)
        if got is None:
            got = self.copies[key] = {
                **{k: record[k] for k in ("line", "func", "callable", "from", "to")},
                "calls": 0, "copied": 0, "none": 0, "bytes": Histogram(), "tests": {},
            }  # fmt: skip
        for k in ("calls", "copied", "none"):
            got[k] += record[k]
        for k in ("direction", "bytes_from"):  # older facts have neither
            got[k] = _joined(got.get(k, ""), record.get(k, ""))
        got["bytes"].merge(Histogram.from_json(record["bytes"]))
        _add_tests(got["tests"], record["tests"])

    def copy_lines(self) -> list[dict]:
        """Per project line the copies backend saw: its function, the bytes copied and
        the calls over every callable and dtype pair (``copies``, each a merged ``copy``
        fact), and ``volume``, the heap bytes the memray backend charged to the same line
        key (None without memray's facts)."""
        lines: dict = {}
        for got in self.copies.values():
            row = lines.setdefault(
                got["line"],
                {"line": got["line"], "func": got["func"], "copied": 0, "calls": 0,
                 "copies": []},
            )  # fmt: skip
            row["copied"] += got["copied"]
            row["calls"] += got["calls"]
            row["copies"].append(got)
        volume: dict = {}
        for site in self.sites.values():
            volume[site["line"]] = volume.get(site["line"], 0) + site["volume"]
        memray = "memray" in self.backends()
        for line, row in lines.items():
            row["copies"].sort(key=lambda c: (-c["copied"], c["callable"]))
            row["volume"] = volume.get(line, 0) if memray else None
        return [lines[line] for line in sorted(lines)]

    def process_tests(self) -> list[dict]:
        """Per test the process backend saw: its counters, ``rss_growth`` (its resident
        high-water mark over its resident set at its start, None where either is absent)
        and ``memray``, the memray backend's ``test`` record of the same test (None
        without one)."""
        out = []
        for test, got in sorted(self.processes.items()):
            peak, start = got["rss_peak"], got["rss_start"]
            grown = (
                peak - start
                if isinstance(peak, int) and isinstance(start, int)
                else None
            )
            out.append({**got, "rss_growth": grown, "memray": self.tests.get(test)})
        return out

    def probed(self) -> list[dict]:
        """Per function and return position probed: its dtype and shape, the largest
        bytes, and its ``probe`` records (`records`), one per test, in file order."""
        by: dict = {}
        for record in self.probes:
            key = (record["func"], record["index"])
            got = by.get(key)
            if got is None:
                got = by[key] = {
                    "func": record["func"], "index": record["index"],
                    "dtype": record["dtype"], "shape": record["shape"], "bytes": 0,
                    "records": [],
                }  # fmt: skip
            got["bytes"] = max(got["bytes"], record["bytes"])
            got["records"].append(record)
        return [by[key] for key in sorted(by, key=lambda key: output_key(*key))]

    @property
    def floor(self) -> int:
        return max((h["floor"] for h in self.headers), default=0)

    def histogram(self, func: str, metric: str) -> Histogram:
        """`metric` of `func` over every input size."""
        out = Histogram()
        for hists in self.funcs.get(func, {}).get("sizes", {}).values():
            if metric in hists:
                out.merge(hists[metric])
        return out

    def scaling(self, func: str, metric: str = "excess", percentile: float = 100):
        """The log-log slope of `metric` against the input across `func`'s input-size
        buckets (least squares), or None with fewer than two buckets with an input."""
        points = []
        for at, hists in self.funcs.get(func, {}).get("sizes", {}).items():
            if not at or metric not in hists or not hists["input"].count:
                continue
            value = hists[metric].percentile(percentile)
            size = hists["input"].total / hists["input"].count
            if value and value > 0 and size > 0:
                points.append((math.log2(size), math.log2(value)))
        if len(points) < 2:
            return None
        mx = sum(x for x, _ in points) / len(points)
        my = sum(y for _, y in points) / len(points)
        den = sum((x - mx) ** 2 for x, _ in points)
        if not den:
            return None
        return sum((x - mx) * (y - my) for x, y in points) / den

    def functions(self, metric: str = "excess", percentile: float = 100) -> list[dict]:
        """Per function: calls over the floor, `metric` at `percentile` over every input
        size, its exact maximum and the test that set it, the scaling exponent, and the
        ratios docs/efficiency/memory.md names (None where the facts loaded cannot give them).

        ``volume`` and ``self_volume`` are memray's (inclusive and own bytes). The ratios
        join both backends' facts, of the same tests: ``amplification`` is the inclusive
        volume over the bytes of every call's inputs (``input``, summed), ``recycling`` the
        inclusive volume over every call's excess summed (``excess``). Each needs ``totals``
        (the tracemalloc survey) and a ``volume`` record (memray). Both are raw: a function
        handed no arrays has a tiny ``input`` and a huge amplification, which a policy
        floors (`policy.amplification`)."""
        out = []
        for func in sorted(set(self.funcs) | set(self.volumes)):
            got = self.funcs.get(func, {"calls": 0, "dropped": 0})
            hist = self.histogram(func, metric)
            volume = self.volumes.get(func)
            total = self.totals.get(func)
            calls, given, excess = total or (0, 0, 0)
            inclusive = volume["inclusive"] if volume else None
            out.append(
                {"func": func, "calls": got["calls"], "dropped": got["dropped"],
                 "metric": metric, "percentile": percentile,
                 "value": hist.percentile(percentile), "max": hist.high,
                 "max_test": hist.high_test, "scaling": self.scaling(func, metric),
                 "all_calls": calls or None, "volume": inclusive,
                 "input": given if total else None, "excess": excess if total else None,
                 "self_volume": volume["self"] if volume else None,
                 "allocations": volume["inclusive_allocations"] if volume else None,
                 "amplification": inclusive / given if volume and given else None,
                 "recycling": inclusive / excess if volume and excess > 0 else None}
            )  # fmt: skip
        return out

    def events(self, func: str | None = None) -> list[dict]:
        return [c for c in self.calls if func is None or c["func"] == func]


def _per_test(record: dict, tests: dict, apart: list, keys) -> None:
    """A per-test record into `tests` (node id -> record), the larger of each of `keys`
    kept for a test seen twice; a worker process's (it names its ``parent``) into `apart`.
    """
    if "parent" in record:
        apart.append(record)
    elif record["test"] in tests:
        _keep_larger(tests[record["test"]], record, keys)
    else:
        tests[record["test"]] = dict(record)


def _per_line(sites: dict, record: dict, keys) -> None:
    """A per-line, per-test record into `sites` ((line, test) -> record), the larger of
    each of `keys` kept for one seen twice."""
    key = (record["line"], record["test"])
    if key in sites:
        _keep_larger(sites[key], record, keys)
    else:
        sites[key] = dict(record)


def _lines(sites: dict, keys, by: str) -> list[dict]:
    """The records of `sites` ((line, test) -> record) merged per line over every test:
    each of `keys` summed (a ``max_`` one, the largest), and ``tests`` (test -> `by`).
    """
    lines: dict = {}
    for (line, test), got in sorted(sites.items()):
        row = lines.setdefault(
            line,
            {"line": line, "source": got["source"], "project": got["project"],
             **dict.fromkeys(keys, 0), "tests": {}},
        )  # fmt: skip
        for k in keys:
            row[k] = max(row[k], got[k]) if k.startswith("max_") else row[k] + got[k]
        row["tests"][test] = row["tests"].get(test, 0) + got[by]
    return [lines[line] for line in sorted(lines)]


def _keep_larger(held: dict, record: dict, keys) -> None:
    """Each of `keys` in `held` as the larger of its value and `record`'s; a number
    replaces an ``absent`` one."""
    for k in keys:
        new = number(record.get(k))
        if new is None:
            continue
        old = number(held.get(k))
        held[k] = new if old is None else max(old, new)


def _add_tests(held: dict, tests: dict) -> None:
    """Add a record's per-test counts (test -> bytes or calls) to those `held`."""
    for test, size in tests.items():
        held[test] = held.get(test, 0) + size


def _most(held, new, pick):
    """`pick` of two values, either of which may be None."""
    if held is None:
        return new
    return held if new is None else pick(held, new)


def widen(ranges: dict, size, low, high) -> None:
    """Widen ``ranges[size]``, a ``[least, greatest]`` value, to hold `low` and `high`."""
    held = ranges.get(size)
    ranges[size] = (
        [low, high] if held is None else [min(held[0], low), max(held[1], high)]
    )


def wider(one: str, other: str) -> str:
    """The narrowest of two dtypes (``dtype.str``) that holds the values of both, as numpy
    promotes them."""
    return np.promote_types(one, other).str


def _narrower(fits: str, dtype: str) -> bool:
    """Whether `fits` is narrower than `dtype`; never for a dtype numpy has not (a torch
    ``bfloat16``), whose values are not read."""
    try:
        return np.dtype(fits).itemsize < np.dtype(dtype).itemsize
    except TypeError:
        return False


def _joined(one: str, other: str) -> str:
    """Two comma-joined sets of names (devices, reasons) as one."""
    return ",".join(sorted({n for n in f"{one},{other}".split(",") if n}))


def load(paths, include=None) -> Facts:
    """`Facts` of one path or several, each possibly appended to by several workers: a
    ``run`` header starts each worker's records."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    facts = Facts()
    worker = -1
    for path in paths:
        for record in read_records(path):
            if record.get("kind") == "run":
                worker += 1
            if include is None or include(record):
                facts.add(record, max(worker, 0))
    return facts
