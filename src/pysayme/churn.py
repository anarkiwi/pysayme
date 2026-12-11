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

`load` merges any number of files (and the workers in each) into `Facts`. Judgements,
rankings and exit codes are a policy's (`pysayme.policy`), never this module's.
"""

from __future__ import annotations

import hashlib
import json
import linecache
import math
import platform
from pathlib import Path

SCHEMA = 1
BACKEND = "tracemalloc"
#: Metrics a ``function`` record keeps a histogram of, per input-size bucket.
METRICS = ("excess", "over", "kept", "input", "result")
#: What the tracemalloc backend can say of each metric in docs/churn.md.
EXACTNESS = {
    "peak": "exact",  # `excess`: the high-water mark above the call's start
    "over": "exact",
    "kept": "exact",  # less the arrays only the returning frame held
    "input": "exact",  # arrays of any array-API library, in containers and fields
    "result": "exact",
    "volume": "absent",
    "allocations": "absent",
    "lifetime": "absent",
    "byte_seconds": "absent",
}
#: Fields of a ``call`` record.
CALL_FIELDS = (
    "func", "test", "excess", "over", "given", "made", "kept", "within",
    "first_at_size", "later", "imported", "seq",
)  # fmt: skip
#: Call records kept per function and process: every first call at an input size (up to
#: ``firsts``, as many input sizes as ``sizes`` remembers), every call that imported a
#: module (up to ``imported``), and of the rest the one with the most ``over`` and, per
#: power of two of ``over``, the one with the most ``over`` for its size.
CAPS = {
    "sizes": 1024,
    "firsts": 64,
    "imported": 64,
    "ordinary": "max over; max ratio per 2^k over",
}
#: The floor of the size a call's memory is compared with (`ratio`).
RATIO_FLOOR = 1 << 16


def versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ("numpy", "scipy"):
        try:
            module = __import__(name)
        except ImportError:
            continue
        out[name] = getattr(module, "__version__", "?")
    return out


def header(floor: int, tool: str) -> dict:
    return {
        "kind": "run", "schema": SCHEMA, "tool": tool, "versions": versions(),
        "backend": BACKEND, "floor": floor, "caps": CAPS, "exactness": EXACTNESS,
        "metrics": list(METRICS),
    }  # fmt: skip


def line_key(filename: str, lineno: int, shown: str) -> str:
    """``shown:lineno#hash``: a line, and a short hash of its stripped source, so two runs
    can be compared across edits that move it without changing it."""
    text = linecache.getline(filename, lineno).strip()
    digest = hashlib.blake2b(text.encode(), digest_size=4).hexdigest()
    return f"{shown}#{digest}"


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
        """The upper edge of the bin holding the `p`-th percentile; the exact extremes at
        0 and 100. None when empty."""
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
        self.seq = 0

    def _func(self, func: str) -> dict:
        got = self.funcs.get(func)
        if got is None:
            got = self.funcs[func] = {
                "calls": 0, "dropped": 0, "sizes": {}, "seen": set(), "firsts": [],
                "imported": [], "most": None, "steep": {},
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
        first = call["given"] not in got["seen"] and len(got["seen"]) < CAPS["sizes"]
        if first:
            got["seen"].add(call["given"])
        call["first_at_size"] = first
        if first and len(got["firsts"]) < CAPS["firsts"]:
            call["later"] = math.inf
            got["firsts"].append(call)
        elif call["imported"] and len(got["imported"]) < CAPS["imported"]:
            got["imported"].append(call)
        else:
            if first or call["imported"]:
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
        got = self.funcs.get(func)
        if got is not None:
            for first in got["firsts"]:
                if given >= first["given"] and excess < first["later"]:
                    first["later"] = excess

    def lines(self, tool: str, touched=()) -> list[dict]:
        out = [header(self.floor, tool)]
        for func, got in self.funcs.items():
            out.append(
                {"kind": "function", "func": func, "calls": got["calls"],
                 "dropped": got["dropped"],
                 "sizes": {str(at): {m: h.to_json() for m, h in hists.items()}
                           for at, hists in sorted(got["sizes"].items())}}
            )  # fmt: skip
            kept = {id(c): c for c in got["firsts"] + got["imported"]}
            for one in [got["most"], *got["steep"].values()]:
                if one is not None:
                    kept[id(one)] = one
            for call in sorted(kept.values(), key=lambda c: c["seq"]):
                later = call["later"]
                row = {"kind": "call", **{k: call[k] for k in CALL_FIELDS}}
                row["later"] = None if later is None or later == math.inf else later
                out.append(row)
        return out + list(touched)


# -- reading ---------------------------------------------------------------------------------


class Facts:
    """The records of one or more facts files, merged: `headers`, `funcs` (function ->
    calls, dropped and per-bucket histograms, summed over processes), `calls` (every call
    record, in file order, each with the ``worker`` it came from) and `touched`."""

    def __init__(self):
        self.headers: list = []
        self.funcs: dict = {}
        self.calls: list = []
        self.touched: list = []

    def add(self, record: dict, worker: int) -> None:
        kind = record.get("kind")
        if kind == "run":
            if record.get("schema") != SCHEMA:
                raise ValueError(f"facts schema {record.get('schema')}, not {SCHEMA}")
            self.headers.append(record)
        elif kind == "function":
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
        elif kind == "call":
            self.calls.append({**record, "worker": worker})
        elif kind == "tracemalloc":
            self.touched.append(record)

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
        ratios docs/churn.md names (None where this backend cannot measure them)."""
        out = []
        for func, got in sorted(self.funcs.items()):
            hist = self.histogram(func, metric)
            out.append(
                {"func": func, "calls": got["calls"], "dropped": got["dropped"],
                 "metric": metric, "percentile": percentile,
                 "value": hist.percentile(percentile), "max": hist.high,
                 "max_test": hist.high_test, "scaling": self.scaling(func, metric),
                 "amplification": None, "recycling": None}
            )  # fmt: skip
        return out

    def events(self, func: str | None = None) -> list[dict]:
        return [c for c in self.calls if func is None or c["func"] == func]


def load(paths) -> Facts:
    """`Facts` of one path or several, each possibly appended to by several workers: a
    ``run`` header starts each worker's records."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    facts = Facts()
    worker = -1
    for path in paths:
        try:
            text = Path(path).read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("kind") == "run":
                worker += 1
            facts.add(record, max(worker, 0))
    return facts
