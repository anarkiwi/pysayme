"""Comparing runs' facts (docs/efficiency/memory.md#comparing-runs): `measures` flattens
loaded `pysayme.churn.Facts` to numbers, `noise` gives their run-to-run spread, and `diff`
the per-measure deltas between two runs, judging nothing."""

from __future__ import annotations

import string
from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .churn import Facts

#: Counts a memray ``test`` record holds.
TEST_COUNTS = ("volume", "mapped", "allocations", "peak", "outlived")
#: What `measures` compares of a ``gil`` record: additive times and counts, no ratio.
GIL_MEASURES = (
    "stalls", "stalled", "max_stall", "contended_stalled", "gil_waiting", "serialized"
)  # fmt: skip


def number(value):
    return (
        value
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else None
    )


def measures(facts: Facts) -> dict:
    """``(key, metric) -> number``: what `diff` and `noise` compare, one entry per fact
    that has a size, a count or a time. Keys name what they measure by kind (``function``,
    ``site``, ``test``, ``array``, ``replica``, ``retain``, ``process``, ``copy``, ``gil``,
    ``gil_site``, ``gil_wait_site``) and by the names the facts use (line keys keep their
    source hash, so they survive moved lines).
    """
    out: dict = {}
    for one in (_call_measures, _site_measures, _array_measures, _other_measures):
        for key, metric, value in one(facts):
            value = number(value)
            if value is not None:
                out[(key, metric)] = value
    return out


def _call_measures(facts: Facts):
    for func, got in facts.funcs.items():
        yield f"function {func}", "calls", got["calls"]
        for metric in ("excess", "over"):
            high = facts.histogram(func, metric).high
            yield f"function {func}", f"{metric}_max", high
    for func, (calls, given, excess) in facts.totals.items():
        yield f"function {func}", "all_calls", calls
        yield f"function {func}", "input", given
        yield f"function {func}", "excess_total", excess
    for func, got in facts.volumes.items():
        yield f"function {func}", "self_volume", got["self"]
        yield f"function {func}", "inclusive_volume", got["inclusive"]


def _site_key(site):
    within = f" -> {site['within']}" if site["within"] else ""
    return f"site {site['line']}{within}"


def _site_measures(facts: Facts):
    for site in facts.sites.values():
        key = _site_key(site)
        for metric in ("volume", "allocations", "mapped", "outlived"):
            yield key, metric, site[metric]
    for test, got in facts.tests.items():
        if got.get("tracked"):
            for metric in TEST_COUNTS:
                yield f"test {test}", metric, got[metric]


def position(index: int | str) -> str:
    """Bracketed numeric index or a container path."""
    return index if isinstance(index, str) else f"[{index}]"


def _array_measures(facts: Facts):
    for got in facts.arrays.values():
        key = f"array {got['func']}{position(got['index'])} {got['dtype']}"
        yield key, "calls", got["calls"]
        yield key, "bytes_max", got["bytes"].high
    for (func, at, held), got in facts.replicas.items():
        yield f"replica {func}{position(at)} <- {held}", "count", got["count"]
    for got in facts.retained.values():
        yield f"retain {got['func']}{got['where']}", "drag", got["drag"]


def _other_measures(facts: Facts):
    for row in facts.process_tests():
        for metric in ("minor_faults", "major_faults", "rss_growth"):
            yield f"process {row['test']}", metric, row[metric]
    for got in facts.copies.values():
        key = f"copy {got['line']} {got['callable']} {got['from']}->{got['to']}"
        yield key, "calls", got["calls"]
        yield key, "copied", got["copied"]
    for test, got in facts.gils.items():
        for metric in GIL_MEASURES:
            yield f"gil {test}", metric, got.get(metric)
    for kind, rows, metrics in (
        ("gil_site", facts.gil_lines(), ("count", "stalled", "max_stall")),
        ("gil_wait_site", facts.gil_wait_lines(), ("samples", "waited")),
    ):
        for row in rows:
            for metric in metrics:
                yield f"{kind} {row['line']}", metric, row[metric]


def _line(key):
    """The kind, path, line number and ``#digest context`` of a source line's key, or None."""
    kind, _, place = key.partition(" ")
    if kind not in ("site", "copy", "gil_site", "gil_wait_site"):
        return None
    at = place.find(":", 1)
    while at > 0:
        line, _, context = place[at + 1 :].partition("#")
        digest = context.partition(" ")[0]
        if line.isdecimal() and digest and not digest.strip(string.hexdigits):
            return kind, place[:at], int(line), context
        at = place.find(":", at + 1)
    return None


def _identities(keys):
    """Rank identical source lines numerically within their path and measurement context."""
    groups = defaultdict(list)
    identities = {}
    for key in keys:
        found = _line(key)
        if found is None:
            identities[key] = key
        else:
            kind, path, line, context = found
            groups[kind, path, context].append((line, key))
    for group, occurrences in groups.items():
        for rank, (_, key) in enumerate(sorted(occurrences)):
            identities[key] = (group, rank)
    return identities


def _aligned(runs):
    """Match measurements across runs, preferring names from the first run with a value."""
    series = {}
    for index, facts in enumerate(runs):
        values = measures(facts)
        keys = values.keys() | facts.noise.keys()
        identities = _identities({key for key, _ in keys})
        for key, metric in keys:
            group = series.setdefault((identities[key], metric), {})
            group[index] = (key, values.get((key, metric)))
    for (_, metric), group in series.items():
        key = next((k for k, value in group.values() if value is not None), None)
        if key is not None:
            yield (key, metric), group


def noise(runs: list) -> list[dict]:
    """The spread of each measure over `runs` (`Facts` of the same tests run again): a
    ``noise_run`` record (how many runs, how many measures), then a ``noise`` record per
    measure that differed (its least and greatest value, a run without it counting 0).
    A measure with no ``noise`` record was the same in every run."""
    seen = sorted(_aligned(runs), key=lambda row: row[0])
    out = [{"kind": "noise_run", "runs": len(runs), "measures": len(seen)}]
    for (key, metric), group in seen:
        values = [value for _, value in group.values() if value is not None]
        if len(values) < len(runs):
            values.append(0)
        low, high = min(values), max(values)
        if high != low:
            out.append(
                {"kind": "noise", "key": key, "metric": metric, "runs": len(runs),
                 "min": low, "max": high, "spread": high - low}
            )  # fmt: skip
    return out


def _spread(facts: Facts, key) -> float | None:
    """Return the run-to-run spread, zero for stable values or None without repeat runs."""
    got = facts.noise.get(key)
    if got is not None:
        return got["spread"]
    return 0 if facts.noise_runs else None


def _measured_delta(a, b, key, metric, left, right, one, two):
    after = _spread(b, (right, metric))
    spreads = [s for s in (_spread(a, (left, metric)), after) if s is not None]
    row = delta_row(key, metric, one, two, max(spreads, default=None))
    maximum = a.noise.get((left, metric), {}).get("max")
    if maximum is not None and one is not None:
        row["baseline_max"] = max(one, maximum)
        if after:
            row["after_noise"] = after
    return row


def test_peaks(a: Facts, b: Facts, keys):
    """Compare selected tracked tests without aligning unrelated allocation sites."""
    for key in keys:
        test = key.removeprefix("test ")
        left, right = a.tests.get(test, {}), b.tests.get(test, {})
        if left.get("tracked") and right.get("tracked"):
            one, two = number(left.get("peak")), number(right.get("peak"))
            if one is not None and two is not None:
                yield _measured_delta(a, b, key, "peak", key, key, one, two)


def diff(a: Facts, b: Facts, everything: bool = False) -> list[dict]:
    """``delta`` records, one per measure that differs between `a` and `b` (every measure
    with `everything`): its value in each (None where absent), ``delta`` (``b - a``, an
    absent value counting 0), ``ratio`` (``b / a``, None without both or with ``a`` 0), and
    ``noise``, the larger available spread (None without repeat runs),
    with ``within_noise`` (``|delta| <= noise``; None without a noise estimate).
    ``baseline_max`` gives the greatest baseline value for the gate.
    ``after_noise`` gives the spread across repeats of the later run."""
    out = []
    sites = {_site_key(site): site for site in b.sites.values()}
    for (key, metric), group in sorted(_aligned((b, a)), key=lambda row: row[0]):
        left, one = group.get(1, (None, None))
        right, two = group.get(0, (None, None))
        delta = (two or 0) - (one or 0)
        if not delta and not everything:
            continue
        row = _measured_delta(a, b, key, metric, left, right, one, two)
        if two is not None and key in sites:
            site = sites[key]
            row.update(func=site["func"], tests=sorted(site["tests"].keys() - {"..."}))
        out.append(row)
    return out


def delta_row(key: str, metric: str, one, two, spread=None) -> dict:
    """The ``delta`` record of one measure, `one` before and `two` after (None where
    absent), with run-to-run `spread` (None: not measured); see `diff`."""
    delta = (two or 0) - (one or 0)
    return {
        "kind": "delta", "key": key, "metric": metric, "a": one, "b": two,
        "delta": delta, "ratio": two / one if one and two is not None else None,
        "noise": spread,
        "within_noise": None if spread is None else abs(delta) <= spread,
    }  # fmt: skip
