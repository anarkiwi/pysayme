"""Comparing runs' facts (docs/efficiency/memory.md#comparing-runs): `measures` flattens
loaded `pysayme.churn.Facts` to numbers, `noise` gives their run-to-run spread, and `diff`
the per-measure deltas between two runs, judging nothing."""

from __future__ import annotations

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


def _site_measures(facts: Facts):
    for site in facts.sites.values():
        within = f" -> {site['within']}" if site["within"] else ""
        for metric in ("volume", "allocations", "mapped", "outlived"):
            yield f"site {site['line']}{within}", metric, site[metric]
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


def noise(runs: list) -> list[dict]:
    """The spread of each measure over `runs` (`Facts` of the same tests run again): a
    ``noise_run`` record (how many runs, how many measures), then a ``noise`` record per
    measure that differed (its least and greatest value, a run without it counting 0).
    A measure with no ``noise`` record was the same in every run."""
    seen = [measures(one) for one in runs]
    keys = sorted(set().union(*seen)) if seen else []
    out = [{"kind": "noise_run", "runs": len(runs), "measures": len(keys)}]
    for key, metric in keys:
        values = [one.get((key, metric), 0) for one in seen]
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


def diff(a: Facts, b: Facts, everything: bool = False) -> list[dict]:
    """``delta`` records, one per measure that differs between `a` and `b` (every measure
    with `everything`): its value in each (None where absent), ``delta`` (``b - a``, an
    absent value counting 0), ``ratio`` (``b / a``, None without both or with ``a`` 0), and
    ``noise``, the larger available spread (None without repeat runs),
    with ``within_noise`` (``|delta| <= noise``; None without a noise estimate)."""
    left, right = measures(a), measures(b)
    out = []
    for key, metric in sorted(set(left) | set(right)):
        one, two = left.get((key, metric)), right.get((key, metric))
        delta = (two or 0) - (one or 0)
        if not delta and not everything:
            continue
        spreads = [
            s for s in (_spread(a, (key, metric)), _spread(b, (key, metric)))
            if s is not None
        ]  # fmt: skip
        out.append(delta_row(key, metric, one, two, max(spreads) if spreads else None))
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
