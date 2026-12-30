"""The default policy over memory facts (`pysayme.churn`): what ``pysayme peak`` ranks,
what it leaves out as a one-time cost, and which tests it names.

A policy reads a loaded `churn.Facts` and nothing else. Its settings (`Policy`) can be
given in a TOML file (`read_policy`); a consumer who wants other rules writes them against
`churn.load` the same way.

The rules:

- **Ranking.** Per function, one call: the one with the most ``over`` (``by = "bytes"``)
  or the most ``over`` for its size (``by = "ratio"``, `churn.ratio`), among the calls not
  left out, at least `min-bytes` over. A call whose peak was reached inside a callee is
  listed under the callee (``callers``), not ranked apart.
- **One-time costs.** Left out, unless ``include-first-calls``: a first call at its input
  size that a later call with an input at least as large held under `ONCE` of, and that
  left at least `ONCE` of the difference allocated when it returned. Left out, unless
  ``include-imports``: a call that imported a module and left at least `ONCE` of its peak
  allocated.
- **Notes.** The functions with one-time costs of at least `min-bytes`, the largest
  first, and the tests that drove ``tracemalloc`` themselves.
- **Churn** (memray facts). The project lines that allocated the most (``churn-by``:
  ``volume``, ``allocations``, ``outlived`` or ``mapped``), at least `churn-min-bytes` of
  heap volume, `churn-top` of them; lines in tests or outside the project are left out
  unless ``include-test-lines``. And the functions that allocated the most
  (``churn-functions-by``): by their own volume (``self``), with their callees
  (``inclusive``), or for what they were handed (``amplification``, when the tracemalloc
  survey's facts of the same tests are loaded too). Amplification counts every call as
  handed at least `churn-input-floor` bytes, so a function handed no arrays (a path, a
  count, a generator) is not ranked by a near-zero denominator.
- **Returned arrays** (the arrays backend's facts), each at least `arrays-min-bytes`, the
  largest first, `arrays-top` of each: arrays whose values fit a narrower dtype on every
  return (unless every return's dtype was one the function was handed); arrays constant
  along an axis, or everywhere, on every return (a broadcast made real); arrays that
  repeat the values of a live array another call returned; and views shown to be the only
  holders of a buffer at least `arrays-retain-ratio` times their size. Advice only.
- **Probe outcomes** (the probes backend's facts), each array at least `probes-min-bytes`,
  the largest first, `probes-top` of each, and only from tests where something project code
  returned after it could have changed: arrays that changed nothing under every fill in
  every test they were probed in (``void``); halves along an axis that changed nothing
  (``partial``); and ``float64`` arrays whose rounding through ``float32`` left every
  non-float value and the outcome as they were in every test (``precision``: the tests ask
  no more, which may be their blind spot). Advice only.
- **Tests' process counters** (the process backend's facts): the `process-top` tests with
  the most `process-by`: resident growth (the high-water mark over the start), minor or
  major page faults, or malloc arena growth; joined with the memray backend's test
  record where it was loaded too. Advice only.
- **Copies and conversions** (the copies backend's facts): the `copies-top` project lines
  whose calls to numpy's copying and converting callables left the most bytes held, at
  least `copies-min-bytes` over the run, with memray's volume at the same line where it
  was loaded too. Advice only.
- **GIL stalls** (the gil backend's facts): the `gil-top` tests and lines with the most
  time stalled on a held GIL, at least `gil-min-ms` of it; and the `gil-top` tests and
  lines with the most thread time waiting for the GIL, at least `gil-min-ms` of it.
  Advice only.
- **What the GIL costs** (`gil_cost`, the gil backend's facts of GIL and free-threaded
  runs): the tests with the largest wall-time change. Advice only.
- **Regressions** (`regressions`, over `churn.diff`'s ``delta`` rows): a measure shared
  between runs that grew outside measured noise by at least `gate-ratio` times
  (growth from zero meets any ratio) and by at
  least `gate-min-bytes` (`gate-min-count` for a metric that counts, `churn.COUNT_METRICS`;
  `gate-min-seconds` for one in seconds, `churn.TIME_METRICS`).
  ``gate-metrics`` sets a ``ratio`` and ``floor`` per metric; the metrics in
  ``gate-ignore`` and allocation sites are diagnostic only.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, replace
from typing import NamedTuple

import numpy as np

from . import churn
from .churn import mb
from .trace import plural

#: A first call is a one-time cost when a later call as large held less than this share of
#: its excess, and at least this share of the difference stayed allocated.
ONCE = 0.5
RANKS = ("ratio", "bytes")
CHURN = ("volume", "allocations", "outlived", "mapped")
FUNCTIONS_BY = ("self", "inclusive", "amplification")
PROCESS_BY = ("rss_growth", "minor_faults", "major_faults", "arena_grown")
#: The least input bytes a call counts as handed, for amplification (as `churn.ratio`).
INPUT_FLOOR = churn.RATIO_FLOOR
MIN_BYTES = 1 << 20
#: Heap bytes a line must allocate over the run to be ranked by churn.
CHURN_MIN_BYTES = 16 << 20
#: A view must be the only holder of a buffer this many times its size to be named.
RETAIN_RATIO = 4
#: Bytes an array probed must hold to be named.
PROBES_MIN_BYTES = 1 << 16
#: A regression: the least growth, as a ratio and in bytes or counts.
GATE_RATIO, GATE_MIN_BYTES, GATE_MIN_COUNT = 1.1, 1 << 20, 1000
#: A regression of a measure in seconds: the least growth.
GATE_MIN_SECONDS = 0.1
#: Milliseconds stalled a test or line must reach to be named.
GIL_MIN_MS = 20.0
#: Metrics a regression is never named for: what the tests asked of the code, not what
#: it cost.
GATE_IGNORE = ("calls", "all_calls", "input")
#: The settings a ``gate-metrics`` entry may give.
GATE_LIMITS = ("ratio", "floor")
#: Sites that are no project line.
NOT_PROJECT = ("(test)", "(other)")
#: The verdicts' gate keys, by the backend whose facts judge them.
NARROW, REPLICA, BROADCAST, RETAIN = "narrow:", "replica:", "broadcast:", "retain:"
VOID, PARTIAL, PRECISION = "void:", "partial:", "precision:"
COPY_KEYS = {"ndarray.astype": "astype:", "numpy.array": "array:"}
KEYS = {
    "arrays": (NARROW, REPLICA, BROADCAST, RETAIN),
    "probes": (VOID, PARTIAL),
    "copies": tuple(COPY_KEYS.values()),
}
#: Bytes a narrowing, replica or broadcast must hold to be a finding.
MEMORY_MIN_BYTES = 4096
#: Returns longer than one along an axis a broadcast must hold at.
BROADCAST_CALLS = 2
#: A float alphabet: at most this many distinct values, each recurring this many times.
ALPHABET_DISTINCT, ALPHABET_REUSE = 256, 8
#: Element counts an integer range must hold at, without its largest magnitude growing.
NARROW_SIZES = 2
#: Why a narrowing is a finding.
STRUCTURAL, ALPHABET, FIXED = "structural", "alphabet", "fixed range"


@dataclass(frozen=True)
class Policy:
    """The default policy's settings; a TOML file names them with hyphens."""

    min_bytes: int = MIN_BYTES
    by: str = "ratio"
    top: int = 10
    include_first_calls: bool = False
    include_imports: bool = False
    churn_by: str = "volume"
    churn_top: int = 10
    churn_min_bytes: int = CHURN_MIN_BYTES
    include_test_lines: bool = False
    churn_functions_by: str = "self"
    churn_input_floor: int = INPUT_FLOOR
    arrays_min_bytes: int = MIN_BYTES
    arrays_top: int = 10
    arrays_retain_ratio: float = RETAIN_RATIO
    probes_min_bytes: int = PROBES_MIN_BYTES
    probes_top: int = 10
    process_by: str = "rss_growth"
    process_top: int = 10
    copies_min_bytes: int = CHURN_MIN_BYTES
    copies_top: int = 10
    gil_min_ms: float = GIL_MIN_MS
    gil_top: int = 10
    gate_ratio: float = GATE_RATIO
    gate_min_bytes: int = GATE_MIN_BYTES
    gate_min_count: int = GATE_MIN_COUNT
    gate_min_seconds: float = GATE_MIN_SECONDS
    gate_metrics: dict = field(default_factory=dict)
    gate_ignore: tuple = GATE_IGNORE
    memory_min_bytes: int = MEMORY_MIN_BYTES
    broadcast_calls: int = BROADCAST_CALLS
    alphabet_distinct: int = ALPHABET_DISTINCT
    alphabet_reuse: int = ALPHABET_REUSE
    narrow_sizes: int = NARROW_SIZES
    notes_top: int = 10

    def but(self, **changes) -> "Policy":
        """This policy with the changes that are not None."""
        return replace(self, **{k: v for k, v in changes.items() if v is not None})


def read_policy(path=None) -> Policy:
    """`Policy` from a TOML file's top level (or its ``[policy]`` table); the defaults
    without one. An unknown key is an error, so a misspelt override is not silently
    dropped."""
    if path is None:
        return Policy()
    with open(path, "rb") as f:
        doc = tomllib.load(f)
    doc = doc.get("policy", doc)
    names = {f.name.replace("_", "-"): f.name for f in fields(Policy)}
    unknown = set(doc) - set(names)
    if unknown:
        raise ValueError(f"unknown policy keys: {', '.join(sorted(unknown))}")
    policy = Policy(**{names[k]: v for k, v in doc.items()})
    for metric, limits in policy.gate_metrics.items():
        if not isinstance(limits, dict) or set(limits) - set(GATE_LIMITS):
            raise ValueError(
                f"policy gate-metrics.{metric}: a table of {', '.join(GATE_LIMITS)}"
            )
    if policy.narrow_sizes < 2:
        raise ValueError(f"policy narrow-sizes = {policy.narrow_sizes}: at least 2")
    if policy.by not in RANKS:
        raise ValueError(f"policy by = {policy.by!r}: one of {', '.join(RANKS)}")
    for key, allowed in (
        ("churn_by", CHURN),
        ("churn_functions_by", FUNCTIONS_BY),
        ("process_by", PROCESS_BY),
    ):
        if getattr(policy, key) not in allowed:
            raise ValueError(
                f"policy {key.replace('_', '-')} = {getattr(policy, key)!r}: "
                f"one of {', '.join(allowed)}"
            )
    return policy


def once_bytes(call: dict, policy: Policy) -> int | None:
    """The bytes a call paid once, if the policy leaves it out as a one-time cost."""
    if call["imported"] and not policy.include_imports:
        if call["kept"] >= ONCE * call["excess"]:
            return call["kept"]
    if call["first_at_size"] and not policy.include_first_calls:
        later = call.get("later")
        if later is not None:
            drop = call["excess"] - later
            if drop > (1 - ONCE) * call["excess"] and call["kept"] >= ONCE * drop:
                return drop
    return None


def _rank_key(policy: Policy) -> str:
    """The call field `policy.by` ranks calls on."""
    return "over" if policy.by == "bytes" else "ratio"


def _row(func: str, calls: int) -> dict:
    """A `fold` row of `func`, with `calls` calls, before any call is kept."""
    return {
        "func": func,
        "calls": calls,
        "once": 0,
        "once_bytes": 0,
        "once_test": "-",
        "call": None,
    }


def fold(facts: churn.Facts, policy: Policy = Policy()) -> dict:
    """``func -> row``: the call kept for ranking (its fields and `churn.ratio`), with
    the function's calls over the floor and its one-time costs (``once``, the largest's
    bytes and test). A function every call of which was left out has no call fields."""
    key = _rank_key(policy)
    out: dict = {func: _row(func, got["calls"]) for func, got in facts.funcs.items()}
    # Firsts after the rest, as the survey once offered them: a tie keeps the earlier.
    order = sorted(
        facts.calls, key=lambda c: (c["first_at_size"], c["worker"], c["seq"])
    )
    for call in order:
        row = out.setdefault(call["func"], _row(call["func"], 0))
        paid = once_bytes(call, policy)
        if paid is not None:
            row["once"] += 1
            if paid > row["once_bytes"]:
                row["once_bytes"], row["once_test"] = paid, call["test"]
            continue
        if not policy.include_imports and (
            call.get("startup") or call["func"].endswith(":<module>")
        ):
            continue
        one = {k: call[k] for k in churn.CALL_FIELDS if k != "func"}
        one["ratio"] = churn.ratio(call)
        if key == "ratio" and call["over"] < policy.min_bytes:
            continue
        held = row["call"]
        if held is None or one[key] > held[key]:
            row["call"] = one
    return {
        func: {**row.pop("call"), **row} if row["call"] else row
        for func, row in out.items()
    }


def _deepest(func, folded) -> str:
    """The function a call's peak was reached inside, following ``within`` down."""
    seen = {func}
    while True:
        within = (folded.get(func) or {}).get("within")
        if not within or within in seen or within not in folded:
            return func
        seen.add(within)
        func = within


def ranked(facts: churn.Facts, policy: Policy = Policy()) -> list[dict]:
    """The calls ranked, the largest first, `policy.top` of them (all with 0)."""
    folded = {f: r for f, r in fold(facts, policy).items() if "over" in r}
    callers: dict = {}
    for func, row in folded.items():
        if row.get("within"):
            callers.setdefault(_deepest(func, folded), []).append(func)
    rows = [
        {**r, "callers": sorted(callers.get(r["func"], ()))}
        for r in folded.values()
        if r["over"] >= policy.min_bytes and not r.get("within")
    ]
    key = _rank_key(policy)
    rows.sort(key=lambda r: (-r[key], r["func"]))
    return _top(rows, policy.top)


def once(facts: churn.Facts, policy: Policy = Policy()) -> list[dict]:
    """The functions with one-time costs of at least `policy.min_bytes`, the largest
    first."""
    rows = [
        r for r in fold(facts, policy).values()
        if r["once"] and r["once_bytes"] >= policy.min_bytes
    ]  # fmt: skip
    return sorted(rows, key=lambda r: (-r["once_bytes"], r["func"]))


def touched(facts: churn.Facts) -> list[dict]:
    """The tests that started, stopped, cleared or reset ``tracemalloc`` themselves."""
    return list(facts.touched)


def _rankable(row, policy):
    return policy.include_imports or not row["func"].endswith((":<module>", ":<jit>"))


def churn_lines(facts: churn.Facts, policy: Policy = Policy()) -> list[dict]:
    """The lines that allocated the most, by `policy.churn_by`, the largest first: each
    site's counts, the mean allocation, the median lifetime (allocation-clock bytes), the
    share freed within its test, and the test that allocated the most there."""
    rows = []
    for site in facts.sites.values():
        if site["line"] in NOT_PROJECT and not policy.include_test_lines:
            continue
        if not _rankable(site, policy) or site["volume"] < policy.churn_min_bytes:
            continue
        made = site["volume"] + site["mapped"]
        tests = {t: v for t, v in site["tests"].items() if t != "..."}
        top = max(tests.items(), key=lambda t: (t[1], t[0]), default=("-", 0))
        rows.append(
            {**{k: site[k] for k in ("line", "within", "func") + churn.SITE_SUMS},
             "mean": made / site["allocations"] if site["allocations"] else 0,
             "lifetime": site["lifetime"].percentile(50),
             "freed_share": site["freed"] / made if made else None,
             "test": top[0], "test_volume": top[1]}
        )  # fmt: skip
    rows.sort(key=lambda r: (-r[policy.churn_by], r["line"], r["within"]))
    return _top(rows, policy.churn_top)


def amplification(row: dict, policy: Policy = Policy()) -> float | None:
    """A function's inclusive volume over its inputs, every call counted as handed at
    least `policy.churn_input_floor` bytes; None without both backends' facts."""
    if not row["volume"] or not row["all_calls"] or row["input"] is None:
        return None
    return row["volume"] / max(
        row["input"], row["all_calls"] * policy.churn_input_floor
    )


def churn_functions(facts: churn.Facts, policy: Policy = Policy()) -> list[dict]:
    """The project functions that allocated the most, by `policy.churn_functions_by`, with
    at least `policy.churn_min_bytes` of inclusive volume; each row as
    `churn.Facts.functions` gives it, with ``amplified``, its floored `amplification`.
    """
    rows = [
        {**r, "amplified": amplification(r, policy)} for r in facts.functions()
        if _rankable(r, policy) and r["volume"] is not None
        and r["volume"] >= policy.churn_min_bytes
    ]  # fmt: skip
    by = {"self": "self_volume", "inclusive": "volume", "amplification": "amplified"}
    key = by[policy.churn_functions_by]
    rows.sort(key=lambda r: (-(r[key] or 0), -r["volume"], r["func"]))
    return _top(rows, policy.churn_top)


def temporary_churn(facts: churn.Facts, policy: Policy = Policy()) -> list[dict]:
    """Functions with high allocation volume relative to their observed peak excess.

    This is a candidate signal for repeatedly created, short-lived temporaries; the
    available peak is per function, so a site is shown as context rather than attribution.
    """
    rows = []
    for row in facts.functions(metric="excess"):
        peak, volume = row["max"], row["self_volume"]
        if (
            not _rankable(row, policy)
            or peak is None
            or peak <= 0
            or volume is None
            or volume < policy.churn_min_bytes
        ):
            continue
        sites = [
            site
            for site in facts.sites.values()
            if site["func"] == row["func"]
            and site["volume"]
            and (policy.include_test_lines or site["line"] not in NOT_PROJECT)
        ]
        site = max(sites, key=lambda item: (item["volume"], item["line"]), default=None)
        rows.append(
            {
                **row,
                "temporary_ratio": volume / peak,
                "site": site["line"] if site else None,
                "site_volume": site["volume"] if site else None,
            }
        )
    rows.sort(key=lambda row: (-row["temporary_ratio"], -row["volume"], row["func"]))
    return _top(rows, policy.churn_top)


def _top(rows: list, top: int) -> list:
    return rows[:top] if top else rows


def returned_arrays(facts: churn.Facts, policy: Policy = Policy()) -> dict:
    """The arrays backend's facts through the policy: ``narrow``, ``constant``,
    ``replicas`` and ``retained`` rows, each the largest first. A returned-array row is
    `churn.Facts.returned`'s; a replica row names the function, position and the earlier
    function; a retained row is the ``retain`` fact."""
    rows = [
        r for r in facts.returned() if (r["bytes"].high or 0) >= policy.arrays_min_bytes
    ]
    rows.sort(key=lambda r: (-r["bytes"].high, churn.output_key(r["func"], r["index"])))
    narrow = [r for r in rows if r["narrower"] and r["inherited"] < r["calls"]]
    constant = [r for r in rows if r["constant_axes"] or r["constant"] == r["calls"]]
    replicas = [
        {"func": func, "index": at, "held": held, **got}
        for (func, at, held), got in facts.replicas.items()
        if got["bytes"] >= policy.arrays_min_bytes
    ]
    replicas.sort(
        key=lambda r: (
            -r["bytes"] * r["count"],
            churn.output_key(r["func"], r["index"]),
        )
    )
    retained = [
        r for r in facts.retained.values()
        if r["held"] and r["root"] >= policy.arrays_min_bytes
        and (r["ratio"] or 0) >= policy.arrays_retain_ratio
    ]  # fmt: skip
    retained.sort(key=lambda r: (-r["drag"], r["func"], r["where"]))
    top = policy.arrays_top
    return {
        "narrow": _top(narrow, top), "constant": _top(constant, top),
        "replicas": _top(replicas, top), "retained": _top(retained, top),
    }  # fmt: skip


def _probe_rows(facts: churn.Facts, min_bytes: int) -> tuple[list, list, list]:
    """The probe rules' ``void``, ``partial`` and ``precision`` rows over arrays of at
    least `min_bytes`, each the largest first."""
    void, partial, precision = [], [], []
    for got in facts.probed():
        rs = [r for r in got["records"] if r["applied"]]
        if got["bytes"] < min_bytes or not rs:
            continue
        row = {**got, "tests": len(rs)}
        if all(r["void"] and r["downstream"] for r in rs):
            void.append(row)
            continue
        halves = set.intersection(
            *({h for h, same in r["halves"].items() if same} for r in rs)
        )
        if all(r["downstream"] for r in rs):
            partial += [{**row, "half": half} for half in sorted(halves)]
        if all(r["round"] and r["decisions"] for r in rs):
            precision.append(row)
    return (
        sorted(void, key=_largest),
        sorted(partial, key=_largest),
        sorted(precision, key=_largest),
    )


def probe_outcomes(facts: churn.Facts, policy: Policy = Policy()) -> dict:
    """The probes backend's facts through the policy: ``void``, ``partial`` and
    ``precision`` rows, the largest first, and ``skipped`` (the tests left out, and why).
    Each row is a `churn.Facts.probed` entry with ``tests`` (how many it held in);
    ``partial`` rows name the ``half`` (``axis:lo`` or ``axis:hi``)."""
    void, partial, precision = _probe_rows(facts, policy.probes_min_bytes)
    top = policy.probes_top
    return {
        "void": _top(void, top),
        "partial": _top(partial, top),
        "precision": _top(precision, top),
        "skipped": list(facts.skipped),
    }


def _largest(row: dict) -> tuple:
    return (-row["bytes"], churn.output_key(row["func"], row["index"]))


def process_tests(facts: churn.Facts, policy: Policy = Policy()) -> list[dict]:
    """The tests with the most `policy.process_by`, the largest first, as
    `churn.Facts.process_tests` gives them, with ``arena_grown`` lifted from ``malloc``.
    A test whose counter is absent is left out."""
    rows = []
    for row in facts.process_tests():
        malloc = row["malloc"] if isinstance(row["malloc"], dict) else {}
        grown = malloc.get("arena_grown")
        row = {**row, "arena_grown": grown if isinstance(grown, int) else None}
        if row[policy.process_by] is not None:
            rows.append(row)
    rows.sort(key=lambda r: (-r[policy.process_by], r["test"]))
    return _top(rows, policy.process_top)


def copy_lines(facts: churn.Facts, policy: Policy = Policy()) -> list[dict]:
    """The project lines whose copies and conversions left the most bytes held, at least
    `policy.copies_min_bytes`, the largest first, as `churn.Facts.copy_lines` gives
    them."""
    rows = [r for r in facts.copy_lines() if r["copied"] >= policy.copies_min_bytes]
    rows.sort(key=lambda r: (-r["copied"], r["line"]))
    return _top(rows, policy.copies_top)


def gil_tests(facts: churn.Facts, policy: Policy = Policy()) -> list[dict]:
    """The tests that stalled longest on a held GIL, at least `policy.gil_min_ms`, the
    longest first; tests run without a GIL (stalls ``absent``) are left out."""
    return _longest(_measured(facts, "stalled"), "test", "stalled", policy)


def gil_sites(facts: churn.Facts, policy: Policy = Policy()) -> list[dict]:
    """The lines stalls were charged to most, at least `policy.gil_min_ms` over every
    test, the longest first, as `churn.Facts.gil_lines` gives them."""
    return _longest(facts.gil_lines(), "line", "stalled", policy)


def gil_waiting(facts: churn.Facts, policy: Policy = Policy()) -> list[dict]:
    """The tests whose threads waited longest for the GIL (thread-seconds), at least
    `policy.gil_min_ms`, the longest first; tests not sampled are left out."""
    return _longest(_measured(facts, "gil_waiting"), "test", "gil_waiting", policy)


def gil_wait_sites(facts: churn.Facts, policy: Policy = Policy()) -> list[dict]:
    """The lines threads waited for the GIL on most, at least `policy.gil_min_ms` over
    every test, the longest first, as `churn.Facts.gil_wait_lines` gives them."""
    return _longest(facts.gil_wait_lines(), "line", "waited", policy)


def gil_cost(facts: churn.Facts, policy: Policy = Policy()) -> tuple:
    """``(rows, apart)``: per test run with the GIL (`churn.Facts.gils`) and without it
    (`churn.Facts.gil_free`), its wall time in each, their ``ratio`` and the time
    ``saved``, most saved first, `policy.gil_top` of them; the tests left out, and why.
    """
    rows, apart = [], []
    for test in sorted(set(facts.gils) | set(facts.gil_free)):
        held, free = facts.gils.get(test), facts.gil_free.get(test)
        why = _not_compared(held, free)
        if why:
            apart.append({"test": test, "why": why})
            continue
        rows.append(
            {"test": test, "with_gil": held["wall"], "without": free["wall"],
             "ratio": held["wall"] / free["wall"] if free["wall"] > 0 else None,
             "saved": held["wall"] - free["wall"], "gil_waiting": held.get("gil_waiting"),
             "serialized": held.get("serialized"), "parallelism": held.get("parallelism"),
             "parallelism_free": free.get("parallelism")}
        )  # fmt: skip
    rows.sort(key=lambda r: (-r["saved"], r["test"]))
    return _top(rows, policy.gil_top), apart


def _not_compared(held, free) -> str:
    """Why a test's ``gil`` records with the GIL (`held`) and from a free-threaded build
    (`free`) cannot be compared; ``""`` when they can."""
    if held is None:
        return "ran without the GIL only"
    if free is None:
        return "ran with the GIL only"
    failed = [w for w, one in (("with", held), ("without", free)) if one.get("failed")]
    if failed:
        return f"failed {' and '.join(failed)} the GIL"
    if free.get("gil_enabled"):
        return "the GIL was enabled on the free-threaded build (an extension without support)"
    return ""


def _measured(facts: churn.Facts, metric: str) -> list[dict]:
    """The ``gil`` records with a number for `metric`."""
    return [r for r in facts.gils.values() if churn.number(r.get(metric)) is not None]


def _longest(rows: list, name: str, metric: str, policy: Policy) -> list:
    """The `rows` with at least `policy.gil_min_ms` of `metric`, the longest first (then
    by `name`), `policy.gil_top` of them."""
    rows = [r for r in rows if r[metric] >= policy.gil_min_ms / 1e3]
    rows.sort(key=lambda r: (-r[metric], r[name]))
    return _top(rows, policy.gil_top)


# -- verdicts: findings a gate fails on -------------------------------------------------------


class Verdict(NamedTuple):
    """Findings a gate fails on (allowlist key -> message), every key that held at any
    size (an allowlist entry whose key is not among them is stale), and the notes: advice,
    never failed on."""

    found: dict
    occurred: set
    notes: str


def output_name(func: str, index: int | str) -> str:
    """`func`'s result, or its output `index` where it returns several."""
    return func if index == -1 else func + churn.position(index)


def _distinct_sample(facts: churn.Facts) -> int:
    """The fewest leading elements any arrays backend counted distinct values over."""
    return min(
        (
            h.get("caps", {}).get("distinct_sample", 0)
            for h in facts.headers
            if h.get("backend") == "arrays"
        ),
        default=0,
    )


def _magnitude(span) -> int:
    return max(abs(span[0]), abs(span[1]))


def _fixed(row: dict, policy: Policy) -> tuple:
    """`_proof` of an integer narrowing: its range at each element count. The largest
    magnitude at the largest count must not exceed that at the smallest (an index or a
    count grows with its input), over at least `Policy.narrow_sizes` counts; when counts
    past the cap were seen, no return may have exceeded every count's kept."""
    ranges = sorted(row["ranges"].items())
    if len(ranges) < policy.narrow_sizes:
        if not ranges and row["bytes"].low != row["bytes"].high:
            return None, "no range per size in the facts"
        if len(ranges) < 2:
            return None, "seen at one size"
        return None, f"seen at {len(ranges)} sizes, fewer than {policy.narrow_sizes}"
    if _magnitude(ranges[-1][1]) > _magnitude(ranges[0][1]):
        return None, "range grows with size"
    if row["ranges_dropped"] and _magnitude((row["min"], row["max"])) > max(
        _magnitude(span) for _, span in ranges
    ):
        return None, "range grows past the sizes kept"
    return f"{FIXED} at {len(ranges)} sizes", None


def _proof(row: dict, policy: Policy, sample: int) -> tuple:
    """``(why, None)`` when a narrowing is a finding, ``(None, why not)`` when a note.

    A ``complex128`` that round-trips through ``complex64`` is exact by construction (the
    data's format), and so is a complex array with no imaginary part in more than one test.
    An integer narrowing (to bool too) is `_fixed`'s. A float array must hold few distinct
    values, each recurring at least `Policy.alphabet_reuse` times in every return (an
    alphabet of levels); a grid of distinct values is exact only at the tests' rates.
    Recurrence is bounded below by the fewest elements counted over the most distinct
    values any return held.
    """
    stored, fits = np.dtype(row["dtype"]), np.dtype(row["fits"])
    if stored.kind == "c" and (fits == np.complex64 or fits.kind == "f"):
        if fits.kind == "f" and len(row["tests"]) < 2:
            return None, "no imaginary part in one test"
        return STRUCTURAL, None
    if stored.kind in "iu":
        return _fixed(row, policy)
    distinct = row["distinct"] or 0
    if stored.kind != "f" or not distinct or distinct > policy.alphabet_distinct:
        return None, "many distinct values"
    if min(row["bytes"].low // stored.itemsize, sample) // distinct < (
        policy.alphabet_reuse
    ):
        return None, "few values, but few repeats: a grid"
    return ALPHABET, None


def _narrowing(row: dict, policy: Policy, sample: int, out: Verdict, unproved):
    """Add a returned array's narrowing to `out`: a finding when proved, else to
    `unproved` for the notes. Not when every return's dtype was one the call was handed:
    that width is the caller's."""
    if not row["narrower"] or row["inherited"] >= row["calls"]:
        return
    stored, fits = np.dtype(row["dtype"]), np.dtype(row["fits"])
    where, size = output_name(row["func"], row["index"]), row["bytes"].high or 0
    key = f"{NARROW}{where} -> {stored.name}:{fits.name}"
    out.occurred.add(key)
    if size < policy.memory_min_bytes:
        return
    saved = size - size // stored.itemsize * fits.itemsize
    why, why_not = _proof(row, policy, sample)
    if why is None:
        unproved.append((saved, where, f"{stored.name}:{fits.name}", why_not))
        return
    out.found[key] = (
        f"{where} returns {stored.name} arrays whose values fit {fits.name} exactly in "
        f"every traced call ({why}; {plural(row['calls'], 'call')} in "
        f"{plural(len(row['tests']), 'test')}, up to {mb(size)}; {mb(saved)} less as "
        f"{fits.name}) [{key}]"
    )


def _broadcast(row: dict, policy: Policy, out: Verdict) -> None:
    """Add a materialized broadcast: along some axis every slice equals the first at each
    of at least `Policy.broadcast_calls` returns that had the axis longer than one, and not
    along every axis (that is a constant: a note)."""
    axes = row["axes"]
    held = sorted(
        int(a) for a, (seen, same) in axes.items()
        if policy.broadcast_calls <= seen == same
    )  # fmt: skip
    if not held or len(held) == len(axes):
        return
    where, size = output_name(row["func"], row["index"]), row["bytes"].high or 0
    names = ",".join(map(str, held))
    key = f"{BROADCAST}{where} -> axis {names}"
    out.occurred.add(key)
    if size < policy.memory_min_bytes:
        return
    calls = min(axes[str(a)][0] for a in held)
    out.found[key] = (
        f"{where} returns arrays whose every slice along axis {names} is equal, in each "
        f"of {calls} returns in {plural(len(row['tests']), 'test')} (up to {mb(size)}): "
        f"keep one slice and np.broadcast_to it, or let the consumer broadcast [{key}]"
    )


def _replicas(facts: churn.Facts, policy: Policy, out: Verdict) -> list:
    """Add the replicas, merged over return positions; the functions that returned the
    same values twice while both were alive, for the notes."""
    merged: dict = {}
    for (func, _, held), got in facts.replicas.items():
        one = merged.setdefault((func, held), {"count": 0, "bytes": 0})
        one["count"] += got["count"]
        one["bytes"] = max(one["bytes"], got["bytes"])
    twice = []
    for (func, held), got in sorted(merged.items()):
        big = got["bytes"] >= policy.memory_min_bytes
        if func == held:
            twice += [(func, got)] if big else []
            continue
        key = f"{REPLICA}{func} -> {held}"
        out.occurred.add(key)
        if big:
            out.found[key] = (
                f"{func} returns an array holding the same values as a live one {held} "
                f"returned, sharing no memory with it ({plural(got['count'], 'time')}, up "
                f"to {mb(got['bytes'])} held twice): return the input, a view, or the "
                f"array already held [{key}]"
            )
    return twice


def _retained(facts: churn.Facts, policy: Policy, out: Verdict) -> list:
    """Add the views found to be the only holders of a buffer at least
    `Policy.arrays_retain_ratio` times their size, whatever its bytes; the candidates of
    that ratio never found alone, for the notes."""
    ratio, loose = policy.arrays_retain_ratio, []
    for (func, where), got in sorted(facts.retained.items()):
        if not got["held"]:
            if got["root"] >= ratio * max(got["view"], 1):
                loose.append((f"{func}{where}", got))
            continue
        key = f"{RETAIN}{func}{where}"
        out.occurred.add(key)
        if (got["ratio"] or 0) >= ratio:
            out.found[key] = (
                f"{func}{where} returns a view of {mb(got['view'])} that alone keeps a "
                f"{mb(got['root'])} buffer alive, {got['ratio']:.0f}x the views of it "
                f"returned: nothing else held the buffer at "
                f"{plural(got['held'], 'check')} ({plural(got['calls'], 'return')}; "
                f"last in {got['test']}). Copy the part kept (.copy()) so the rest can "
                f"be freed, or return the indices [{key}]"
            )
    return loose


def memory_verdict(facts: churn.Facts, policy: Policy = Policy()) -> Verdict:
    """The arrays backend's facts as findings (``narrow:``, ``replica:``, ``broadcast:``,
    ``retain:``) and notes; see the module's docstring."""
    out, unproved, constant = Verdict({}, set(), ""), [], []
    sample = _distinct_sample(facts)
    for row in facts.returned():
        _broadcast(row, policy, out)
        size = row["bytes"].high or 0
        if row["calls"] == row["constant"] and size >= policy.memory_min_bytes:
            constant.append(row)
        _narrowing(row, policy, sample, out, unproved)
    twice = _replicas(facts, policy, out)
    loose = _retained(facts, policy, out)
    top = policy.notes_top or None
    lines = []
    missed = sum(
        h.get("worker_returns", 0) for h in facts.headers if h["backend"] == "arrays"
    )
    if missed:
        lines.append(
            "arrays measured the main thread only and skipped "
            f"{plural(missed, 'project return')} on worker threads."
        )
    if loose:
        lines.append(
            f"{len(loose)} functions returned views of a buffer at least "
            f"{policy.arrays_retain_ratio:g}x their size that something else still held "
            "at every check (the largest first):"
        )
        loose.sort(key=lambda t: (t[1]["view"] - t[1]["root"], t[0]))
        lines += [
            f"  {name}: {mb(got['view'])} of {mb(got['root'])}, "
            f"{plural(got['calls'], 'return')}"
            for name, got in loose[:top]
        ]
    if constant:
        lines.append(
            f"{len(constant)} functions returned only constant arrays (a scalar, or a "
            "buffer the caller fills?):"
        )
        constant.sort(
            key=lambda r: (-r["bytes"].high, churn.output_key(r["func"], r["index"]))
        )
        lines += [
            f"  {output_name(r['func'], r['index'])}: {plural(r['calls'], 'call')} in "
            f"{plural(len(r['tests']), 'test')}, up to {mb(r['bytes'].high)}"
            for r in constant[:top]
        ]
    if unproved:
        lines.append(
            f"{len(unproved)} narrowings left out: exact in every traced call, but the "
            "width may be the tests' (the largest first):"
        )
        lines += [
            f"  {where} {change}: {why_not} ({mb(saved)})"
            for saved, where, change, why_not in sorted(unproved, reverse=True)[:top]
        ]
    if twice:
        lines.append(
            f"{len(twice)} functions returned the same values twice while both were "
            "alive: the storage side of repeated computation (see the repeat findings):"
        )
        twice.sort(key=lambda t: (-t[1]["bytes"], t[0]))
        lines += [
            f"  {func}: {plural(got['count'], 'time')}, up to {mb(got['bytes'])}"
            for func, got in twice[:top]
        ]
    return out._replace(notes="\n".join(lines))


def _probed(row: dict) -> str:
    return (
        f"{row['dtype']} {'x'.join(map(str, row['shape']))}, up to {mb(row['bytes'])}"
    )


def sensitivity_verdict(facts: churn.Facts, policy: Policy = Policy()) -> Verdict:
    """The probes backend's facts as findings (``void:``, ``partial:``) and notes
    (``precision:``, and the tests two observed runs disagreed on), each over arrays of at
    least `Policy.probes_min_bytes`."""
    out = Verdict({}, set(), "")
    void, partial, precision = _probe_rows(facts, 0)
    for row in void:
        where = output_name(row["func"], row["index"])
        key = f"{VOID}{where}"
        out.occurred.add(key)
        if row["bytes"] >= policy.probes_min_bytes:
            out.found[key] = (
                f"{where} returns an array ({_probed(row)}) that changes nothing: under "
                "every fill (NaN, zero, huge, a comb), every value project code returned "
                f"after it and the test's outcome were the same in "
                f"{plural(row['tests'], 'test')}: its computation is dead there; drop it "
                f"or compute it on demand [{key}]"
            )
    for row in partial:
        where = output_name(row["func"], row["index"])
        axis, half = row["half"].split(":")
        which = "first" if half == "lo" else "second"
        key = f"{PARTIAL}{where} -> axis {axis} {which} half"
        out.occurred.add(key)
        if row["bytes"] >= policy.probes_min_bytes:
            out.found[key] = (
                f"{where} returns an array ({_probed(row)}) whose {which} half along "
                f"axis {axis} is never read: under every fill, nothing downstream changed "
                f"in {plural(row['tests'], 'test')}; compute and keep only the half used "
                f"[{key}]"
            )
    lines = []
    unstable = [r for r in facts.skipped if r.get("why") == "unstable"]
    if unstable:
        lines.append(f"{len(unstable)} tests left out: two observed runs differed")
    precision = [r for r in precision if r["bytes"] >= policy.probes_min_bytes]
    if precision:
        lines.append(
            f"Advice, not gated: {len(precision)} arrays whose precision the tests "
            "cannot tell from the narrower type "
            f"({sum(1 for r in precision if r['tests'] >= 2)} in two or more tests; the "
            "largest first). The width may be the tests' blind spot rather than the "
            "code's waste:"
        )
        precision.sort(key=lambda r: (r["tests"] < 2, -r["bytes"], r["func"]))
        for row in precision[: policy.notes_top or None]:
            where = output_name(row["func"], row["index"])
            stored = np.dtype(row["dtype"])
            narrow = "float32" if stored.kind == "f" else "complex64"
            lines.append(
                f"  {where} returns {stored.name} ({_probed(row)}) that the tests do not "
                f"need: rounded through {narrow}, every non-float value project code "
                f"returned after it and the outcome held in "
                f"{plural(row['tests'], 'test')} [{PRECISION}{where} -> "
                f"{stored.name}:{narrow}]"
            )
    return out._replace(notes="\n".join(lines))


def copy_verdict(facts: churn.Facts, policy: Policy = Policy()) -> Verdict:
    """Measured copies made by astype or numpy.array without changing the dtype."""
    out = Verdict({}, set(), "")
    for row in facts.copies.values():
        dtype = row["from"]
        prefix = COPY_KEYS.get(row["callable"])
        if (
            not prefix
            or dtype != row["to"]
            or dtype == "?"
            or np.dtype(dtype).kind == "V"
            or row["calls"] == row["none"]
        ):
            continue
        key = f"{prefix}{row['line']} -> {dtype}"
        out.occurred.add(key)
        if row["copied"] >= policy.memory_min_bytes:
            method, suggestion = (
                ("numpy.array", "numpy.asarray")
                if row["callable"] == "numpy.array"
                else ("astype", "copy=False")
            )
            out.found[key] = (
                f"{row['func']} copied {mb(row['copied'])} with same-dtype {method} "
                f"({dtype}). Use {suggestion} if sharing storage is safe [{key}]"
            )
    return out


def verdict(facts: churn.Facts, policy: Policy = Policy()) -> Verdict:
    """Every verdict the loaded backends' facts can give, merged: the memory findings with
    the arrays backend's facts, the sensitivity ones with the probes backend's."""
    backends = facts.backends()
    parts = [
        one(facts, policy)
        for backend, one in (
            ("arrays", memory_verdict), ("probes", sensitivity_verdict),
            ("copies", copy_verdict),
        )
        if backend in backends
    ]  # fmt: skip
    return Verdict(
        {k: v for part in parts for k, v in part.found.items()},
        set().union(*(part.occurred for part in parts)),
        "\n\n".join(part.notes for part in parts if part.notes),
    )


def judged_keys(facts: churn.Facts) -> tuple:
    """The gate-key prefixes the loaded facts can judge: an allowlist entry under another
    prefix is no verdict's to call stale."""
    backends = facts.backends()
    return tuple(p for backend, ps in KEYS.items() if backend in backends for p in ps)


def gate_limits(metric: str, policy: Policy = Policy()) -> tuple:
    """``(ratio, floor)``: how much `metric` must grow to be a regression."""
    floor = policy.gate_min_bytes
    if metric in churn.COUNT_METRICS:
        floor = policy.gate_min_count
    elif metric in churn.TIME_METRICS:
        floor = policy.gate_min_seconds
    given = policy.gate_metrics.get(metric, {})
    return given.get("ratio", policy.gate_ratio), given.get("floor", floor)


def regressions(rows, policy: Policy = Policy()) -> list[dict]:
    """The ``delta`` rows (`churn.diff`) that are regressions: grown, not within the
    noise, by at least `gate_limits` both as a ratio and in units; each row with its
    ``limit_ratio`` and ``limit_floor``, the largest growth for its floor first."""
    out = []
    for row in rows:
        if row.get("kind") != "delta" or row["metric"] in policy.gate_ignore:
            continue
        if row["a"] is None or row["b"] is None or row["key"].startswith("site "):
            continue
        if row["delta"] <= 0 or row["within_noise"]:
            continue
        ratio, floor = gate_limits(row["metric"], policy)
        if row["delta"] < floor or (row["ratio"] is not None and row["ratio"] < ratio):
            continue
        out.append({**row, "limit_ratio": ratio, "limit_floor": floor})
    out.sort(
        key=lambda r: (
            -r["delta"] / (r["limit_floor"] if r["limit_floor"] > 0 else 1),
            r["key"],
            r["metric"],
        )
    )
    return out
