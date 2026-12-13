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
- **Regressions** (`regressions`, over `churn.diff`'s ``delta`` rows): a measure that grew,
  outside the run-to-run noise where the facts measured it, by at least `gate-ratio` times
  (a measure new in the later run, or 0 before, counts as grown by any ratio) and by at
  least `gate-min-bytes` (`gate-min-count` for a metric that counts, `churn.COUNT_METRICS`).
  ``gate-metrics`` sets a ``ratio`` and ``floor`` per metric; the metrics in
  ``gate-ignore`` are never failed on. ``pysayme churn gate`` exits 1 on any.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, replace

from . import churn

#: A first call is a one-time cost when a later call as large held less than this share of
#: its excess, and at least this share of the difference stayed allocated.
ONCE = 0.5
RANKS = ("ratio", "bytes")
CHURN = ("volume", "allocations", "outlived", "mapped")
FUNCTIONS_BY = ("self", "inclusive", "amplification")
PROCESS_BY = ("rss_growth", "minor_faults", "major_faults", "arena_grown")
#: The least input bytes a call counts as handed, for amplification (as `churn.ratio`).
INPUT_FLOOR = 1 << 16
MIN_BYTES = 1 << 20
#: Heap bytes a line must allocate over the run to be ranked by churn.
CHURN_MIN_BYTES = 16 << 20
#: A view must be the only holder of a buffer this many times its size to be named.
RETAIN_RATIO = 4
#: Bytes an array probed must hold to be named.
PROBES_MIN_BYTES = 1 << 16
#: A regression: the least growth, as a ratio and in bytes or counts.
GATE_RATIO, GATE_MIN_BYTES, GATE_MIN_COUNT = 1.1, 1 << 20, 1000
#: Metrics a regression is never named for: what the tests asked of the code, not what
#: it cost.
GATE_IGNORE = ("calls", "all_calls", "input")
#: The settings a ``gate-metrics`` entry may give.
GATE_LIMITS = ("ratio", "floor")
#: Sites that are no project line.
NOT_PROJECT = ("(test)", "(other)")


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
    gate_ratio: float = GATE_RATIO
    gate_min_bytes: int = GATE_MIN_BYTES
    gate_min_count: int = GATE_MIN_COUNT
    gate_metrics: dict = field(default_factory=dict)
    gate_ignore: tuple = GATE_IGNORE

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


def fold(facts: churn.Facts, policy: Policy = Policy()) -> dict:
    """``func -> row``: the call kept for ranking (its fields and `churn.ratio`), with
    the function's calls over the floor and its one-time costs (``once``, the largest's
    bytes and test). A function every call of which was left out has no call fields."""
    key = "over" if policy.by == "bytes" else "ratio"
    out: dict = {}
    for func, got in facts.funcs.items():
        out[func] = {"func": func, "calls": got["calls"], "once": 0, "once_bytes": 0,
                     "once_test": "-", "call": None}  # fmt: skip
    # Firsts after the rest, as the survey once offered them: a tie keeps the earlier.
    order = sorted(
        facts.calls, key=lambda c: (c["first_at_size"], c["worker"], c["seq"])
    )
    for call in order:
        row = out.setdefault(
            call["func"],
            {"func": call["func"], "calls": 0, "once": 0, "once_bytes": 0,
             "once_test": "-", "call": None},
        )  # fmt: skip
        paid = once_bytes(call, policy)
        if paid is not None:
            row["once"] += 1
            if paid > row["once_bytes"]:
                row["once_bytes"], row["once_test"] = paid, call["test"]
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
    key = "over" if policy.by == "bytes" else "ratio"
    rows.sort(key=lambda r: (-r[key], r["func"]))
    return rows[: policy.top] if policy.top else rows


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


def churn_lines(facts: churn.Facts, policy: Policy = Policy()) -> list[dict]:
    """The lines that allocated the most, by `policy.churn_by`, the largest first: each
    site's counts, the mean allocation, the median lifetime (allocation-clock bytes), the
    share freed within its test, and the test that allocated the most there."""
    rows = []
    for site in facts.sites.values():
        if site["line"] in NOT_PROJECT and not policy.include_test_lines:
            continue
        if site["volume"] < policy.churn_min_bytes:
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
    return rows[: policy.churn_top] if policy.churn_top else rows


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
        if r["volume"] is not None and r["volume"] >= policy.churn_min_bytes
    ]  # fmt: skip
    by = {"self": "self_volume", "inclusive": "volume", "amplification": "amplified"}
    key = by[policy.churn_functions_by]
    rows.sort(key=lambda r: (-(r[key] or 0), -r["volume"], r["func"]))
    return rows[: policy.churn_top] if policy.churn_top else rows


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
    rows.sort(key=lambda r: (-r["bytes"].high, r["func"], r["index"]))
    narrow = [r for r in rows if r["narrower"] and r["inherited"] < r["calls"]]
    constant = [r for r in rows if r["constant_axes"] or r["constant"] == r["calls"]]
    replicas = [
        {"func": func, "index": at, "held": held, **got}
        for (func, at, held), got in facts.replicas.items()
        if got["bytes"] >= policy.arrays_min_bytes
    ]
    replicas.sort(key=lambda r: (-r["bytes"] * r["count"], r["func"], r["index"]))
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


def probe_outcomes(facts: churn.Facts, policy: Policy = Policy()) -> dict:
    """The probes backend's facts through the policy: ``void``, ``partial`` and
    ``precision`` rows, the largest first, and ``skipped`` (the tests left out, and why).
    Each row is a `churn.Facts.probed` entry with ``tests`` (how many it held in);
    ``partial`` rows name the ``half`` (``axis:lo`` or ``axis:hi``)."""
    void, partial, precision = [], [], []
    for got in facts.probed():
        rs = [r for r in got["records"] if r["applied"]]
        if got["bytes"] < policy.probes_min_bytes or not rs:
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
    top = policy.probes_top
    return {
        "void": _top(sorted(void, key=_largest), top),
        "partial": _top(sorted(partial, key=_largest), top),
        "precision": _top(sorted(precision, key=_largest), top),
        "skipped": list(facts.skipped),
    }


def _largest(row: dict) -> tuple:
    return (-row["bytes"], row["func"], row["index"])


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


def gate_limits(metric: str, policy: Policy = Policy()) -> tuple:
    """``(ratio, floor)``: how much `metric` must grow to be a regression."""
    floor = (
        policy.gate_min_count
        if metric in churn.COUNT_METRICS
        else policy.gate_min_bytes
    )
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
        if row["delta"] <= 0 or row["within_noise"]:
            continue
        ratio, floor = gate_limits(row["metric"], policy)
        if row["delta"] < floor or (row["ratio"] is not None and row["ratio"] < ratio):
            continue
        out.append({**row, "limit_ratio": ratio, "limit_floor": floor})
    out.sort(
        key=lambda r: (-r["delta"] / max(r["limit_floor"], 1), r["key"], r["metric"])
    )
    return out
