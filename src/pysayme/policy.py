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
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields, replace

from . import churn

#: A first call is a one-time cost when a later call as large held less than this share of
#: its excess, and at least this share of the difference stayed allocated.
ONCE = 0.5
RANKS = ("ratio", "bytes")
MIN_BYTES = 1 << 20


@dataclass(frozen=True)
class Policy:
    """The default policy's settings; a TOML file names them with hyphens."""

    min_bytes: int = MIN_BYTES
    by: str = "ratio"
    top: int = 10
    include_first_calls: bool = False
    include_imports: bool = False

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
    if policy.by not in RANKS:
        raise ValueError(f"policy by = {policy.by!r}: one of {', '.join(RANKS)}")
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
