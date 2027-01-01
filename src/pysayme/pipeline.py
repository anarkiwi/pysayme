"""Resident high-water marks of disjoint project call intervals in the peak survey."""

import os
import sys

from tqdm import tqdm

from . import churn, policy, runtime
from .peak_report import memory_size

ENV = "PYSAYME_PEAK_RESIDENT"
_PAGE = os.sysconf("SC_PAGE_SIZE")


def _open(name, flags):
    try:
        return os.open(f"{runtime.PROC}/self/{name}", flags)
    except OSError:
        return None


class Resident:
    """An interval belongs to the innermost project call. With no kernel reset,
    only new process records can be attributed to an interval."""

    def __init__(self):
        self.status = _open("status", os.O_RDONLY)
        self.reset = _open("clear_refs", os.O_WRONLY)
        self.start = 0

    def close(self):
        for fd in (self.status, self.reset):
            if fd is not None:
                os.close(fd)
        self.status = self.reset = None

    def high(self):
        """Read the kernel mark without opening files at every monitored call."""
        if self.status is not None:
            try:
                status = b"\n" + os.pread(self.status, _PAGE, 0)
                _, _, mark = status.partition(b"\nVmHWM:")
                if mark:
                    return int(mark.split(None, 1)[0]) * 1024
            except OSError:
                self.close()
        return runtime.peak()

    def begin(self):
        if self.reset is not None:
            try:
                os.pwrite(self.reset, b"5", 0)
            except OSError:
                os.close(self.reset)
                self.reset = None
        self.start = self.high()

    def end(self, previous):
        current = self.high()
        if self.start and current > self.start:
            return max(previous or 0, current)
        return previous


def _eligible(call, rules):
    if (
        not call.get("rss_peak")
        or call["within"]
        or call["test"] == "-"
        or call["over"] < rules.min_bytes
    ):
        return False
    if not rules.include_imports and (
        call.get("startup") or call["func"].endswith(":<module>")
    ):
        return False
    return policy.once_bytes(call, rules) is None


def collect(run, plugin, args, env, directory):
    """Keep the first survey for ranking and independent RSS samples for later reports."""
    if args.repeat < 1:
        print("pysayme: --repeat must be positive", file=sys.stderr)
        return None
    first = env[plugin.ENV]
    if os.path.exists(first):
        os.remove(first)
    for index in tqdm(
        range(args.repeat),
        desc="peak surveys",
        disable=True if args.repeat == 1 else None,
    ):
        path = os.path.join(directory, f"repeat{index}.jsonl") if index else first
        result = run(
            plugin.__name__, args.pytest_args, {**env, ENV: "1", plugin.ENV: path}
        )
        if args.repeat > 1 and (
            result.returncode or not os.path.isfile(path) or not os.path.getsize(path)
        ):
            print(f"pysayme: incomplete peak survey {index + 1}", file=sys.stderr)
            return None
        if index:
            calls = [c for c in churn.load(path).calls if c.get("rss_peak")]
            churn.append(first, [{"kind": "resident_survey", "calls": calls}])
            os.remove(path)
    return churn.load(first)


def _leaders(candidates):
    best = max(candidates, key=lambda c: c["rss_peak"])
    others = (
        c
        for c in candidates
        if c["worker"] == best["worker"] and c["func"] != best["func"]
    )
    return best, max(others, key=lambda c: c["rss_peak"], default=None)


def _gaps(best, second, surveys, rules):
    """A different winner in a comparable process leaves no gap for this function."""
    gaps = [best["rss_peak"] - second["rss_peak"]] if second else []
    for survey in surveys:
        calls = [c for c in survey["calls"] if _eligible(c, rules)]
        if not calls:
            continue
        winner, other = _leaders(calls)
        if other and any(
            c["worker"] == winner["worker"]
            and c["func"] == best["func"]
            and c["test"] == best["test"]
            for c in calls
        ):
            gaps.append(
                winner["rss_peak"] - other["rss_peak"]
                if winner["func"] == best["func"]
                else 0
            )
    return gaps


def resident_lines(row):
    """The measured gap bounds savings only while other peaks stay unchanged."""
    if not row.get("process_peak"):
        return []
    high = row["rss_peak"]
    out = [f"    process peak: {memory_size(high)} resident during this survey call"]
    if row.get("next_peak"):
        name, following = row["next_peak"]
        out.append(
            f"    first survey: at most {memory_size(high - following)} saved "
            f"if the next peak stays unchanged ({name}, {memory_size(following)})"
        )
    if "gaps" in row:
        gaps = row["gaps"]
        span = (
            f"{memory_size(min(gaps))} to {memory_size(max(gaps))}"
            if gaps
            else "unavailable"
        )
        out.append(
            f"    observed peak gap: {span} ({len(gaps)}/{row['surveys']} comparable surveys)"
        )
    elif row.get("next_peak"):
        out.append("    use peak --repeat N to check how the gap varies across runs")
    return out


def plan(facts, rules):
    """Keep the requested ranking and identify the actual invocation to replay."""
    rows = policy.ranked(facts, rules)
    candidates = [c for c in facts.calls if _eligible(c, rules)]
    if not candidates:
        available = (r for r in rows if r["test"] != "-")
        return rows, max(available, key=lambda r: r["over"], default=None)
    best, second = _leaders(candidates)
    target = next(
        (r for r in rows if (r["worker"], r["seq"]) == (best["worker"], best["seq"])),
        None,
    )
    if target is None:
        target = {
            **best,
            "calls": facts.funcs[best["func"]]["calls"],
            "ratio": churn.ratio(best),
        }
        rows.append(target)
    target["process_peak"] = True
    if second:
        target["next_peak"] = (second["func"], second["rss_peak"])
    if facts.surveys:
        target["gaps"] = _gaps(best, second, facts.surveys, rules)
        target["surveys"] = len(facts.surveys) + 1
    return rows, target
