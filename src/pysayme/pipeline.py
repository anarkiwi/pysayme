"""Resident high-water marks of disjoint project call intervals in the peak survey."""

import os
import re

from . import churn, policy, runtime

ENV = "PYSAYME_PEAK_RESIDENT"
_PAGE = os.sysconf("SC_PAGE_SIZE")
_HWM = re.compile(rb"^VmHWM:\s+(\d+)", re.MULTILINE)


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
                match = _HWM.search(os.pread(self.status, _PAGE, 0))
                if match:
                    return int(match[1]) * 1024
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


def plan(facts, rules):
    """Keep the requested ranking and identify the actual invocation to replay."""
    rows = policy.ranked(facts, rules)
    candidates = [c for c in facts.calls if _eligible(c, rules)]
    if not candidates:
        available = (r for r in rows if r["test"] != "-")
        return rows, max(available, key=lambda r: r["over"], default=None)
    best = max(candidates, key=lambda c: c["rss_peak"])
    others = (
        c
        for c in candidates
        if c["worker"] == best["worker"] and c["func"] != best["func"]
    )
    second = max(others, key=lambda c: c["rss_peak"], default=None)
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
    return rows, target
