"""Measure growth in live allocations across distinct calls in one interpreter."""

from __future__ import annotations

import gc
import inspect
import os
import sys
import threading
import tracemalloc
from collections import defaultdict
from concurrent.futures import thread
from importlib import import_module
from operator import attrgetter

from tqdm import tqdm

FRAMES = 16


def _sample(target, index, filename):
    target(index)
    gc.collect()
    snapshot = tracemalloc.take_snapshot()
    if snapshot.traceback_limit == 1:
        return {
            row.traceback[0]: row.size
            for row in snapshot.statistics("lineno")
            if row.traceback[0].filename not in (__file__, tracemalloc.__file__)
        }
    sites = defaultdict(int)
    for row in snapshot.statistics("traceback"):
        stack = row.traceback
        if stack[0].filename in (threading.__file__, thread.__file__) or any(
            frame.filename == filename for frame in stack
        ):
            sites[stack[-1]] += row.size
    return sites


def _measure(target, runs, min_bytes, progress, frames):
    if runs < 3 or min_bytes < 0:
        raise ValueError("retention needs at least 3 runs and nonnegative --min-bytes")
    if tracemalloc.is_tracing():
        raise RuntimeError("retention requires a fresh tracemalloc session")
    filename = inspect.getfile(inspect.unwrap(target))
    with tqdm(total=runs, desc="retention", unit="call", disable=not progress) as steps:
        tracemalloc.start(frames)
        try:
            previous = baseline = _sample(target, 0, filename)
            steps.update()
            for index in range(1, runs):
                current = _sample(target, index, filename)
                if index == 1:
                    candidates = set(current)
                candidates = {
                    site
                    for site in candidates
                    if current.get(site, 0) > previous.get(site, 0)
                }
                previous = current
                steps.update()
        finally:
            tracemalloc.stop()
    sustained, other = [], []
    for site, end in previous.items():
        start = baseline.get(site, 0)
        if end > start and end - start >= min_bytes:
            rows = sustained if site in candidates else other
            rows.append((site, start, end))
    for rows in sustained, other:
        rows.sort(key=lambda r: (r[1] - r[2], r[0].filename, r[0].lineno))
    return sustained, other


def growth(target, runs, min_bytes, progress=True, *, frames=FRAMES):
    """Return sites growing every call after the first, with baseline and final bytes."""
    return _measure(target, runs, min_bytes, progress, frames)[0]


def run(args):
    """Run an explicitly selected Python callable on consecutive integer keys."""
    module, _, name = args.target.partition(":")
    if not module or not name:
        print("pysayme: expected module:callable", file=sys.stderr)
        return 2
    try:
        sys.path.insert(0, os.getcwd())
        try:
            target = attrgetter(name)(import_module(module))
        finally:
            sys.path.pop(0)
        if (
            inspect.iscoroutinefunction(target)
            or inspect.isgeneratorfunction(target)
            or inspect.isasyncgenfunction(target)
        ):
            raise TypeError("wrap async or generator targets in a synchronous function")
        rows, other = _measure(target, args.runs, args.min_bytes, True, args.frames)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        print(f"pysayme: retention failed for {args.target}: {exc}", file=sys.stderr)
        return 2
    if args.frames == 1:
        print("Single-frame retention includes allocations across the process.")
    print(f"{args.target}: {len(rows)} sites grew after every call since the first")
    for site, start, end in rows:
        print(f"  {site}: +{end-start:,} bytes retained ({start:,} to {end:,})")
    if other:
        print(
            f"{args.target}: {len(other)} other sites with net growth (including plateaus)"
        )
        for site, start, end in other:
            print(
                f"  {site}: {end:,} bytes still held (+{end-start:,} since first call)"
            )
    return 0
