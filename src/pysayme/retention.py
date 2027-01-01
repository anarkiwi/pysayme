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

from . import trace

FRAMES = 16


def _blocks(snapshot):
    """Yield newest-first frame tuples and bytes, grouping before creating Frames."""
    raw = getattr(snapshot.traces, "_traces", None)
    if raw and len(raw[0]) == 4:
        # CPython shares a tuple across blocks from the same traceback.
        sizes = defaultdict(int)
        for _, size, stack, _ in raw:
            sizes[stack] += size
        return sizes.items()
    return (
        (tuple((f.filename, f.lineno) for f in reversed(row.traceback)), row.size)
        for row in snapshot.statistics("traceback")
    )


def _site(stack, filename):
    included = stack[-1][0] in (threading.__file__, thread.__file__)
    frames = []
    for frame in stack:
        path = frame[0]
        if path == __file__:
            break
        included |= path == filename
        if len(frames) < 2 and (path == filename or trace.project_file(path)):
            frames.append(frame)
        if included and len(frames) == 2:
            break
    return (tuple(frames) or stack[:1]) if included else None


def _location(site):
    return " called from ".join(str(tracemalloc.Frame(frame)) for frame in site)


def _sample(filename):
    gc.collect()
    snapshot = tracemalloc.take_snapshot()
    sites = defaultdict(int)
    for stack, size in _blocks(snapshot):
        if snapshot.traceback_limit == 1:
            site = stack[:1]
            if site[0][0] in (__file__, tracemalloc.__file__):
                continue
        else:
            site = _site(stack, filename)
        if site is not None:
            sites[site] += size
    return sites


def _measure(target, runs, min_bytes, progress, frames, net_only=False):
    if runs < 3 or min_bytes < 0:
        raise ValueError("retention needs at least 3 runs and nonnegative --min-bytes")
    if tracemalloc.is_tracing():
        raise RuntimeError("retention requires a fresh tracemalloc session")
    filename = inspect.getfile(inspect.unwrap(target))
    with tqdm(
        total=runs, desc="retention", unit="call", disable=None if progress else True
    ) as steps:
        tracemalloc.start(frames)
        try:
            target(0)
            previous = baseline = _sample(filename)
            steps.update()
            candidates = set()
            for index in range(1, runs):
                target(index)
                if not net_only or index == runs - 1:
                    current = _sample(filename)
                    if not net_only:
                        candidates = {
                            site
                            for site in (current if index == 1 else candidates)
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
        rows.sort(key=lambda r: (r[1] - r[2], r[0]))
    return sustained, other


def growth(target, runs, min_bytes, progress=True, *, frames=FRAMES):
    """Return sites growing every call after the first, with baseline and final bytes."""
    rows, _ = _measure(target, runs, min_bytes, progress, frames)
    return [(tracemalloc.Frame(site[0]), start, end) for site, start, end in rows]


def run(args):
    """Run an explicitly selected Python callable on consecutive integer keys."""
    module, _, name = args.target.partition(":")
    if not module or not name:
        print("pysayme: expected module:callable", file=sys.stderr)
        return 2
    try:
        sys.path.insert(0, os.getcwd())
        try:
            for dependency in args.preload:
                import_module(dependency)
            target = attrgetter(name)(import_module(module))
        finally:
            sys.path.pop(0)
        if (
            inspect.iscoroutinefunction(target)
            or inspect.isgeneratorfunction(target)
            or inspect.isasyncgenfunction(target)
        ):
            raise TypeError("wrap async or generator targets in a synchronous function")
        rows, other = _measure(
            target, args.runs, args.min_bytes, True, args.frames, args.net_only
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        print(f"pysayme: retention failed for {args.target}: {exc}", file=sys.stderr)
        return 2
    if args.frames == 1:
        print("Single-frame retention includes allocations across the process.")
    if args.net_only:
        print(
            f"{args.target}: {len(other)} sites with net growth (sampled first and last calls only)"
        )
    else:
        print(f"{args.target}: {len(rows)} sites grew after every call since the first")
        for site, start, end in rows:
            print(
                f"  {_location(site)}: +{end-start:,} bytes retained ({start:,} to {end:,})"
            )
        if other:
            print(
                f"{args.target}: {len(other)} other sites with net growth (including plateaus)"
            )
    for site, start, end in other:
        print(
            f"  {_location(site)}: {end:,} bytes still held (+{end-start:,} since first call)"
        )
    return 0
