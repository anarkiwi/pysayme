"""Measure growth in live allocations across distinct calls in one interpreter."""

from __future__ import annotations

import gc
import inspect
import os
import sys
import tracemalloc
from importlib import import_module
from operator import attrgetter

from tqdm import tqdm


def _sample(selected):
    gc.collect()
    snapshot = tracemalloc.take_snapshot().filter_traces(selected)
    return {row.traceback[0]: row.size for row in snapshot.statistics("lineno")}


def growth(target, runs, min_bytes, progress=True):
    """Return sites growing every call after the first, with baseline and final bytes."""
    if runs < 3 or min_bytes < 0:
        raise ValueError("retention needs at least 3 runs and nonnegative --min-bytes")
    if tracemalloc.is_tracing():
        raise RuntimeError("retention requires a fresh tracemalloc session")
    filename = inspect.getfile(inspect.unwrap(target))
    selected = [tracemalloc.Filter(True, filename, all_frames=True)]
    with tqdm(
        range(runs), desc="retention", unit="call", disable=not progress
    ) as steps:
        tracemalloc.start(16)
        try:
            for index in steps:
                target(index)
                current = _sample(selected)
                if index == 0:
                    baseline = current
                else:
                    growing = {
                        site
                        for site, size in current.items()
                        if size > previous.get(site, 0)
                    }
                    if index == 1:
                        candidates = growing
                    else:
                        candidates.intersection_update(growing)
                previous = current
        finally:
            tracemalloc.stop()
    rows = [
        (site, baseline.get(site, 0), current[site])
        for site in candidates
        if current[site] - baseline.get(site, 0) >= min_bytes
    ]
    return sorted(rows, key=lambda r: (r[1] - r[2], r[0].filename, r[0].lineno))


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
        rows = growth(target, args.runs, args.min_bytes)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        print(f"pysayme: retention failed for {args.target}: {exc}", file=sys.stderr)
        return 2
    print(f"{args.target}: {len(rows)} sites grew after every call since the first")
    for site, start, end in rows:
        print(f"  {site}: +{end-start:,} bytes retained ({start:,} to {end:,})")
    return 0
