"""Command-line interface to measured and static refactoring advice."""

import sys
from heapq import nsmallest

from . import advise, hotspots, reached, sources, trace
from .config import load_config


def arguments(d):
    """Add ranking and profile options."""
    d.add_argument("--top", type=int, default=20, help="items to show (0: all)")
    d.add_argument(
        "--per-kind",
        type=int,
        help="limit each kind (default: half the static top list, 0: unlimited)",
    )
    d.add_argument(
        "--min-score",
        type=float,
        default=hotspots.DEFAULT_MIN_SCORE,
        help="decibel-style score floor",
    )
    d.add_argument("--kind", nargs="+", help="only these kinds, e.g. PARALLEL JIT")
    d.add_argument(
        "--profile",
        action="append",
        help="pstats file (python -m cProfile -o out.prof ...), repeat to combine runs",
    )
    d.add_argument(
        "--include-dependency",
        metavar="PATH",
        action="append",
        default=[],
        help="also scan profiled Python files under this dependency (repeatable)",
    )
    d.add_argument(
        "--churn",
        metavar="PATH",
        help="with --profile, show Memray allocation volume from churn facts",
    )
    d.add_argument(
        "--include-unprofiled",
        action="store_true",
        help="with --profile, also list functions it never saw run (score 0)",
    )
    d.add_argument(
        "--min-trip", type=int, help="smallest literal loop length considered"
    )
    d.add_argument(
        "--entry-point",
        action="append",
        default=[],
        metavar="[PATH:]QUALNAME",
        help="mark findings outside this function's profiled call graph (repeatable)",
    )


class _Workload(advise.Profile):
    """Track the project definitions matched during the normal advice scan."""

    def __init__(self, paths, files, cfg):
        super().__init__(*paths)
        self.project_files = {rel for _, rel, _ in files}
        self.cfg = cfg
        self.scanned = 0
        self.unseen = []

    def observe(self, rel, qual, fn, measured):
        if rel in self.project_files and self.cfg.includes(rel, qual):
            self.scanned += 1
            if measured is None:
                span = fn.end_lineno - fn.lineno + 1
                self.unseen.append((-span, rel, fn.lineno, qual))

    def timing_warning(self):
        """Identify impossible timings without summing overlapping recursive edges."""
        for path, line, name, total, own, _ in self.rows:
            edges = self._out.get((path, line, name), {})
            callee = max((seconds for _, seconds in edges.values()), default=0)
            if max(own, callee) > total:
                label = "own" if own >= callee else "callee"
                return (
                    f"inconsistent profile at {path}:{line} {name}: "
                    f"{label} time {max(own, callee):.3g}s exceeds cumulative time "
                    f"{total:.3g}s. Threaded profiles can misattribute time. "
                    "Try a single-threaded profile."
                )
        return None

    def coverage(self, top):
        if warning := self.timing_warning():
            print(f"pysayme: warning: {warning}", file=sys.stderr)
        seen = self.scanned - len(self.unseen)
        print(
            f"pysayme: workload coverage {seen}/{self.scanned} project functions observed",
            file=sys.stderr,
        )
        if self.unseen:
            print("Largest project functions missing from the profile", file=sys.stderr)
            for size, path, line, name in nsmallest(
                top or len(self.unseen), self.unseen
            ):
                print(
                    f"  {trace.plural(-size, 'line')}  {path}:{line} {name}",
                    file=sys.stderr,
                )


def _profile(a, files, cfg):
    if a.per_kind is not None and a.per_kind < 0:
        raise ValueError("--per-kind must be nonnegative")
    if not a.profile:
        if a.churn or a.include_dependency or a.entry_point:
            raise ValueError(
                "--churn, --entry-point and --include-dependency require --profile"
            )
        return None
    try:
        prof = _Workload(a.profile, files, cfg)
    except (OSError, EOFError, TypeError, ValueError) as err:
        raise ValueError(f"cannot read profile {a.profile}: {err}") from err
    for root in a.include_dependency:
        prof.include(root, files, cfg)
    if a.churn:
        prof.allocations(a.churn)
    return prof


def run(a):
    """Run the advisor and print its ranked results."""
    cfg = load_config(a.config, roots=a.roots or None, vectorize_min_trip=a.min_trip)
    if a.reached_by and not reached.collect(cfg, a.reached_by):
        return 2
    files = sources.project_files(cfg.roots, cfg.base, cfg.exclude)
    try:
        prof = _profile(a, files, cfg)
    except (KeyError, TypeError, ValueError, OSError) as err:
        print(f"pysayme: {err}", file=sys.stderr)
        return 2
    found = advise.advise(
        files,
        cfg,
        a.top,
        a.min_score,
        tuple(a.kind or ()),
        prof,
        a.include_unprofiled,
        a.per_kind,
    )
    if a.entry_point:
        try:
            found = prof.mark_paths(found, a.entry_point)
        except ValueError as err:
            print(f"pysayme: {err}", file=sys.stderr)
            return 2
    if prof:
        prof.coverage(a.top)
        if not a.kind:
            for line in prof.time_report(a.top, cfg):
                print(line)
    if found:
        basis = (
            "measured function times with estimated loop shares. "
            "Specific findings rank before DEPENDENCY, ALLOCATION and CALL_COST, "
            "then by score within each group"
            if prof
            else "static estimates only. Use --profile with cProfile data to rank by function time"
        )
        print(f"pysayme: ranking by {basis}", file=sys.stderr)
    for i, item in enumerate(found, 1):
        print(f"{i:3d}. {item}")
    if not found:
        print("pysayme: nothing worth refactoring at this score")
    return 0
