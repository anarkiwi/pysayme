"""Report memory gate regressions with related allocation sites."""

import sys

from . import churn, notes

NO_NOISE = " (no noise estimate: churn collect --repeat 2 makes one)"


def threaded_tests(runs):
    """Flag scheduling-dependent peaks before the facts are used as a baseline."""
    tests = sorted(
        {
            test
            for run in runs
            for test, row in run.tests.items()
            if row.get("allocating_threads", 0) > 1
        }
    )
    if tests:
        more = f" and {len(tests) - 1} more" if len(tests) > 1 else ""
        print(
            f"pysayme: multiple threads allocated in {tests[0]}{more}. "
            f"Overlaps can change peak memory. Consider increasing --repeat "
            f"above {len(runs)} for these tests before gating.",
            file=sys.stderr,
        )


def _related_sites(rows, found):
    """Largest site increases for each failing function or test and metric."""
    wanted = {(r["key"], r["metric"]) for r in found}
    sites = {}
    for row in rows:
        if (
            not row["key"].startswith("site ")
            or row["delta"] <= 0
            or row["within_noise"]
        ):
            continue
        metric = row["metric"]
        owners = [("test " + test, metric) for test in row.get("tests", ())]
        if metric == "volume" and row.get("func"):
            owners.extend(
                ("function " + row["func"], m)
                for m in ("self_volume", "inclusive_volume")
            )
        for owner in owners:
            if owner in wanted and (
                owner not in sites or row["delta"] > sites[owner]["delta"]
            ):
                sites[owner] = row
    return sites


def regressions(rows, found):
    """Print failing measures and return the gate exit status."""
    sites = _related_sites(rows, found) if found else {}

    def shown(metric, n):
        if n is None:
            return "-"
        if metric in churn.COUNT_METRICS:
            return str(n)
        return notes.ms(n) if metric in churn.TIME_METRICS else notes.size(n)

    printed = set()
    for r in found:
        baseline = shown(r["metric"], r.get("baseline_max", r["a"]))
        if "baseline_max" in r:
            baseline = "baseline max " + baseline
        grown = "from zero" if r["gate_ratio"] is None else f"{r['gate_ratio']:.2f}x"
        noise = (
            "" if r["noise"] is None else f", noise {shown(r['metric'], r['noise'])}"
        )
        print(
            f"  {r['key']} {r['metric']}: {baseline} -> "
            f"{shown(r['metric'], r['b'])} (+{shown(r['metric'], r['gate_delta'])}, {grown}"
            f"{noise}; limits {r['limit_ratio']:g}x and "
            f"{shown(r['metric'], r['limit_floor'])})"
        )
        site = sites.get((r["key"], r["metric"]))
        if site and (site["key"], site["metric"]) not in printed:
            printed.add((site["key"], site["metric"]))
            change = "new, " if site["a"] is None else "+"
            print(
                f"    related {site['key']} {site['metric']} "
                f"({change}{shown(site['metric'], site['delta'])} across tests)"
            )
    if any(r["metric"] == "peak" and r["key"].startswith("test ") for r in found):
        print(
            "pysayme: for threaded tests, overlapping allocations can vary even with zero "
            "observed noise. Recollect both revisions with more churn collect --repeat runs "
            "before treating a peak increase as reproducible.",
            file=sys.stderr,
        )
    known = any(r["noise"] is not None for r in rows)
    new = sum(r["a"] is None for r in rows)
    print(
        f"pysayme: {len(found)} regressions among {len(rows)} deltas"
        + (f" ({new} new measures, details in churn diff)" if new else "")
        + ("" if known else NO_NOISE),
        file=sys.stderr,
    )
    return 1 if found else 0
