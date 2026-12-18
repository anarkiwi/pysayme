"""Modules whose test coverage is under a floor, from coverage's JSON report.

    python tools/coverage_floor.py [REPORT] [--floor PERCENT] [--under PREFIX]

REPORT defaults to ``coverage.json`` (``pytest --cov-report=json``). One total lets a
module nobody tests hide behind the rest, so each module under PREFIX (``src/pysayme/``)
is held to the floor on its own. `EXCEPTIONS` gives a module that cannot reach it yet a
lower floor, with the reason. Prints ``module: percent < floor`` for each module under
its floor, and each exception a module no longer needs (it reaches the default floor: the
table only shrinks), and exits 1 if there is either.

The report must come from a run with the optional array libraries installed (the
``arrays`` dependency group), which the code that reads them needs to be run at all.
"""

from __future__ import annotations

import argparse
import json
import sys

#: Percent of a module's lines and branches the tests must run.
FLOOR = 85.0
PREFIX = "src/pysayme/"
#: ``module path under PREFIX -> (floor, why it is lower)``.
EXCEPTIONS: dict[str, tuple[float, str]] = {}


def load(path: str, prefix: str = PREFIX) -> dict[str, float]:
    """``module path under prefix -> percent covered`` of the report at `path`."""
    with open(path, encoding="utf-8") as report:
        files = json.load(report)["files"]
    return {
        name[len(prefix) :]: one["summary"]["percent_covered"]
        for name, one in files.items()
        if name.startswith(prefix)
    }


def below(percents: dict, floor: float = FLOOR, exceptions=None) -> list[tuple]:
    """``(module, percent, its floor)`` of each module under its floor, the lowest
    first."""
    table = EXCEPTIONS if exceptions is None else exceptions
    floors = {name: table.get(name, (floor,))[0] for name in percents}
    low = [(n, p, floors[n]) for n, p in percents.items() if p < floors[n]]
    return sorted(low, key=lambda row: (row[1], row[0]))


def stale(percents: dict, floor: float = FLOOR, exceptions=None) -> list[str]:
    """The exceptions no module needs: it reaches `floor`, or is not in the report."""
    table = EXCEPTIONS if exceptions is None else exceptions
    return sorted(n for n in table if percents.get(n, floor) >= floor)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("report", nargs="?", default="coverage.json")
    parser.add_argument("--floor", type=float, default=FLOOR)
    parser.add_argument("--under", default=PREFIX)
    args = parser.parse_args(argv)
    percents = load(args.report, args.under)
    if not percents:
        print(f"no module under {args.under} in {args.report}")
        return 1
    low, unused = below(percents, args.floor), stale(percents, args.floor)
    for name, percent, floor in low:
        print(f"{name}: {percent:.1f} < {floor:g}")
    for name in unused:
        print(f"{name}: its exception is not needed")
    least = min(percents, key=percents.get)
    print(
        f"{len(percents)} modules, the least covered {least} "
        f"({percents[least]:.1f}); floor {args.floor:g}"
    )
    return 1 if low or unused else 0


if __name__ == "__main__":
    sys.exit(main())
