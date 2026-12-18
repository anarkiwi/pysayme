"""What importing a module costs a fresh interpreter: the time, and the modules it loads.

    python tools/import_cost.py MODULE [MODULE ...] [--runs N] [--after MODULE]
                                [--heavy NAME ...]

Each MODULE is imported in `--runs` fresh interpreters (5), after ``--after`` (a module
whose own cost is left out, as ``pytest`` is for a plugin pytest imports). Prints one line
a MODULE: the median time of its import, how many modules it loads, and which of the
``--heavy`` top-level packages (``numpy``, ``scipy``, ``torch``) are among them.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys

from tqdm import tqdm

HEAVY = ("numpy", "scipy", "torch")
CHILD = """
import importlib, json, sys, time
after = sys.argv[2]
if after:
    importlib.import_module(after)
before = set(sys.modules)
start = time.perf_counter()
importlib.import_module(sys.argv[1])
took = time.perf_counter() - start
print(json.dumps({"seconds": took, "loaded": sorted(set(sys.modules) - before)}))
"""


def once(module: str, after: str = "") -> dict:
    """``{"seconds", "loaded"}`` of importing `module` in a fresh interpreter that has
    imported `after`."""
    got = subprocess.run(
        [sys.executable, "-c", CHILD, module, after],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(got.stdout)


def cost(module: str, runs: int, after: str = "", progress=None) -> dict:
    """The median seconds of `runs` imports of `module`, and the modules it loads."""
    seen = []
    for _ in range(runs):
        seen.append(once(module, after))
        if progress is not None:
            progress.update()
    return {
        "seconds": statistics.median(one["seconds"] for one in seen),
        "loaded": seen[-1]["loaded"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("modules", nargs="+", metavar="MODULE")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--after", default="")
    parser.add_argument("--heavy", nargs="*", default=list(HEAVY))
    args = parser.parse_args(argv)
    total = args.runs * len(args.modules)
    rows = []
    with tqdm(total=total, unit="import", file=sys.stderr, leave=False) as progress:
        for module in args.modules:
            rows.append((module, cost(module, args.runs, args.after, progress)))
    for module, got in rows:
        tops = {name.split(".", 1)[0] for name in got["loaded"]}
        heavy = sorted(tops.intersection(args.heavy)) or ["none"]
        print(
            f"{module}: {got['seconds']:.3f}s, {len(got['loaded'])} modules, "
            f"heavy: {', '.join(heavy)}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
