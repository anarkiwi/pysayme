"""Run a pytest command again and again beside busy CPU loops, counting failed runs.

    python tools/stress_tests.py [--runs N] [--load K] [--timeout S] -- PYTEST ARGS ...

`--load` spins K processes until the runs end; exits 1 if any run failed.
"""

from __future__ import annotations

import argparse
import multiprocessing
import subprocess
import sys

from tqdm import tqdm

#: Starts of pytest's lines that name a failed test, its assertion, or a crash.
SUMMARY = ("FAILED ", "ERROR ", "INTERNALERROR> E ", "[gw", "E   ")


def spin(stop):
    """Keep a CPU busy until `stop` is set."""
    while not stop.is_set():
        sum(range(10_000))


def run_once(args, timeout):
    """(passed, last lines of output) of one pytest run of `args`."""
    try:
        done = subprocess.run(
            [sys.executable, "-m", "pytest", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as e:
        return False, f"timed out after {timeout}s\n{str(e.stdout)[-2000:]}"
    summary = [ln for ln in done.stdout.splitlines() if ln.startswith(SUMMARY)][:60]
    lines = (
        done.stdout.strip().splitlines()[-10:] + done.stderr.strip().splitlines()[-20:]
    )
    return done.returncode == 0, "\n".join(summary + lines)


def stress(args, runs, load, timeout):
    """Failed runs of `runs` runs of pytest `args` beside `load` busy processes."""
    stop = multiprocessing.Event()
    hogs = [multiprocessing.Process(target=spin, args=(stop,)) for _ in range(load)]
    for hog in hogs:
        hog.start()
    failed = 0
    try:
        with tqdm(total=runs, desc="pytest runs", unit="run") as shown:
            for _ in range(runs):
                ok, tail = run_once(args, timeout)
                if not ok:
                    failed += 1
                    print(tail, file=sys.stderr)
                shown.update()
                shown.set_postfix(failed=failed)
    finally:
        stop.set()
        for hog in hogs:
            hog.join(timeout=10)
            if hog.is_alive():
                hog.kill()
    return failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--load", type=int, default=0, help="busy processes beside")
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds per run")
    parser.add_argument("pytest", nargs=argparse.REMAINDER)
    opts = parser.parse_args(argv)
    args = opts.pytest[1:] if opts.pytest[:1] == ["--"] else opts.pytest
    failed = stress(args, opts.runs, opts.load, opts.timeout)
    print(f"runs failed: {failed}/{opts.runs}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
