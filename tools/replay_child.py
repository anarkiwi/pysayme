"""Rerun the tasks one child ran, in order, in this process, and say how each went.

    python tools/replay_child.py TRACE.jsonl PID

Takes the tasks `trace_workers.py` recorded for child PID (its ``attempt`` lines,
the tasks from the ``result`` lines' pickles) and runs each with `probe.run` in
one process from a scratch directory, printing per task whether it gave a
fingerprint, gave None, or why its target would not resolve. A task that only
fails after certain others shows what state those others left behind.
"""

from __future__ import annotations

import base64
import json
import os
import pickle
import sys
import tempfile
import traceback

from pysayme import probe


def child_tasks(path, pid):
    """[(name, task)] of the tasks child `pid` ran, in order."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    tasks = {r["task"]: r["pickle"] for r in rows if "pickle" in r}
    names = [r["task"] for r in rows if r.get("pid") == pid and "attempt" in r]
    return [(n, pickle.loads(base64.b64decode(tasks[n]))) for n in names if n in tasks]


def outcome(task):
    """`ok`, `None`, or `raised <exception>` of one probe task."""
    try:
        probe.resolve(task[0])
    except BaseException as e:  # pylint: disable=broad-exception-caught
        return "raised " + "".join(traceback.format_exception_only(e)).strip()
    return "ok" if probe.run(task) is not None else "None"


def main(argv=None):
    path, pid = sys.argv[1:] if argv is None else argv
    os.chdir(tempfile.mkdtemp(prefix="pysayme-replay-"))
    for name, task in child_tasks(path, int(pid)):
        print(f"{name}\t{outcome(task)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
