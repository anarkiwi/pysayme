"""Run a pysayme command with every worker-pool task recorded as JSON lines.

    python tools/trace_workers.py TRACE.jsonl [pysayme arguments ...]

Each attempt of a task on a child writes one ``attempt`` line: the pool's phase
(its progress label), the task, the child's pid, why it ended (``ok``,
``memory``, ``timeout``, ``died`` or ``none`` for an answer of None), its
seconds, the child's resident bytes before it and its peak during it. Each task
of a phase other than ``import`` also writes one ``result`` line with a digest of
what the pool returned for it and the pickled task, so `compare_traces.py` can
diff runs and `replay_child.py` can rerun a child's tasks.
"""

from __future__ import annotations

import base64
import hashlib
import json
import pickle
import sys
import threading
import time

from pysayme import cli, runtime

LOCK = threading.Lock()
STATE = {"out": None}


def task_name(task):
    """`module:qualname|probe set` of a probe task, else the task itself."""
    if isinstance(task, str):
        return task
    try:
        return f"{task[0][1]}:{task[0][2]}|{task[3]}"
    except (TypeError, IndexError):
        return repr(task)[:200]


def result_digest(result):
    """A short digest of a pool result, None for None."""
    if result is None:
        return None
    return hashlib.blake2b(repr(result).encode(), digest_size=8).hexdigest()


def load(path):
    """The rows of the trace at `path`."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _write(row):
    with LOCK:
        STATE["out"].write(json.dumps(row) + "\n")


def _why(pool, worker, done, seconds, spent, top):
    if done:
        return "ok"
    if top > pool.memory:
        return "memory"
    if not worker[0].is_alive():
        return "died"
    return "timeout" if spent >= seconds else "none"


def install(
    attempt=runtime.Workers._attempt,  # pylint: disable=protected-access
    mapped=runtime.Workers.map,
):
    """Patch the pool so each attempt and result is written to STATE["out"]."""

    def traced_attempt(self, worker, task, seconds):
        pid, start = worker[0].pid, time.monotonic()
        before = runtime.resident(pid)
        done, out = attempt(self, worker, task, seconds)
        spent, top = time.monotonic() - start, runtime.peak(pid)
        _write(
            {
                "attempt": getattr(self, "trace_phase", ""),
                "task": task_name(task),
                "pid": pid,
                "why": _why(self, worker, done, seconds, spent, top),
                "s": round(spent, 3),
                "rss0": before,
                "peak": top,
                "limit": seconds,
            }
        )
        return done, out

    def traced_map(self, tasks, timeout, desc="work", progress=True, unit="task"):
        self.trace_phase = desc
        tasks = list(tasks)
        got = mapped(self, tasks, timeout, desc, progress, unit)
        if desc != "import":
            for task, result in zip(tasks, got):
                _write(
                    {
                        "result": desc,
                        "task": task_name(task),
                        "res": result_digest(result),
                        "pickle": base64.b64encode(pickle.dumps(task)).decode(),
                    }
                )
        return got

    runtime.Workers._attempt = traced_attempt  # pylint: disable=protected-access
    runtime.Workers.map = traced_map


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    with open(argv[0], "w", encoding="utf-8") as out:
        STATE["out"] = out
        install()
        return cli.main(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
