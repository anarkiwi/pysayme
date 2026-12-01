"""Tasks whose results differ between traced runs of the same tree and config.

    python tools/compare_traces.py RUN1.jsonl RUN2.jsonl [...]

Reads the ``result`` lines `trace_workers.py` writes and prints each task whose
result digest is not the same in every run, then a count per phase.
"""

from __future__ import annotations

import collections
import json
import sys


def results(path):
    """{(phase, task): result digest} of a trace."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return {(r["result"], r["task"]): r["res"] for r in rows if "result" in r}


def differing(runs):
    """[(phase, task, [digest per run])] of the tasks the runs disagree on."""
    keys = sorted(set().union(*runs))
    out = []
    for key in keys:
        got = [run.get(key) for run in runs]
        if len(set(got)) > 1:
            out.append((*key, got))
    return out


def main(argv=None):
    paths = sys.argv[1:] if argv is None else argv
    diff = differing([results(p) for p in paths])
    for phase, task, got in diff:
        print(f"{phase}\t{task}\t{' '.join(str(g) for g in got)}")
    counts = collections.Counter(phase for phase, _, _ in diff)
    print(f"differing tasks per phase over {len(paths)} runs: {dict(counts)}")
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
