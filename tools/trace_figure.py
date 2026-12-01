"""Figure of one traced run: each task's child memory before it, and its outcome.

    python tools/trace_figure.py TRACE.jsonl PHASE BUDGET_BYTES OUT.png [PID]

The top panel plots, for every attempt in PHASE, the resident memory its child
held before the task, marking the attempts ended for memory against the budget.
With PID, the bottom panel shows whether each task that child ran gave a
result, so a child that breaks after one task shows as a run of Nones.
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
# pylint: disable=wrong-import-position
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OK, BAD, RULE = "#257de0", "#f47230", "#666666"
MIB = 1 << 20


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def memory_panel(ax, rows, phase, budget):
    tries = [r for r in rows if r.get("attempt") == phase]
    for why, colour, size, label in (
        ("ok", OK, 14, "answered"),
        ("memory", BAD, 36, "ended for memory"),
    ):
        pts = [(i, r["rss0"] / MIB) for i, r in enumerate(tries) if r["why"] == why]
        if pts:
            ax.scatter(*zip(*pts), s=size, c=colour, label=label, zorder=3)
    ax.axhline(budget / MIB, color=RULE, lw=1, ls="--", label="memory budget")
    ax.set(
        xlabel=f"{phase} attempt, in order",
        ylabel="child resident memory before the task (MiB)",
        title=f"{phase}: child memory before each task",
    )
    ax.legend(loc="lower right", frameon=False)


def child_panel(ax, rows, pid):
    res = {(r["result"], r["task"]): r["res"] for r in rows if "result" in r}
    tries = [r for r in rows if r.get("pid") == pid and "attempt" in r]
    for i, r in enumerate(tries):
        none = res.get((r["attempt"], r["task"])) is None
        ax.bar(i, 1, color=BAD if none else OK, width=0.8)
    ax.set(
        xlabel=f"task index on child {pid}",
        yticks=[],
        ylim=(0, 1.4),
        title=f"child {pid}: first task {tries[0]['task']} ({tries[0]['s']:.2f} s)",
    )
    ax.legend(
        handles=[Patch(color=OK, label="result"), Patch(color=BAD, label="None")],
        loc="upper right",
        frameon=False,
    )


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    path, phase, budget, out = args[:4]
    rows = load(path)
    panels = 2 if len(args) > 4 else 1
    fig, axes = plt.subplots(panels, 1, figsize=(10, 4 * panels), squeeze=False)
    memory_panel(axes[0][0], rows, phase, int(budget))
    if panels == 2:
        child_panel(axes[1][0], rows, int(args[4]))
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    return 0


if __name__ == "__main__":
    sys.exit(main())
