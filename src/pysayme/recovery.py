"""Per-pytest-process journals for interrupted churn collections."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile

from . import cgroup, churn

DIRECTORY = "PYSAYME_RECOVERY"


class Journal:
    """One JSON line per test boundary. A final incomplete line is uncommitted."""

    def __init__(self):
        folder = os.environ.get(DIRECTORY)
        self.path = Path(folder) / f"{os.getpid()}.journal" if folder else None
        self.offset = 0

    def write(self, value):
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value) + "\n")

    def begin(self, test):
        if self.path:
            self.write(test)

    def complete(self, watch):
        if not self.path:
            return
        if hasattr(watch, "rows"):
            rows = watch.records() if not self.offset else watch.rows[self.offset :]
            self.offset = len(watch.rows)
        else:
            rows = watch.checkpoint()
        self.write(rows)

    def publish(self, path, records):
        """Commit the final process snapshot atomically before dropping its journal."""
        if self.path is None:
            churn.append(path, records)
            return
        pending = self.path.with_suffix(".pending")
        churn.append(pending, records)
        pending.replace(self.path.with_suffix(".complete"))
        self.finish()

    def finish(self):
        if self.path:
            self.path.unlink(missing_ok=True)


_KEYS = {
    "run": (), "function": ("func",), "totals": ("func",), "volume": ("func",),
    "site": ("line", "within"), "tracemalloc": ("test",),
    "array": ("func", "index", "dtype"), "replica": ("func", "index", "held"),
    "kernel": ("line", "func", "kernel"), "retain": ("func", "where"),
    "copy": ("line", "func", "callable", "from", "to", "direction"),
}  # fmt: skip


def _read(path):
    """Keep the last snapshot of each aggregate and every completed test."""
    latest, calls, tests = {}, {}, []
    active = None
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            batch = json.loads(line)
            if isinstance(batch, str):
                active = batch
                continue
            active = None
            for row in batch:
                kind = row["kind"]
                if kind == "function":
                    calls[row["func"]] = []
                if kind == "call":
                    calls[row["func"]].append(row)
                elif kind in _KEYS:
                    latest[kind, *(row[k] for k in _KEYS[kind])] = row
                else:
                    tests.append(row)
    return active, [
        *latest.values(),
        *(r for group in calls.values() for r in group),
        *tests,
    ]


def interrupted(folder, code, before, path):
    """Recover completed tests from abandoned journals, including lost xdist workers."""
    folder = Path(folder)
    for snapshot in sorted(folder.glob("*.complete")):
        with snapshot.open("rb") as src, open(path, "ab") as out:
            shutil.copyfileobj(src, out)
        snapshot.with_suffix(".journal").unlink(missing_ok=True)
        snapshot.unlink()
    journals = sorted(folder.glob("*.journal"))
    if not journals and code >= 0:
        return False
    killed = cgroup.oom_kills()
    message = f"pysayme: pytest exited {code}"
    if code < 0:
        message += f" ({signal.Signals(-code).name})"
    if before is not None and killed is not None and killed > before:
        message += (
            f", cgroup out-of-memory kill (memory.events oom_kill {before} -> {killed})"
        )
    print(message, file=sys.stderr)
    for journal in journals:
        active, rows = _read(journal)
        if active:
            print(f"pysayme: interrupted test {active}", file=sys.stderr)
        if rows:
            churn.append(path, rows)
    return True


def preserve(path, output, append):
    """Keep complete records without mixing an interrupted run into a baseline."""
    source = Path(path)
    if not source.exists() or not source.stat().st_size:
        print("pysayme: no facts were written", file=sys.stderr)
        return
    target = Path(output)
    if append and target.exists():
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=target.name + ".partial-", delete=False
        ) as saved:
            target = Path(saved.name)
    with source.open("rb") as stream, target.open("wb") as out:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if row.get("kind") == "run":
                row["partial"] = True
                line = json.dumps(row).encode() + b"\n"
            out.write(line)
    print(f"pysayme: partial facts saved to {target}", file=sys.stderr)
