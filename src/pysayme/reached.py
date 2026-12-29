"""Restrict static findings to functions and lines reached by selected pytest items."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from . import churn, sources, trace

ENV = "PYSAYME_REACHED"


def argument(p):
    """Add the test selection option to a report command."""
    p.add_argument(
        "--reached-by",
        action="append",
        metavar="NODEID",
        help="only report code executed by this pytest path or node ID (repeatable)",
    )


def records(cfg):
    """Predicate for function, site and test records of a selected run."""

    def include(record):
        if record["kind"] == "probe_skip" and record["why"] == "died":
            return True
        if "line" in record:
            path, _, number = record["line"].rpartition(":")
            number = number.partition("#")[0]
            return number.isdecimal() and cfg.includes(path, int(number))
        if "func" in record:
            path, _, name = record["func"].rpartition(":")
            return cfg.includes(path, name.replace(".<locals>.", "."))
        return "test" not in record or cfg.includes(None, record["test"])

    return include


def collect(cfg, selectors):
    """Observe the selected tests in a separate interpreter, including fixtures."""
    files = {
        os.path.realpath(path): rel
        for path, rel, _ in sources.project_files(cfg.roots, cfg.base, cfg.exclude)
    }
    with tempfile.TemporaryDirectory(prefix="pysayme-reached-") as tmp:
        manifest = Path(tmp, "files.json")
        manifest.write_text(json.dumps(files), encoding="utf-8")
        command = [sys.executable, "-m", "pytest", "-p", "no:pysayme", "-p", __name__]
        command.extend(("-q", "--", *selectors))
        done = subprocess.run(
            command, cwd=cfg.base, env={**os.environ, ENV: tmp}, check=False, stdout=2
        )
        rows = churn.read_records(Path(tmp, "hits.jsonl"))
    if done.returncode or not rows:
        print(
            f"pysayme: cannot determine reached code (pytest exited {done.returncode})",
            file=sys.stderr,
        )
        return False
    cfg.reached = {(path, location) for part in rows for path, location in part}
    cfg.trace_pytest_args = [*selectors]
    return True


def _recorder(files, hits):
    """Resolve the file once and disable each line event after its first hit."""
    paths = {}

    def line(code, lineno):
        filename = code.co_filename
        if filename not in paths:
            paths[filename] = files.get(os.path.realpath(filename))
        rel = paths[filename]
        if rel is not None:
            hits.add((rel, lineno))
            hits.add((rel, code.co_qualname.replace(".<locals>.", ".")))
        return sys.monitoring.DISABLE

    return line


@pytest.hookimpl(hookwrapper=True)
def pytest_runtestloop(session):
    """Collect worker-local hits after collection and merge them in the caller."""
    directory = Path(os.environ[ENV])
    files = json.loads((directory / "files.json").read_text(encoding="utf-8"))
    hits = set()
    tool = trace.watch(__name__, {sys.monitoring.events.LINE: _recorder(files, hits)})
    if tool is None:
        raise pytest.UsageError("no monitoring tool available for --reached-by")
    try:
        yield
    finally:
        trace.release_tool(tool)
    if session.testscollected:
        hits.update((None, item.nodeid) for item in session.items)
        churn.append(directory / "hits.jsonl", [list(hits)])
