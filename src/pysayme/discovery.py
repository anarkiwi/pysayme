"""Opt-in pytest survey of repeated test helpers and resource acquisition."""

import ast
import cProfile
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from os import environ

import pytest

from .trace import testing

_RESOURCES = {
    function.__code__: f"{function.__module__}:{function.__qualname__}"
    for function in (
        Path.read_text,
        Path.read_bytes,
        ast.parse,
        subprocess.Popen.__init__,
        ThreadPoolExecutor.__init__,
        ProcessPoolExecutor.__init__,
        ThreadPoolExecutor.shutdown,
        ProcessPoolExecutor.shutdown,
    )
}
_ROWS = pytest.StashKey[list]()


def pytest_configure(config):
    config.stash[_ROWS] = []


def _name(code, root):
    if code in _RESOURCES:
        return _RESOURCES[code]
    if isinstance(code, str) or code.co_name.startswith(("<", "test_")):
        return None
    path = Path(code.co_filename)
    if path.is_relative_to(root):
        rel = path.relative_to(root).as_posix()
        if testing(rel):
            return f"{rel}:{code.co_qualname}"
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item):
    """Profile setup, call and teardown together in the pytest thread."""
    with cProfile.Profile() as profile:
        yield
    config = item.config
    for entry in profile.getstats():
        name = _name(entry.code, config.rootpath)
        if name:
            config.stash[_ROWS].append(
                (name, item.nodeid, entry.callcount, entry.totaltime)
            )


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node):
    node.config.stash[_ROWS].extend(
        getattr(node, "workeroutput", {}).get("discovery", [])
    )


def ranked(rows):
    """Group across workers and rank repeated operations by inclusive time."""
    groups = {}
    for name, consumer, count, elapsed in rows:
        row = groups.setdefault(
            name, {"name": name, "calls": 0, "seconds": 0.0, "consumers": set()}
        )
        row["calls"] += count
        row["seconds"] += elapsed
        row["consumers"].add(consumer)
    return sorted(
        (
            {**row, "consumers": sorted(row["consumers"])}
            for row in groups.values()
            if row["calls"] > 1
        ),
        key=lambda row: (-row["seconds"], row["name"]),
    )


def pytest_sessionfinish(session):
    config = session.config
    rows = config.stash[_ROWS]
    if hasattr(config, "workeroutput"):
        config.workeroutput["discovery"] = rows
        return
    path = Path(
        environ.get(
            "PYSAYME_DISCOVERY_OUTPUT", config.rootpath / ".pysayme" / "discovery.json"
        )
    )
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(ranked(rows), indent=2) + "\n", encoding="utf-8")
