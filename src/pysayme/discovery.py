"""Opt-in pytest survey of repeated test helpers and resource acquisition."""

import ast
import cProfile
import functools
import inspect
import json
import time
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextvars import ContextVar
from pathlib import Path
from os import environ

import pytest

from .fingerprint import fingerprint
from .trace import testing

_RESOURCES = {
    function.__code__: f"{function.__module__}:{function.__qualname__}"
    for function in (
        subprocess.Popen.__init__,
        ThreadPoolExecutor.__init__,
        ProcessPoolExecutor.__init__,
        ThreadPoolExecutor.shutdown,
        ProcessPoolExecutor.shutdown,
    )
}
_ROWS = pytest.StashKey[list]()


_CURRENT = ContextVar("discovery_item", default=None)


def _instrument(owner, method):
    function = getattr(owner, method)
    signature = inspect.signature(function)
    name = "ast:parse" if owner is ast else f"pathlib:Path.{method}"

    @functools.wraps(function)
    def measured(*args, **kwargs):
        item = _CURRENT.get()
        if item is None:
            return function(*args, **kwargs)
        start = time.perf_counter()
        result = function(*args, **kwargs)
        elapsed = time.perf_counter() - start
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = bound.arguments
        if "self" in arguments:
            arguments["self"] = arguments["self"].absolute()
        key = fingerprint(arguments)
        if key:
            item.config.stash[_ROWS].append((name, item.nodeid, 1, elapsed, key))
        return result

    return measured


def pytest_configure(config):
    config.stash[_ROWS] = []
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    for owner, name in ((ast, "parse"), (Path, "read_text"), (Path, "read_bytes")):
        patch.setattr(owner, name, _instrument(owner, name))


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
    token = _CURRENT.set(item)
    try:
        with cProfile.Profile() as profile:
            yield
    finally:
        _CURRENT.reset(token)
    config = item.config
    for entry in profile.getstats():
        name = _name(entry.code, config.rootpath)
        if name:
            config.stash[_ROWS].append(
                (name, item.nodeid, entry.callcount, entry.totaltime, None)
            )


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node):
    node.config.stash[_ROWS].extend(
        getattr(node, "workeroutput", {}).get("discovery", [])
    )


def ranked(rows):
    """Group across workers and rank repeated operations by inclusive time."""
    groups = {}
    for name, consumer, count, elapsed, key in rows:
        row = groups.setdefault(
            (name, key),
            {
                "name": name,
                "fingerprint": key,
                "calls": 0,
                "seconds": 0.0,
                "consumers": set(),
            },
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
