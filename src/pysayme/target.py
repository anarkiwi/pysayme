"""Discover shared helpers and compare their inputs in a bounded pytest replay."""

import inspect
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
from tqdm import tqdm

from . import trace

_PASSED = pytest.StashKey[set]()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item):
    outcome = yield
    report = outcome.get_result()
    if report.when == "call" and report.passed:
        item.config.stash.setdefault(_PASSED, set()).add(report.nodeid)


def _helpers(rows, root, modules):
    """Resolve shared synchronous helpers using pytest's actual import names."""
    candidates = {}
    for row in rows:
        path, _, name = row["name"].rpartition(":")
        if len(row["consumers"]) > 1 and path.endswith(".py") and name.isidentifier():
            candidates.setdefault(str(root / path), set()).add(name)
    for module in modules:
        namespace = vars(module) if inspect.ismodule(module) else {}
        file = namespace.get("__file__")
        if not isinstance(file, str) or file not in candidates:
            continue
        for name in candidates[file]:
            function = namespace.get(name)
            if (
                inspect.isfunction(function)
                and function.__module__ == module.__name__
                and not inspect.iscoroutinefunction(function)
                and not inspect.isgeneratorfunction(function)
                and not hasattr(function, "_pytestfixturefunction")
            ):
                yield f"{module.__name__}:{name}"


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session):
    """Summarize inside the child so the computation shares the replay deadline."""
    config = session.config
    result = {"passed": sorted(config.stash.get(_PASSED, set()))}
    if trace.current() is None:
        rows = json.loads(
            Path(os.environ["PYSAYME_DISCOVERY_OUTPUT"]).read_text(encoding="utf-8")
        )
        result["helpers"] = sorted(
            set(_helpers(rows, config.rootpath, list(sys.modules.values())))
        )
        result["discovery"] = rows
    else:
        try:
            calls = trace.read(os.environ["PYSAYME_TRACE_OUTPUT"])
        except FileNotFoundError:
            calls = []
        result["cross_tests"] = trace.cross_tests(calls)
    Path(os.environ["PYSAYME_TARGET_RESULT"]).write_text(
        json.dumps(result), encoding="utf-8"
    )


def _replay(stage, directory, cwd, deadline, helpers, pytest_args):
    output = directory / f"{stage}.json"
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(
            ("COVERAGE_", "COV_CORE_", "PYTEST_XDIST_", "PYSAYME_TRACE_")
        )
        and key != "PYTEST_ADDOPTS"
    }
    env.update(
        PYTEASTRAINER_CHILD="1",
        COVERAGE_FILE=str(directory / ".coverage"),
        PYSAYME_TARGET_RESULT=str(output),
        PYSAYME_DISCOVERY_OUTPUT=str(directory / "survey.json"),
        PYSAYME_TRACE_OUTPUT=str(directory / "calls.jsonl"),
        PYSAYME_TRACE_PURE=",".join(helpers),
    )
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-o",
        "addopts=",
        "-p",
        "no:pysayme",
        "-p",
        "no:pytest_cov",
        "-p",
        "no:xdist",
        "-p",
        "no:xdist.looponfail",
        "-p",
        "pysayme.target",
        "-p",
        f"pysayme.{stage}",
        *pytest_args,
        "-o",
        f"cache_dir={directory / 'cache'}",
        "--",
        f"@{directory / 'items'}",
    ]
    if time.monotonic() >= deadline:
        raise TimeoutError("budget exhausted")
    with (
        tempfile.TemporaryFile(dir=directory) as log,
        subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        ) as child,
    ):
        try:
            status = child.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired as error:
            os.killpg(child.pid, signal.SIGKILL)
            raise TimeoutError("budget exhausted") from error
        if status:
            log.seek(max(0, log.tell() - 1500))
            raise RuntimeError(
                f"pytest exited {status}: {log.read().decode(errors='replace')}"
            )
    return json.loads(output.read_text(encoding="utf-8"))


def targeted_trace(nodeids, cwd, seconds, pytest_args=()):
    """Replay selected node IDs twice under one deadline. Requires pytest >= 8.2."""
    deadline = time.monotonic() + seconds
    result = {
        "complete": False,
        "diagnostics": [],
        "helpers": [],
        "discovery": [],
        "cross_tests": [],
    }
    items = sorted(set(nodeids))
    if (
        not items
        or not math.isfinite(seconds)
        or any(
            not item
            or item.startswith(("-", "@"))
            or len(item.splitlines()) != 1
            or item.endswith(("\r", "\n"))
            for item in items
        )
    ):
        result["diagnostics"].append("expected pytest node IDs and a finite budget")
        return result
    root = Path(cwd).resolve()
    stage = "setup"
    try:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            directory = Path(tmp)
            (directory / "items").write_text("\n".join(items) + "\n", encoding="utf-8")
            for stage in tqdm(
                ("discovery", "trace"), desc="pysayme replay", disable=None
            ):
                summary = _replay(
                    stage, directory, root, deadline, result["helpers"], pytest_args
                )
                missing = set(items) - set(summary.pop("passed"))
                result.update(summary)
                if missing:
                    raise RuntimeError(
                        f"{len(missing)} tests did not pass, including {min(missing)}"
                    )
            result["complete"] = True
    except (RuntimeError, OSError, ValueError) as error:
        result["diagnostics"].append(f"{stage}: {error}")
    return result
