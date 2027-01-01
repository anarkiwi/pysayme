"""pytest plugin: one ``pysayme`` test item on full runs of a project whose
pyproject.toml has a ``[tool.pysayme]`` table, or whenever ``--pysayme`` is given;
with ``trace = true`` or ``--pysayme-trace``, the run is also traced and gated on
computation repeated on identical input.

pytest imports this module in every run of an environment pysayme is installed in, so it
imports only what its options and `pytest_configure` need; the gate, the tracer and the
libraries they import are loaded by the hooks of a run that is gated or traced."""

# pylint: disable=import-outside-toplevel

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import sys
import time
import warnings

import pytest

from .pyproject import has_section


def pytest_addoption(parser):
    group = parser.getgroup("pysayme")
    group.addoption(
        "--pysayme",
        action="store_true",
        default=None,
        help="check for code duplicating dependencies even when tests are selected",
    )
    group.addoption(
        "--pysayme-behaviour",
        action="store_true",
        default=None,
        help="also gate on functions behaving like dependency callables",
    )
    group.addoption(
        "--pysayme-vectorize",
        action="store_true",
        default=None,
        help="also gate on Python loops that numpy would do faster",
    )
    group.addoption(
        "--pysayme-trace",
        action="store_true",
        default=None,
        help="also trace the run and gate on computation repeated on identical input",
    )
    group.addoption(
        "--pysayme-trace-only",
        action="store_true",
        default=False,
        help="trace the run and judge it, without the static gate (pysayme check --trace)",
    )
    group.addoption(
        "--pysayme-trace-result",
        default=None,
        metavar="PATH",
        help="with --pysayme-trace-only, write the judgement here as JSON",
    )
    group.addoption(
        "--no-pysayme",
        action="store_true",
        default=False,
        help="do not check for code duplicating dependencies",
    )


def _pyproject(config):
    inipath = config.inipath
    if inipath is not None and inipath.name == "pyproject.toml":
        return inipath
    return config.rootpath / "pyproject.toml"


def pytest_configure(config):
    config.addinivalue_line("markers", "pysayme: dependency-duplication gate")
    if config.option.no_pysayme:
        config.option.pysayme = False
    elif config.option.pysayme is None:
        source = getattr(config, "args_source", None)
        full = source is not pytest.Config.ArgsSource.ARGS
        config.option.pysayme = "auto" if full else False
    pyproject = _traced(config)
    if pyproject is not None:
        _start_trace(config, pyproject)


def _gated(config, pyproject):
    """Whether this run includes the pysayme gate."""
    want = config.option.pysayme
    return want is True or (want == "auto" and has_section(pyproject))


def _traced(config):
    """The pyproject.toml whose settings trace this run, or None: an xdist worker
    traces when its controller says so; otherwise a run traces with
    ``--pysayme-trace-only``, or when it is gated and ``trace = true`` or
    ``--pysayme-trace`` asks."""
    workerinput = getattr(config, "workerinput", None)
    if workerinput is not None:
        return workerinput.get("pysayme_trace")
    pyproject = _pyproject(config)
    only = config.option.pysayme_trace_only
    if not (only or _gated(config, pyproject)):
        return None
    from . import config as _config

    try:
        cfg = _config.load_config(pyproject, discover=False)
    except ValueError as err:
        if only:
            raise pytest.UsageError(str(err)) from err
        return None  # the gate item reports it
    return pyproject if only or cfg.trace or config.option.pysayme_trace else None


def _xdist_controller(config):
    """Whether this process hands tests to xdist workers rather than running them."""
    return (
        not hasattr(config, "workerinput")
        and config.getoption("dist", "no") != "no"
        and bool(config.getoption("tx", None))
    )


def _start_trace(config, pyproject):
    """Trace this process, unless it is an xdist controller, which runs no tests;
    the process that saw every test clears the last run's files and judges."""
    from . import arrays, backend, trace

    trace.use(pyproject)
    output = trace.settings()["output"]
    judge = TraceGate(config, pyproject)
    config.pluginmanager.register(judge, "pysayme-trace-gate")
    workerinput = getattr(config, "workerinput", None)
    if workerinput is not None:
        output += f".{workerinput['workerid']}"
    else:
        trace.clear(output)
        say(f"tracing repeated computation into {os.path.relpath(output)}")
    memory = facts_path(trace.settings()["output"])
    if workerinput is None:
        pathlib.Path(memory).unlink(missing_ok=True)
        if trace.settings()["memory"]:
            say(f"arrays facts beside the trace in {os.path.relpath(memory)}")
    if trace.settings()["memory"] and not _xdist_controller(config):
        watch = arrays.Watch(arrays.MIN_BYTES)
        config.pluginmanager.register(
            backend.Plugin(memory, watch, arrays.MIN_BYTES), "pysayme-trace-arrays"
        )
    if not _xdist_controller(config):
        trace.start_run(config, output)
        if not config.pluginmanager.is_registered(trace):
            config.pluginmanager.register(trace, "pysayme-trace")


def facts_path(output: str) -> str:
    """Where a traced run with ``trace-memory`` writes the arrays backend's facts: beside
    the trace file `output`, one file every xdist worker appends to."""
    return output + ".arrays.jsonl"


class TraceGate:
    """The traced run's judge: counts test outcomes and, at the end of the session
    on the process that saw every test, gates on the trace files."""

    def __init__(self, config, pyproject):
        self.config = config
        self.pyproject = pyproject
        self.worker = hasattr(config, "workerinput")
        self.failed, self.errors = [], []
        self.passed = 0
        self.deselected = 0
        self.result = None
        self.start = time.monotonic()

    @pytest.hookimpl(optionalhook=True)
    def pytest_configure_node(self, node):
        node.workerinput["pysayme_trace"] = str(self.pyproject)

    def pytest_deselected(self, items):
        """Count tests a selection left out; a worker hands its count to the controller."""
        self.deselected += len(items)
        workeroutput = getattr(self.config, "workeroutput", None)
        if workeroutput is not None:
            workeroutput["pysayme_deselected"] = self.deselected

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node, error):
        del error
        output = getattr(node, "workeroutput", None) or {}
        self.deselected = max(self.deselected, output.get("pysayme_deselected", 0))

    def pytest_runtest_logreport(self, report):
        if report.failed:
            (self.failed if report.when == "call" else self.errors).append(
                report.nodeid
            )
        elif report.passed and report.when == "call":
            self.passed += 1

    def pytest_collectreport(self, report):
        if report.failed:
            self.errors.append(report.nodeid)

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session):
        if self.worker:
            return
        from . import config as _config
        from . import gate, trace

        running = trace.current()
        if running is not None:
            running.dump()
        try:
            projects = {}
            calls = trace.read(trace.settings()["output"], projects=projects)
        except FileNotFoundError:
            calls = []
        cfg = _config.load_config(self.pyproject, discover=False)
        self.result = gate.check_trace(cfg, calls, self.deselected, projects)
        say(
            f"traced {len(calls)} calls: {len(self.result.new)} new repeats, "
            f"{len(self.result.found)} found in {time.monotonic() - self.start:.1f}s"
        )
        path = self.config.option.pysayme_trace_result
        if path:
            with open(path, "w", encoding="utf-8") as out:
                json.dump(
                    {
                        "result": dataclasses.asdict(self.result),
                        "counts": self.result.counts(),
                        "passed": self.passed,
                        "failed": self.failed,
                        "errors": self.errors,
                    },
                    out,
                )
        if not self.result.ok and not self.config.option.pysayme_trace_only:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_unconfigure(self):
        from . import trace

        trace.use("pyproject.toml")

    def pytest_terminal_summary(self, terminalreporter):
        if self.result is None or self.config.option.pysayme_trace_only:
            return
        text = str(self.result)
        if text:
            ok = self.result.ok
            terminalreporter.write_sep("=", "pysayme trace", red=not ok, green=ok)
            terminalreporter.write_line(text)


def xdist_workers(config):
    """The number of pytest-xdist workers when `config` is a worker's, else 0."""
    workerinput = getattr(config, "workerinput", None)
    if workerinput is None:
        return 0
    count = workerinput.get("workercount") or os.environ.get(
        "PYTEST_XDIST_WORKER_COUNT"
    )
    return int(count or 1)


def share(cfg, workers):
    """Give `cfg` one xdist worker's share of the machine: unless set, `jobs` is
    the CPUs over `workers` and `child-memory` an even share of the memory between
    every worker's children and parents."""
    from . import runtime

    if workers > 1:
        if not cfg.jobs:
            cfg.jobs = max(1, runtime.cpu_total() // workers)
        if not cfg.child_memory:
            cfg.child_memory = runtime.memory_total() // (workers * (cfg.jobs + 1))
    return cfg


def say(text):
    """Write a progress line to stderr, which ``-s`` shows live and ``-rA``
    after the run."""
    print(f"pysayme: {text}", file=sys.stderr, flush=True)


class PysaymeWarning(UserWarning):
    """Notices of a gate that passed: narrowings without a reason, unchecked
    code."""


class GateFile(pytest.File):
    """pyproject.toml, holding the gate item."""

    def collect(self):
        yield GateItem.from_parent(self, name="pysayme")


class GateItem(pytest.Item):
    """Fails listing duplicated dependency code and stale allowlist entries."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.add_marker("pysayme")

    def runtest(self):
        from . import config as _config
        from . import gate, runtime, trace

        behaviour = self.config.option.pysayme_behaviour
        vec = self.config.option.pysayme_vectorize
        cfg = _config.load_config(self.path, behaviour=behaviour, vectorize=vec)
        workers = xdist_workers(self.config)
        share(cfg, workers)
        memory = f"{cfg.child_memory >> 20} MiB" if cfg.child_memory else "default"
        where = f", one of {workers} xdist workers" if workers else ""
        say(
            f"checking {', '.join(cfg.roots)} against "
            f"{trace.plural(len(cfg.dists), 'distribution')} "
            f"(jobs={cfg.jobs or runtime.cpu_total()}, "
            f"child-memory={memory}{where})"
        )
        start = time.monotonic()
        with trace.paused():
            result = gate.check(cfg)
        say(
            f"{len(result.new)} new, {len(result.found)} found in "
            f"{time.monotonic() - start:.1f}s"
        )
        if not result.ok:
            raise GateFailure(str(result))
        notices = result.notices()
        if notices:
            warnings.warn(PysaymeWarning(notices))

    def repr_failure(self, excinfo, style=None):
        if isinstance(excinfo.value, GateFailure):
            return str(excinfo.value)
        return super().repr_failure(excinfo, style)

    def reportinfo(self):
        return self.path, None, "pysayme"


class GateFailure(Exception):
    """The gate found duplicates or allowlist problems."""


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(session, config, items):
    pyproject = _pyproject(config)
    if not config.option.pysayme_trace_only and _gated(config, pyproject):
        items += GateFile.from_parent(session, path=pyproject).collect()
