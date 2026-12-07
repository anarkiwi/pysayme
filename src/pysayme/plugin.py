"""pytest plugin: one ``pysayme`` test item on full runs of a project whose
pyproject.toml has a ``[tool.pysayme]`` table, or whenever ``--pysayme`` is given."""

from __future__ import annotations

import os
import sys
import time
import warnings

import pytest

from . import config as _config
from . import gate, runtime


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
    if workers > 1:
        if not cfg.jobs:
            cfg.jobs = max(1, (os.cpu_count() or 1) // workers)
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
        behaviour = self.config.option.pysayme_behaviour
        vec = self.config.option.pysayme_vectorize
        cfg = _config.load_config(self.path, behaviour=behaviour, vectorize=vec)
        workers = xdist_workers(self.config)
        share(cfg, workers)
        memory = f"{cfg.child_memory >> 20} MiB" if cfg.child_memory else "default"
        where = f", one of {workers} xdist workers" if workers else ""
        n = len(cfg.dists)
        say(
            f"checking {', '.join(cfg.roots)} against {n} "
            f"distribution{'s' if n != 1 else ''} (jobs={cfg.jobs or os.cpu_count()}, "
            f"child-memory={memory}{where})"
        )
        start = time.monotonic()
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
    want = config.option.pysayme
    if want is True or (want == "auto" and _config.has_section(pyproject)):
        items += GateFile.from_parent(session, path=pyproject).collect()
