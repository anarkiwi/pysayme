"""The pytest life of a facts backend (docs/efficiency/memory.md).

The tracemalloc survey and focus (`pysayme.peak`) and the memray (`pysayme.allocs`),
arrays, copies, process and gil backends each supply a *watch*, which holds only what the
backend measures:

- ``start() -> bool``: before the first test: take what the session needs (a
  ``sys.monitoring`` tool id, ``tracemalloc``); False when it cannot;
- ``begin(test)``: before `test`'s setup: what it measures from now on is `test`'s;
- ``end(test)`` (optional): after `test`'s teardown;
- ``fail()`` (optional): a setup, call or teardown of the test under way failed;
- ``stop()``: after the last test: give back what `start` took;
- ``records() -> list[dict]``: its facts, a ``run`` header (`churn.run_header`) first;
- ``spec() -> dict`` (optional): the settings of its own a worker process needs to
  measure as it does (`pysayme.workers` hands them to the worker);
- ``renew(test)``: in a worker process a test started: drop what the watch held (the
  parent's, inherited at a fork) and measure for `test`.

`Plugin` runs a watch over a pytest session and appends its records to the facts file when
the session ends, if the process ran a test (an xdist controller runs none: its workers
write). `configure` registers one from its environment variable (`churn.configure`) and
follows the workers its tests start; `follow` hands `pysayme.workers` the watch a worker
runs.
"""

from __future__ import annotations

import pytest

from . import churn, recovery, workers


def _nothing(*_args) -> None:
    """What a watch does at a step it does not define."""


class Plugin:
    """`watch` over a session; its records appended to `path` when the session ends.
    `floor`: the recording floor it was configured with; `count`: the tests this process
    ran."""

    def __init__(self, path: str, watch, floor: int = 0):
        self.path = path
        self.watch = watch
        self.floor = floor
        self.count = 0
        self.journal = recovery.Journal()

    def pytest_sessionstart(self, session):  # pylint: disable=unused-argument
        self.watch.start()

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(
        self, item, nextitem
    ):  # pylint: disable=unused-argument
        """A test, from before its setup to after its teardown."""
        self.count += 1
        self.journal.begin(item.nodeid)
        self.watch.begin(item.nodeid)
        try:
            yield
        finally:
            getattr(self.watch, "end", _nothing)(item.nodeid)
            self.journal.complete(self.watch)

    def pytest_runtest_logreport(self, report):
        if report.failed:
            getattr(self.watch, "fail", _nothing)()

    def pytest_sessionfinish(self, session):  # pylint: disable=unused-argument
        self.watch.stop()
        if self.count:  # not an xdist controller: its workers ran the tests
            self.journal.publish(self.path, self.watch.records())


def configure(config, env: str, floor: int, make, name: str, backend=None):
    """Register as `name` a `Plugin` over ``make(floor)`` when `env` names a facts file
    (``<env>_MIN_BYTES`` overrides `floor`), and with `backend` follow the workers its
    tests start, which are handed the watch's ``spec()``; the plugin, or None."""
    made = churn.configure(
        config, env, floor, lambda path, low: Plugin(path, make(low), low), name
    )
    if made is not None and backend is not None:
        extra = getattr(made.watch, "spec", dict)()
        workers.register(config, backend, made.path, made.floor, made.watch, **extra)
    return made


def follow(backend: str, make, kind: type | None = None, records=None) -> None:
    """`backend`'s collection in a worker (`pysayme.workers`): the watch a fork inherited
    when it is a `kind` (None: never), else ``make(spec)`` started; renewed for the test
    that started the worker, and ``records(watch)`` (its ``records()`` by default)
    written as the worker ends."""

    def child(spec: dict, held, how: str):  # pylint: disable=unused-argument
        return workers.watched(
            spec,
            held if kind is not None and isinstance(held, kind) else None,
            lambda: make(spec),
            lambda watch, test: watch.renew(test),
            records or (lambda watch: watch.records()),
        )

    workers.collector(backend)(child)
