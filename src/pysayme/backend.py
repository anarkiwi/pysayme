"""The pytest life of a facts backend that watches a whole session (docs/efficiency/memory.md).

The tracemalloc survey and focus (`pysayme.peak`), the arrays backend and the copies backend
each run a *watch* over the session and supply only what it measures:

- ``start() -> bool``: start watching (its ``sys.monitoring`` tool id, ``tracemalloc``);
  False when it cannot;
- ``begin(test)``: before each test's setup: what it measures from now on is `test`'s;
- ``stop()``: stop watching and give back what `start` took;
- ``records() -> list[dict]``: its facts, a ``run`` header (`churn.run_header`) first;
- ``renew(test)``: in a worker process a test started (`pysayme.workers`): drop what the
  watch held (the parent's, inherited at a fork) and measure for `test`.

`Plugin` runs a watch over a pytest session and appends its records to the facts file when
the session ends, if the process ran a test (an xdist controller runs none: its workers
write). `configure` registers one from its environment variable (`churn.configure`) and
follows the workers its tests start; `follow` hands `pysayme.workers` the watch a worker
runs.
"""

from __future__ import annotations

from . import churn, workers


class Plugin:
    """`watch` over a session; its records appended to `path` when the session ends.
    `floor`: the recording floor it was configured with."""

    def __init__(self, path: str, watch, floor: int = 0):
        self.path = path
        self.watch = watch
        self.floor = floor
        self.count = 0

    def pytest_sessionstart(self, session):  # pylint: disable=unused-argument
        self.watch.start()

    def pytest_runtest_setup(self, item):
        self.count += 1
        self.watch.begin(item.nodeid)

    def pytest_sessionfinish(self, session):  # pylint: disable=unused-argument
        self.watch.stop()
        if self.count:  # not an xdist controller: its workers ran the tests
            churn.append(self.path, self.watch.records())


def configure(config, env: str, floor: int, make, name: str, backend=None):
    """Register as `name` a `Plugin` over ``make(floor)`` when `env` names a facts file
    (``<env>_MIN_BYTES`` overrides `floor`), and with `backend` follow the workers its
    tests start; the plugin, or None."""
    made = churn.configure(
        config, env, floor, lambda path, low: Plugin(path, make(low), low), name
    )
    if made is not None and backend is not None:
        workers.register(config, backend, made.path, made.floor, made.watch)
    return made


def follow(backend: str, kind: type, make) -> None:
    """`backend`'s collection in a worker (`pysayme.workers`): the watch of type `kind` a
    fork inherited, else ``make(floor)`` started; renewed for the test that started the
    worker, and its records written as the worker ends."""

    def child(spec: dict, held):
        return workers.watched(
            spec,
            held if isinstance(held, kind) else None,
            lambda: make(spec["floor"]),
            kind.renew,
            kind.records,
        )

    workers.collector(backend)(child)
