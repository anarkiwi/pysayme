"""The pytest life every facts backend shares: a watch run around each test, its records
written once by a process that ran one, and the workers its tests start followed."""

# pylint: disable=too-few-public-methods
import json

import pytest

from pysayme import backend, churn, workers


class Steps:
    """A watch that notes each step it is asked for."""

    def __init__(self, can_start=True):
        self.steps, self.can_start = [], can_start

    def start(self):
        self.steps.append("start")
        return self.can_start

    def begin(self, test):
        self.steps.append(("begin", test))

    def end(self, test):
        self.steps.append(("end", test))

    def fail(self):
        self.steps.append("fail")

    def stop(self):
        self.steps.append("stop")

    def spec(self):
        return {"depth": 3}

    def renew(self, test):
        self.steps.append(("renew", test))

    def records(self):
        return [
            {"kind": "run", "backend": "steps"},
            {"kind": "seen", "n": len(self.steps)},
        ]


class Bare:
    """A watch with the steps every watch has, and no others."""

    def __init__(self):
        self.tests = []

    def start(self):
        return True

    def begin(self, test):
        self.tests.append(test)

    def stop(self):
        self.tests.append("stopped")

    def records(self):
        return [{"kind": "run", "backend": "bare"}]


class Item:
    """A test, as the plugin's hooks see it."""

    nodeid = "t::x"


class Report:
    """A phase's outcome, as the hook sees it."""

    def __init__(self, failed):
        self.failed = failed


def test_a_process_that_ran_no_test_writes_nothing(tmp_path):
    out = tmp_path / "f.jsonl"
    watch = Steps()
    plugin = backend.Plugin(str(out), watch)
    plugin.pytest_sessionstart(None)
    plugin.pytest_sessionfinish(None)  # an xdist controller: its workers ran the tests
    assert watch.steps == ["start", "stop"] and not out.exists()


def test_a_watch_is_run_around_each_test_and_written_once(tmp_path):
    out = tmp_path / "f.jsonl"
    watch = Steps()
    plugin = backend.Plugin(str(out), watch, 7)
    plugin.pytest_sessionstart(None)
    hook = plugin.pytest_runtest_protocol(Item(), None)
    next(hook)
    assert watch.steps == ["start", ("begin", "t::x")]
    plugin.pytest_runtest_logreport(Report(False))
    plugin.pytest_runtest_logreport(Report(True))
    with pytest.raises(StopIteration):
        next(hook)
    plugin.pytest_sessionfinish(None)
    assert watch.steps == ["start", ("begin", "t::x"), "fail", ("end", "t::x"), "stop"]
    assert (plugin.count, plugin.floor) == (1, 7)
    assert churn.read_records(out) == [
        {"kind": "run", "backend": "steps"},
        {"kind": "seen", "n": 5},
    ]


def test_a_test_that_raises_is_still_ended(tmp_path):
    watch = Steps()
    plugin = backend.Plugin(str(tmp_path / "f.jsonl"), watch)
    hook = plugin.pytest_runtest_protocol(Item(), None)
    next(hook)
    with pytest.raises(KeyboardInterrupt):
        hook.throw(KeyboardInterrupt())
    assert watch.steps == [("begin", "t::x"), ("end", "t::x")]


def test_a_watch_need_not_end_tests_or_hear_of_failures(tmp_path):
    out = tmp_path / "f.jsonl"
    watch = Bare()
    plugin = backend.Plugin(str(out), watch)
    hook = plugin.pytest_runtest_protocol(Item(), None)
    next(hook)
    plugin.pytest_runtest_logreport(Report(True))
    with pytest.raises(StopIteration):
        next(hook)
    plugin.pytest_sessionfinish(None)
    assert watch.tests == ["t::x", "stopped"]
    assert churn.read_records(out) == [{"kind": "run", "backend": "bare"}]


class Config:
    """A pytest config, as far as registering plugins goes."""

    def __init__(self):
        self.registered = {}
        self.pluginmanager = self

    def register(self, plugin, name):
        self.registered[name] = plugin


@pytest.fixture(name="quiet")
def fixture_quiet(monkeypatch):
    """No worker collection of this process's own to drop, and none left behind."""
    monkeypatch.setattr(workers, "_RUNNING", [None])
    monkeypatch.delenv(workers.FOLLOW, raising=False)


@pytest.mark.usefixtures("quiet")
def test_configure_registers_the_watch_and_follows_its_workers(monkeypatch, tmp_path):
    out = tmp_path / "f.jsonl"
    config = Config()
    assert backend.configure(config, "PYSAYME_STEPS", 5, Steps, "steps", "b") is None
    assert not config.registered
    monkeypatch.setenv("PYSAYME_STEPS", str(out))
    monkeypatch.setenv("PYSAYME_STEPS_MIN_BYTES", "9")
    made = backend.configure(config, "PYSAYME_STEPS", 5, lambda low: Bare(), "bare")
    assert config.registered == {"bare": made} and made.floor == 9
    config = Config()
    made = backend.configure(
        config, "PYSAYME_STEPS", 5, lambda low: Steps(), "steps", "b"
    )
    assert set(config.registered) == {"steps", "pysayme-follow"}
    follow = config.registered["pysayme-follow"]
    assert follow.held is made.watch
    assert follow.spec == {"backend": "b", "path": str(out), "floor": 9, "depth": 3}
    follow.pytest_runtest_logstart("t::x", None)
    try:
        told = json.loads(workers.os.environ[workers.ENV])
    finally:
        follow.pytest_runtest_logfinish("t::x", None)
    assert (
        told == {**follow.spec, "test": "t::x"}
        and workers.ENV not in workers.os.environ
    )
    monkeypatch.setenv(workers.FOLLOW, "0")
    config = Config()
    backend.configure(config, "PYSAYME_STEPS", 5, lambda low: Steps(), "steps", "b")
    assert set(config.registered) == {"steps"}


def test_a_worker_renews_the_watch_a_fork_left_it_or_starts_its_own(monkeypatch):
    monkeypatch.setattr(workers, "COLLECTORS", {})
    made = []

    def make(spec):
        made.append(Steps(spec.get("can", True)))
        return made[-1]

    backend.follow("b", make, Steps)
    collect = workers.COLLECTORS["b"]
    inherited = Steps()
    got = collect({"test": "t::x"}, inherited, "fork")
    assert not made and inherited.steps == [("renew", "t::x")]
    assert got() == inherited.records() and inherited.steps[-1] == "stop"
    assert got() == []  # written once
    got = collect({"test": "t::y"}, Bare(), "fork")  # another backend's watch
    assert made[0].steps == ["start", ("renew", "t::y")]
    got.stop()
    assert got() == [] and made[0].steps[-1] == "stop"
    assert collect({"test": "t::z", "can": False}, None, "spawn") is None
    backend.follow(
        "fresh",
        make,
        records=lambda watch: [{"kind": "mine", "steps": len(watch.steps)}],
    )
    got = workers.COLLECTORS["fresh"]({"test": "t::x"}, inherited, "fork")
    assert len(made) == 3 and made[2].steps == ["start", ("renew", "t::x")]
    assert got() == [{"kind": "mine", "steps": 3}]
