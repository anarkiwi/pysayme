"""Cgroup v2 counters across host and container mount layouts."""

import pytest

from pysayme import cgroup


@pytest.fixture(name="proc")
def fixture_proc(tmp_path, monkeypatch):
    monkeypatch.setattr(cgroup, "PROC_SELF", tmp_path)
    return tmp_path


def mount(proc, root="/", group="/"):
    folder = proc / "memory controller"
    point = str(folder).replace(" ", r"\040")
    (proc / "cgroup").write_text(f"2:cpu:/other\n0::{group}\n")
    (proc / "mountinfo").write_text(
        f"1 0 0:1 / {proc} rw - cgroup cpu rw\n"
        f"2 1 0:2 {root} {point} ro shared:1 - cgroup2 cgroup rw\n"
    )
    return folder


@pytest.mark.parametrize(
    "root,group,relative",
    [
        ("/", "/", ""),
        ("/", "/jobs/suite:1", "jobs/suite:1"),
        (r"/jobs\040A", "/jobs A/pytest", "pytest"),
        ("/jobs/pytest", "/jobs/pytest", ""),
    ],
)
def test_reads_current_group_each_time(proc, root, group, relative):
    folder = mount(proc, root, group) / relative
    folder.mkdir(parents=True)
    events = folder / "memory.events"
    events.write_text("oom 12\noom_kill 0\noom_group_kill 2\n")
    assert cgroup.oom_kills() == 0
    events.write_text("oom 18\noom_kill 4\noom_group_kill 3\n")
    assert cgroup.oom_kills() == 4


@pytest.mark.parametrize("content", ["oom 1\n", "oom_kill bad\n", "oom_kill -1\n"])
def test_missing_or_invalid_counter(proc, content):
    folder = mount(proc)
    folder.mkdir()
    (folder / "memory.events").write_text(content)
    assert cgroup.oom_kills() is None


def test_unavailable_or_unrelated_cgroup(proc):
    assert cgroup.oom_kills() is None
    folder = mount(proc, group="/child")
    folder.mkdir()
    (folder / "memory.events").write_text("oom_kill 12\n")
    assert cgroup.oom_kills() is None
    (proc / "cgroup").write_text("2:memory:/\n")
    assert cgroup.oom_kills() is None
    (proc / "cgroup").write_text("0::/../\n")
    (proc / "memory.events").write_text("oom_kill 8\n")
    assert cgroup.oom_kills() is None


def test_ignores_unrelated_and_malformed_mounts(proc):
    folder = mount(proc, root="/jobs", group="/jobs2")
    folder.mkdir()
    (folder / "memory.events").write_text("oom_kill 5\n")
    with (proc / "mountinfo").open("a", encoding="ascii") as info:
        info.write("broken - cgroup2 cgroup rw\n")
    assert cgroup.oom_kills() is None
