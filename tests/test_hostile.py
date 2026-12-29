"""What a pool child sends is untrusted: a task that writes to, forges on or closes
the child's result descriptor fails by its deadline and costs the pool nothing else.

Run as a script, ``test_hostile.py KIND SCRATCH`` maps one hostile task of KIND
among honest ones and prints what the pool made of them as JSON.
"""

import json
import multiprocessing
import os
import pickle
import signal
import stat
import subprocess
import sys
import time
import types
from pathlib import Path

import psutil
import pytest

from pysayme import probe, runtime

#: Seconds a task gets, by whether it is ("honest", n). A fresh child's start
#: counts against its first task, and a hostile task is run again on a fresh
#: child, so its deadline covers a start too; only a task that sleeps spends it.
DEADLINES = {True: 60.0, False: 30.0}
#: Seconds the whole script gets: a pool that hangs fails the test instead.
PATIENCE = 240
HONEST = [1, 2, 3, None, 5, 6]


class Runs:  # pylint: disable=too-few-public-methods
    """A pickle that touches `path` in whoever loads it."""

    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return Path.touch, (Path(self.path),)


def descriptors():
    """{descriptor: what it is open on} of this process."""
    out = {}
    for name in os.listdir("/dev/fd"):
        fd = int(name)
        try:
            info = os.fstat(fd)
        except OSError:
            continue
        if stat.S_ISSOCK(info.st_mode):
            out[fd] = "socket"
        elif stat.S_ISFIFO(info.st_mode):
            out[fd] = "pipe"
        elif os.path.samestat(info, os.stat(os.devnull)):
            out[fd] = os.devnull
        else:
            out[fd] = "other"
    return out


def result_fd():
    (fd,) = (fd for fd, what in descriptors().items() if what == "socket")
    return fd


def frame(payload):
    return runtime.FRAME.pack(len(payload)) + payload


def garbage(fd, _scratch):
    os.write(fd, b"scribble\n" * 8)


def junk(fd, _scratch):
    os.write(fd, frame(b"\xff neither JSON nor text"))


def partial_then_sleep(fd, _scratch):
    os.write(fd, runtime.FRAME.pack(64) + b"[1")
    time.sleep(600)


def partial_then_exit(fd, _scratch):
    os.write(fd, runtime.FRAME.pack(64) + b"[1")
    os._exit(0)


def forged(fd, _scratch):
    os.write(fd, frame(json.dumps(["0" * 16, 7]).encode()))


def forged_pickle(fd, scratch):
    os.write(fd, frame(pickle.dumps(Runs(scratch / "ran"))))


def stolen_token(fd, scratch):
    token = sys._getframe(2).f_locals["token"]  # pylint: disable=protected-access
    (scratch / "stole").write_text(token, encoding="ascii")
    os.write(fd, frame(json.dumps([token, {"t": ["not", "a", "number"]}]).encode()))


def closed(fd, _scratch):
    os.close(fd)


KINDS = {
    f.__name__: f
    for f in (
        garbage,
        junk,
        partial_then_sleep,
        partial_then_exit,
        forged,
        forged_pickle,
        stolen_token,
        closed,
    )
}


def hostile(task):
    """An honest task's number; a hostile one's pid noted in its scratch directory,
    then what its kind does to the result descriptor, then 7."""
    kind, arg = task
    if kind == "honest":
        return arg
    scratch = Path(arg)
    with open(scratch / "pids", "a", encoding="ascii") as pids:
        pids.write(f"{os.getpid()}\n")
    KINDS[kind](result_fd(), scratch)
    return 7


def main(kind, scratch):
    tasks = [("honest", n) for n in HONEST]
    tasks[HONEST.index(None)] = (kind, scratch)
    start = time.monotonic()
    with runtime.Workers(hostile, 2, valid=lambda _, out: isinstance(out, int)) as pool:
        got = pool.map(tasks, lambda t: DEADLINES[t[0] == "honest"], progress=False)
    pids = Path(scratch, "pids").read_text(encoding="ascii").split()
    report = {
        "got": got,
        "spent": time.monotonic() - start,
        "pids": len(pids),
        "left": [pid for pid in pids if psutil.pid_exists(int(pid))],
        "children": len(multiprocessing.active_children()),
        "ran": os.path.exists(Path(scratch, "ran")),
    }
    print(json.dumps(report))


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_hostile_task_fails_alone_and_in_time(kind, tmp_path):
    done = subprocess.run(
        [sys.executable, __file__, kind, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=PATIENCE,
        check=False,
    )
    assert (done.returncode, done.stderr) == (0, "")
    report = json.loads(done.stdout)
    # The hostile task ran on a reused child, then again on a fresh one.
    assert report["got"] == HONEST and report["pids"] == 2
    assert not report["left"] and not report["children"] and not report["ran"]
    assert report["spent"] < PATIENCE / 2
    assert (tmp_path / "stole").exists() == (kind == "stolen_token")


def held_descriptors(_task):
    return sorted(descriptors().items())


def test_a_child_holds_only_null_stdio_its_socket_and_its_trackers_pipe():
    keep = os.open(os.devnull, os.O_RDONLY)
    os.set_inheritable(keep, True)
    try:
        with runtime.Workers(held_descriptors, 1) as pool:
            held = dict(pool.map([None], 30, progress=False)[0])
    finally:
        os.close(keep)
    assert {held.pop(fd) for fd in (0, 1, 2)} == {os.devnull}
    assert sorted(held.values()) == ["pipe", "socket"]


VALUE = {
    ("mode", True): [None, 1, -2.5, "s", b"\x00\xff", 1 + 2j],
    frozenset(("f8[]", "int")): {3, 4},
    "spec": probe.Spec((frozenset(("int",)), probe.UNKNOWN), ((), (("mode", "wrap"),))),
    "print": probe.Fingerprint((b"a", b"b"), (b"c", b"d"), True, False),
}


def kinds_of(x):
    """The type names of `x` and, in turn, of what it holds, as text."""
    name = type(x).__name__
    if isinstance(x, dict):
        return name + repr(sorted((kinds_of(k), kinds_of(v)) for k, v in x.items()))
    if isinstance(x, (set, frozenset)):
        return name + repr(sorted(map(kinds_of, x)))
    if isinstance(x, (list, tuple)):
        return name + repr(list(map(kinds_of, x)))
    return name


def test_a_packed_value_is_json_and_reads_back_with_its_types():
    pack, unpack = runtime._pack, runtime._unpack  # pylint: disable=protected-access
    back = unpack(json.loads(json.dumps(pack(VALUE))))
    assert back == VALUE and kinds_of(back) == kinds_of(VALUE)
    for unknown in (object(), Runs("x"), {1: range(3)}, types.SimpleNamespace()):
        with pytest.raises(KeyError):
            pack(unknown)


@pytest.mark.parametrize(
    "sent",
    [
        {"x": []},
        {"t": [], "s": []},
        {},
        {"b": "zz"},
        {"b": 5},
        {"c": [1]},
        {"d": [[1, 2, 3]]},
        {"d": [[[1], 2]]},
        {"s": [[1]]},
        {"t": 5},
        {"Spec": [1, 2, 3]},
        {"Fingerprint": []},
        {"__reduce__": ["os.system", "true"]},
    ],
)
def test_json_no_pack_gives_is_refused(sent):
    with pytest.raises((ValueError, TypeError, KeyError)):
        runtime._unpack(sent)  # pylint: disable=protected-access


def test_an_answer_is_a_valid_result_under_the_tasks_token():
    pool = runtime.Workers(hostile, 1, valid=lambda task, out: out == task * 2)
    try:
        answer = pool._answer  # pylint: disable=protected-access
        assert answer(b'["tok", 6]', "tok", 3) == 6
        assert answer(b'["tok", 7]', "tok", 3) is None
        assert answer(b'["other", 6]', "tok", 3) is None
        assert answer(b'["tok", {"t": [6]}]', "tok", (3,)) is None
        for malformed in (b"", b"6", b'["tok"]', b"[" * 100_000, b"\xff", b'{"a": 1}'):
            assert answer(malformed, "tok", 3) is None
    finally:
        pool.close()


def test_a_task_no_child_reads_is_given_up_at_the_deadline():
    ours, theirs = multiprocessing.Pipe()
    os.set_blocking(ours.fileno(), False)
    put = runtime.Workers._put  # pylint: disable=protected-access
    try:
        assert put(ours, b"small", time.monotonic() + 30)
        assert os.read(theirs.fileno(), 16) == b"small"
        start = time.monotonic()
        assert not put(ours, bytes(64 << 20), start + 0.5)
        assert time.monotonic() - start < 30
        assert not put(ours, b"late", time.monotonic() - 1)
    finally:
        ours.close()
        theirs.close()


def test_a_child_that_stops_reading_costs_a_deadline_not_the_task():
    task = bytes(32 << 20)
    with runtime.Workers(len, 1) as pool:
        assert pool.map([b"abc"], 30, progress=False) == [3]
        stopped = pool._idle[0][0]  # pylint: disable=protected-access
        os.kill(stopped.pid, signal.SIGSTOP)
        start = time.monotonic()
        assert pool.map([task], 10, progress=False) == [len(task)]
        assert time.monotonic() - start < 60
        assert stopped.exitcode == -signal.SIGKILL


if __name__ == "__main__":
    main(*sys.argv[1:])
