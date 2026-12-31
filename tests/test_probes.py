"""The probes backend of the memory facts: what changing a returned array changes."""

# pylint: disable=protected-access
import io
import json
import os
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pytest

from conftest import collect, write_tree
from pysayme import churn, policy, probes, trace
from pysayme.cli import main

PROJECT = """
import numpy as np

def spectrum(x):
    return np.fft.fft(x)

def unused(x):
    return np.outer(x, x)

def smooth(x):
    return np.convolve(x, np.ones(9) / 9, mode="same")

def dither(x):
    return x + np.random.default_rng().standard_normal(x.size) * 1e-30

def peak(x):
    s = spectrum(x)
    unused(x[:256])
    half = np.abs(s[: x.size // 2])
    return int(np.argmax(half))

def level(x):
    y = smooth(x)
    return int(np.argmax(y)), bool(y.max() > 0.5)
"""

TESTS = """
import numpy as np
from proj import peak, level

def signal(n):
    t = np.arange(4096)
    return np.sin(2 * np.pi * n * t / 4096) + 0.01 * np.cos(t)

def test_peak():
    assert peak(signal(40)) == 40

def test_peak_again():
    assert peak(signal(70)) == 70

def test_level():
    assert level(signal(3)) == level(signal(3))

def test_level_again():
    assert level(signal(5))[1]

def test_fails():
    assert peak(signal(40)) == 41
"""


@pytest.fixture(name="probed", scope="module")
def fixture_probed(tmp_path_factory):
    where = tmp_path_factory.mktemp("probes")
    (where / "pyproject.toml").write_text("[tool.pysayme]\n")
    (where / "proj.py").write_text(PROJECT)
    (where / "tests").mkdir()
    (where / "tests" / "test_proj.py").write_text(TESTS)
    out = where / "f.jsonl"
    with pytest.MonkeyPatch.context() as env:
        env.setenv("OPENBLAS_NUM_THREADS", "1")
        collect(where, out, "--backend", "probes", "--min-bytes", "4096")
    return out


def test_probes_are_facts_with_a_header(probed):
    facts = churn.load(probed)
    assert facts.backends() == {"probes"}
    head = facts.headers[0]
    assert head["fills"] == list(probes.FILLS) and head["floor"] == 4096
    assert head["exactness"]["void"] == "probed"
    assert head["exactness"]["peak"] == "absent"
    spectra = [r for r in facts.probes if r["func"] == "proj.py:spectrum"]
    assert len(spectra) == 2  # at most two tests per array
    assert all(r["dtype"] == "<c16" and r["downstream"] for r in spectra)
    assert facts.skipped == [
        {
            "kind": "probe_skip",
            "test": "tests/test_proj.py::test_fails",
            "why": "failed",
        }
    ]
    by = {(r["func"], r["index"]): r for r in facts.probed()}
    assert len(by[("proj.py:spectrum", -1)]["records"]) == 2
    json.dumps(facts.probes)


def test_the_policy_reports_void_partial_and_precision(probed, capsys):
    found = policy.probe_outcomes(
        churn.load(probed), policy.Policy(probes_min_bytes=4096)
    )
    assert [r["func"] for r in found["void"]] == ["proj.py:unused"]
    halves = {(r["func"], r["half"]) for r in found["partial"]}
    assert ("proj.py:spectrum", "0:hi") in halves
    assert ("proj.py:spectrum", "0:lo") not in halves
    assert "proj.py:smooth" in [r["func"] for r in found["precision"]]
    named = [r.get("func", "") for rows in found.values() for r in rows]
    assert not any("dither" in name for name in named)
    rules = probed.parent / "p.toml"
    rules.write_text("probes-min-bytes = 4096\n")
    assert main(["churn", "report", "--policy", str(rules), str(probed)]) == 0
    text = capsys.readouterr().out
    assert "  proj.py:unused (<f8 256x256, up to 0.5 MB): in 2 tests" in text
    assert (
        "proj.py:spectrum (<c16 4096, up to 66 kB): the second half along axis 0"
        in (text)
    )
    assert "  tests/test_proj.py::test_fails: failed" in text


def test_the_sensitivity_verdict_of_a_probed_run(probed):
    found, _, notes = policy.sensitivity_verdict(
        churn.load(probed), policy.Policy(probes_min_bytes=4096)
    )
    assert "void:proj.py:unused" in found
    assert "partial:proj.py:spectrum -> axis 0 second half" in found
    assert "partial:proj.py:spectrum -> axis 0 first half" not in found
    assert "[precision:proj.py:smooth -> float64:float32]" in notes
    assert not any(k.startswith(("precision:", "void:proj.py:spectrum")) for k in found)
    assert not any("dither" in k for k in found)


def test_perturb_changes_only_what_it_may():
    a = np.arange(8.0).reshape(2, 4)
    assert probes.perturb(a, "half:1:hi@nan")
    assert np.isnan(a[:, 2:]).all() and not np.isnan(a[:, :2]).any()
    b = np.arange(8.0)
    b.flags.writeable = False
    assert not probes.perturb(b, "void@nan")
    m = np.zeros(8, bool)
    assert probes.perturb(m, "void@zero") and m.all()
    r = np.array([1 / 3] * 8)
    assert probes.perturb(r, "round") and r[0] == np.float32(1 / 3)
    assert not probes.perturb(np.arange(8), "round")
    assert not probes.perturb(np.ones(1), "half:0:lo@nan")  # too short to halve
    assert not probes.perturb(np.ones(4), "half:1:lo@nan")  # no such axis
    assert not probes.perturb(np.array(["a", "b"]), "void@zero")
    i = np.arange(4, dtype=np.int16)
    assert probes.perturb(i, "void@nan") and i[0] == 1
    assert probes.perturb(i, "void@zero") and not i.any()
    c = np.arange(14, dtype=np.int32)
    assert probes.perturb(c, "void@comb") and c[0] == c[7] == (1 << 30) - 1


def test_digest_separates_decisions_from_floats():
    class Holder:  # pylint: disable=too-few-public-methods
        """An object whose fields are digested."""

        def __init__(self, x):
            self.x = x

    one = probes.digest((3, np.array([1.0, 2.0]), {"k": [True]}, Holder(1.5), {2, 1}))
    two = probes.digest((3, np.array([1.0, 2.5]), {"k": [True]}, Holder(2.5), {1, 2}))
    three = probes.digest((4, np.array([1.0, 2.0]), {"k": [True]}, Holder(1.5), {2, 1}))
    assert one[0] != two[0] and one[1] == two[1]
    assert one[1] != three[1]
    assert probes.digest(np.array([1, None], dtype=object))[2]
    assert not probes.digest(1.5)[2] and probes.digest([])[2]
    assert probes.digest(type)[2]

    class Bad:  # pylint: disable=too-few-public-methods
        """An object whose ``__dict__`` is a property, and whose repr fails."""

        @property
        def __dict__(self):
            raise RuntimeError

        def __repr__(self):
            raise RuntimeError

    # The property is not run: the object digests by its type alone.
    assert probes.digest(Bad())[0] == probes.digest(Bad())[0] != "?"
    assert probes.digest({Bad(), Bad()}) == ("?", "?", False)  # a member fails


def test_fills_push_a_threshold_both_ways():
    for fill, peak in (("nan", None), ("zero", 0.0), ("big", 1e6 * 4)):
        a = np.array([1.0, -3.0, 2.0])
        assert probes.perturb(a, f"void@{fill}")
        assert np.isnan(a).all() if peak is None else (a == peak).all()
    i = np.arange(4, dtype=np.int16)
    assert probes.perturb(i, "half:0:hi@big") and (i[2:] == 16383).all() and i[1] == 1


def test_a_comb_stands_over_its_median():
    a = np.ones((3, 10))
    assert probes.perturb(a, "half:1:hi@comb")
    tail = a[:, 5:].reshape(-1)
    assert np.median(tail) == 0 and tail.max() == 1e30 and (a[:, :5] == 1).all()


class Item:  # pylint: disable=too-few-public-methods
    """A test, as the prober sees it."""

    nodeid = "t.py::test"


def _runs(outcomes):
    """A `run` for the prober: the observed run, then one per probe in `outcomes` order."""
    base = {
        "outcome": (("call", "passed"),), "passed": True,
        "prints": [("p.py:f", "a", "A", False), ("p.py:g", "b", "B", True),
                   ("p.py:h", "c", "C", True)],
        "candidates": {("p.py:f", -1): {"bytes": 4096, "dtype": "<f8", "ndim": 2,
                                        "shape": (8, 64), "first": 0}},
        "applied": 0,
    }  # fmt: skip
    calls = []

    def run(item, target=None, min_bytes=0):  # pylint: disable=unused-argument
        calls.append(target)
        if target is None:
            return base
        same = outcomes.get(target[2], "same")
        if same == "none":
            return {**base, "applied": 0}
        prints = list(base["prints"])
        if same == "float":
            prints[1] = ("p.py:g", "x", "B", True)
        elif same == "decision":
            prints[1] = ("p.py:g", "x", "X", True)
        return {**base, "prints": prints, "applied": 1}

    return run, calls


def test_the_prober_records_each_probe_s_outcome():
    prober = probes.Prober(min_bytes=1)
    prober.run, calls = _runs({"void@nan": "float", "half:0:lo@zero": "decision"})
    prober.probe(Item())
    assert len(prober.rows) == 1
    record = prober.rows[0]
    assert record["void"] is False and record["downstream"] == 2
    assert record["decisions"] == 2 and record["round"] is True
    assert record["halves"] == {"0:lo": False, "0:hi": True, "1:lo": True, "1:hi": True}
    assert calls[:3] == [None, None, ("p.py:f", -1, "void@nan")]
    lines = prober.records()
    assert lines[0]["backend"] == "probes" and lines[1:] == [record]
    prober.probe(Item())
    prober.probe(Item())  # probed in two tests already: not again
    assert len(prober.rows) == 2


def test_void_only_stops_at_first_observed_change():
    prober = probes.Prober(void_only=True)
    prober.run, calls = _runs({"void@nan": "float"})
    prober.probe(Item())
    assert calls == [None, None, ("p.py:f", -1, "void@nan")]
    header = prober.records()[0]
    record = prober.rows[0]
    assert header["metrics"] == ["void"]
    assert header["exactness"]["partial"] == "absent"
    assert record["void"] is False and not record["halves"] and record["round"] is None


def test_the_prober_records_what_it_could_not_probe():
    prober = probes.Prober(min_bytes=1)
    prober.run, _ = _runs({"void@nan": "none"})
    prober.probe(Item())
    assert prober.rows[0]["applied"] is False
    whole = probes.Prober(min_bytes=1)
    whole.run, _ = _runs({})
    whole.probe(Item())
    assert whole.rows[0]["void"] is True and not whole.rows[0]["halves"]

    def died(item, target=None, min_bytes=0):  # pylint: disable=unused-argument
        return None

    gone = probes.Prober()
    gone.run = died
    gone.probe(Item())
    assert gone.rows == [{"kind": "probe_skip", "test": "t.py::test", "why": "died"}]
    shaky = probes.Prober(min_bytes=1)
    run, _ = _runs({})
    seen = []

    def unsteady(item, target=None, min_bytes=0):
        got = run(item, target, min_bytes)
        seen.append(1)
        if len(seen) == 2:
            return {**got, "prints": got["prints"][:1]}
        return got

    shaky.run = unsteady
    shaky.probe(Item())
    assert shaky.rows[0]["why"] == "unstable"


def test_compare_leaves_out_the_target_and_unstable_functions():
    base = {"outcome": 1, "prints": [("f", "a", "A", 0), ("g", "b", "B", 1)]}
    assert probes.compare(base, None, "f", set()) == (False, False)
    assert probes.compare(base, {**base, "outcome": 2}, "f", set()) == (False, False)
    moved = {**base, "prints": [("g", "b", "B", 1), ("f", "a", "A", 0)]}
    assert probes.compare(base, moved, "x", set()) == (False, False)
    changed = {**base, "prints": [("f", "z", "Z", 0), ("g", "c", "B", 1)]}
    assert probes.compare(base, changed, "f", set()) == (False, True)
    assert probes.compare(base, changed, "f", {"g"}) == (True, True)
    assert probes.unstable(base, changed) == {"f", "g"}
    assert probes.unstable(base, moved) is None


@pytest.fixture(name="project")
def fixture_project(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.pysayme]\n")
    (tmp_path / "proj.py").write_text(PROJECT)
    return tmp_path


def test_the_watch_notes_candidates_and_changes_its_target(here):
    x = np.sin(np.arange(4096) * 2 * np.pi * 40 / 4096)
    watch = probes.Watch(min_bytes=4096)
    assert watch.start()
    try:
        assert trace.TOOLS[watch.tool] == "pysayme.probes"
        assert here.peak(x) == 40
    finally:
        watch.stop()
    assert watch.tool is None
    assert set(watch.candidates) == {("proj.py:spectrum", -1), ("proj.py:unused", -1)}
    assert [p[0] for p in watch.prints] == [
        "proj.py:spectrum", "proj.py:unused", "proj.py:peak"
    ]  # fmt: skip
    assert watch.returned(json.dumps.__code__, 0, None) is sys.monitoring.DISABLE
    target = probes.Watch(("proj.py:spectrum", -1, "void@zero"))
    assert target.start()
    try:
        assert here.peak(x) == 0  # the spectrum zeroed as it returned
    finally:
        target.stop()
    assert target.applied == 1 and not target.candidates


def test_nested_target_isolated_from_siblings_and_input(monkeypatch):
    @dataclass(slots=True)
    class Result:
        """A return with no instance dictionary."""

        arrays: dict

    watch = probes.Watch(min_bytes=1)
    monkeypatch.setattr(watch, "name", lambda _: "proj.py")

    def observed(inputs):
        data = inputs.arrays["source"]
        result = Result({"own": [data.copy(), data.copy()], "shared": data[:]})
        watch.returned(observed.__code__, 0, result)
        return result

    source = Result({"source": np.arange(64)})
    baseline = observed(source)
    func = watch.prints[0][0]
    assert set(watch.candidates) == {
        (func, ".arrays['own'][0]"),
        (func, ".arrays['own'][1]"),
    }
    watch.target = (func, ".arrays['own'][1]", "void@zero")
    changed = observed(source)
    assert watch.applied == 1
    assert not changed.arrays["own"][1].any()
    np.testing.assert_array_equal(changed.arrays["own"][0], np.arange(64))
    np.testing.assert_array_equal(source.arrays["source"], np.arange(64))
    assert probes.digest(baseline)[0] != probes.digest(changed)[0]


def test_probe_selection_and_verdict_keep_mixed_paths(tmp_path):
    prober = probes.Prober(void_only=True)
    prober.run, _ = _runs({})
    candidates = prober.run(Item())["candidates"]
    candidates["p.py:f", "['dead']"] = candidates["p.py:f", -1]
    prober.probe(Item())
    path = tmp_path / "facts"
    churn.append(path, prober.records())
    facts = churn.load(path)
    found = policy.sensitivity_verdict(facts, policy.Policy(probes_min_bytes=1)).found
    assert set(found) == {"void:p.py:f", "void:p.py:f['dead']"}


def test_worker_return_ownership_and_order(monkeypatch):
    watch = probes.Watch(min_bytes=64)
    monkeypatch.setattr(watch, "name", lambda _: "proj.py")

    def observed(x):
        watch.returned(observed.__code__, 0, x[1:])
        watch.returned(observed.__code__, 0, x[:1].copy())
        watch.returned(observed.__code__, 0, x.copy())

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(observed, np.arange(128)).result(timeout=10)
    observed(np.arange(256))
    assert [row[4] for row in watch.prints] == [1, 1, 1, 0, 0, 0]
    candidate = watch.candidates[(watch.prints[0][0], -1)]
    assert candidate["first"] == 2 and candidate["shape"] == (256,)
    watch.target = (watch.prints[0][0], -1, "void@zero")
    sample = np.ones(8)
    watch.returned(observed.__code__, 0, sample)
    assert not sample.any() and watch.applied == 1


def test_project_file_guards_leave_reads_and_memory_streams_alone(
    tmp_path, monkeypatch
):
    watch = probes.Watch()
    watch.tool = 1
    code = sys._getframe().f_code
    monkeypatch.setattr(watch, "name", lambda co: "proj.py" if co is code else "")
    watch.audit("open", ("data", "r", os.O_RDONLY))
    watch.audit("open", (1, "w", os.O_WRONLY))
    watch.called(code, 0, io.BytesIO().write, b"data")
    watch.called(code, 0, os.write, 1)
    assert watch.skip is None
    with pytest.raises(PermissionError):
        watch.audit("open", ("data", "w", os.O_WRONLY))
    assert watch.skip == "file_write"
    with (tmp_path / "data").open("wb") as stream:
        for function, arg in [(stream.write, b"data"), (os.write, stream.fileno())]:
            with pytest.raises(PermissionError):
                watch.called(code, 0, function, arg)


THREADED = {
    "proj.py": """
        import numpy as np


        def made(n):
            return np.arange(float(n))


        def total(n):
            return float(made(n).sum())


        def other(n):
            return np.arange(n)


        def worker_total(n):
            return int(other(n).sum())
    """,
    "tests/test_proj.py": """
        import threading

        import pytest

        from proj import total, worker_total

        HELD = threading.Event()


        def test_a_before():
            assert total(1 << 14) > 0


        def test_b_skipped():
            pytest.skip("not here")


        def test_b_worker():
            worker = threading.Thread(target=worker_total, args=(1 << 14,))
            worker.start()
            worker.join()


        def test_b_changed_output():
            if not total(1 << 14) > 0:
                with open("counterfactual", "w", encoding="ascii") as output:
                    output.write("zero")


        def test_b_writes():
            with open("result", "a", encoding="ascii") as output:
                output.write(str(total(1 << 14)) + "\\n")


        def test_c_starts_a_thread():
            threading.Thread(target=HELD.wait, name="holder", daemon=True).start()


        def test_d_after():
            assert total(1 << 14) > 0
    """,
}


def test_no_fork_while_threads_run_and_skips_are_not_failures(tmp_path, capsys):
    write_tree(tmp_path, THREADED)
    facts = collect(
        tmp_path, tmp_path / "f.jsonl", "--backend", "probes", "--min-bytes", "4096",
        passed=True,
    )  # fmt: skip
    why = {r["test"].rpartition("::")[2]: r for r in facts.skipped}
    assert why["test_b_skipped"]["why"] == "skipped"
    assert "test_d_after" not in why
    assert "test_a_before" not in why
    assert "test_b_worker" not in why
    assert why["test_b_changed_output"]["why"] == "file_write"
    lines = (tmp_path / "tests/test_proj.py").read_text().splitlines()
    for test, expected in [
        ("test_b_changed_output", 'with open("counterfactual"'),
        ("test_b_writes", 'with open("result"'),
    ]:
        path, number = why[test]["site"].rsplit(":", 1)
        assert path == "tests/test_proj.py"
        assert expected in lines[int(number) - 1]
    assert main(["churn", "report", str(tmp_path / "f.jsonl")]) == 0
    assert (
        f"file_write at {why['test_b_writes']['site']} -> 'result'"
        in capsys.readouterr().out
    )
    assert not (tmp_path / "counterfactual").exists()
    assert why["test_b_writes"]["why"] == "file_write"
    assert len((tmp_path / "result").read_text().splitlines()) == 1
    assert [r["test"] for r in facts.probes] == [
        "tests/test_proj.py::test_a_before",
        "tests/test_proj.py::test_b_worker",
        "tests/test_proj.py::test_d_after",
    ]


def test_fork_requires_a_single_thread(monkeypatch):
    monkeypatch.setattr(os, "fork", lambda: None, raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(probes.threading, "active_count", lambda: 1)
    monkeypatch.setattr(os, "listdir", lambda _: ["a"])
    assert probes._can_fork()
    monkeypatch.setattr(probes.threading, "active_count", lambda: 2)
    assert not probes._can_fork()
    monkeypatch.setattr(probes.threading, "active_count", lambda: 1)
    monkeypatch.setattr(os, "listdir", lambda _: ["a", "b"])
    assert not probes._can_fork()


def test_a_forked_child_runs_torch_on_one_thread(monkeypatch):
    asked = []
    fake = types.SimpleNamespace(set_num_threads=asked.append)
    monkeypatch.setitem(sys.modules, "torch", fake)
    probes.single_threaded()
    assert asked == [1]
    fake.set_num_threads = None  # not callable: nothing raises
    probes.single_threaded()
    monkeypatch.delitem(sys.modules, "torch")
    probes.single_threaded()


def test_fresh_interpreter_replays_selected_test(tmp_path, monkeypatch):
    write_tree(tmp_path, THREADED)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(probes, "_fork", lambda *_: pytest.fail("unsafe fork"))
    config = types.SimpleNamespace(
        rootpath=tmp_path,
        inipath=None,
        invocation_params=types.SimpleNamespace(dir=tmp_path),
    )
    item = types.SimpleNamespace(
        config=config, nodeid="tests/test_proj.py::test_a_before"
    )
    base = probes.run(item, min_bytes=4096)
    assert base["passed"] and ("proj.py:made", -1) in base["candidates"]
    variant = probes.run(item, ("proj.py:made", -1, "void@zero"))
    assert variant["applied"] == 1 and not variant["passed"]
    assert not (tmp_path / "result").exists()


def test_replay_detects_preopened_output_and_abnormal_exit(tmp_path, monkeypatch):
    monkeypatch.setenv(trace.EXCLUDE, "test_io.py")
    write_tree(
        tmp_path,
        {
            "test_io.py": """
            import os

            OUTPUT = open("result", "ab")

            def test_write():
                OUTPUT.write(b"x")

            def test_exit():
                os._exit(17)
        """,
        },
    )
    monkeypatch.setattr(probes, "_can_fork", lambda: False)
    config = types.SimpleNamespace(
        rootpath=tmp_path,
        inipath=None,
        invocation_params=types.SimpleNamespace(dir=tmp_path),
    )
    prober = probes.Prober()
    for name in ("test_write", "test_exit"):
        prober.probe(types.SimpleNamespace(config=config, nodeid=f"test_io.py::{name}"))
    assert [r["why"] for r in prober.rows] == ["file_write", "died"]
    assert prober.rows[0]["site"] == "test_io.py:6"
    assert (tmp_path / "result").read_bytes() == b""


def test_order_between_workers_does_not_change_verdict():
    a = ("a", "x", "X", True, 1)
    b = ("b", "y", "Y", True, 2)
    c = ("c", "z", "Z", True, 1)
    base = {"prints": [a, b, c], "outcome": 1}
    moved = {"prints": [(*b[:4], 1), (*a[:4], 2), (*c[:4], 2)], "outcome": 1}
    assert probes.unstable(base, moved) == set()
    assert probes.compare(base, moved, "other", set()) == (True, True)
    reordered = {**base, "prints": [c, b, a]}
    assert probes.unstable(base, reordered) is None
    assert probes.compare(base, reordered, "other", set()) == (False, False)


@pytest.mark.parametrize("failure", ["again", "void@nan", "half:0:hi@zero", "round"])
def test_lost_variant_invalidates_the_entire_test(failure):
    prober = probes.Prober()
    run, calls = _runs({"void@nan": "decision"})

    def interrupted(item, target, floor):
        if (target and target[2] == failure) or (failure == "again" and calls):
            return None
        return run(item, target, floor)

    prober.run = interrupted
    prober.probe(Item())
    assert prober.rows == [{"kind": "probe_skip", "test": Item.nodeid, "why": "died"}]
    assert not any(prober.counts.values())


def test_temporary_inputs_and_array_specific_output(tmp_path):
    write_tree(
        tmp_path,
        {
            "proj.py": """
                import numpy as np

                def unused():
                    return np.arange(8192)

                def saved():
                    return np.arange(8192)

                def compute(path):
                    unused()
                    path.write_bytes(saved().tobytes())
                    return 1
            """,
            "tests/test_temp.py": """
                import os
                import tempfile
                from proj import compute

                private = tempfile.TemporaryDirectory()
                early = open(os.path.join(private.name, "early"), "wb")

                def test_data(tmp_path):
                    early.write(b"input")
                    early.close()
                    private.cleanup()
                    with tempfile.TemporaryFile(dir=tmp_path) as data:
                        data.write(b"input")
                        os.write(data.fileno(), b"data")
                    (tmp_path / "input").write_bytes(b"")
                    with tempfile.TemporaryDirectory() as scratch:
                        with open(scratch + "/data", "wb") as stream:
                            stream.write(b"input")
                    assert compute(tmp_path / "output") == 1
            """,
        },
    )
    facts = collect(
        tmp_path,
        tmp_path / "out.jsonl",
        "--backend",
        "probes",
        "--void-only",
        "--probe-jobs",
        "2",
        passed=True,
    )
    assert facts.headers[0]["metrics"] == ["void"]
    assert not facts.skipped
    assert {r["func"]: r["void"] for r in facts.probes} == {
        "proj.py:unused": True,
        "proj.py:saved": False,
    }


def test_boolean_perturbations_are_identical():
    prober = probes.Prober()
    run, calls = _runs({})

    def boolean(item, target, floor):
        result = run(item, target, floor)
        result["candidates"]["p.py:f", -1]["dtype"] = "|b1"
        return result

    prober.run = boolean
    prober.probe(Item())
    assert calls == [None, None, ("p.py:f", -1, "void@nan")]
    assert prober.rows[0]["void"]


def test_temporary_guard_checks_paths_and_relative_file_identity(tmp_path):
    scratch = tmp_path / "work"
    scratch.mkdir()
    outside = tmp_path / "output"
    outside.touch()
    watch = probes.Watch(scratch=scratch)
    first, second = scratch / "a", scratch / "b"
    first.symlink_to(outside)
    assert not watch._temporary(first)
    first.unlink()
    first.hardlink_to(outside)
    assert not watch._temporary(first)
    first.unlink()
    assert watch._temporary(first) and watch._temporary(second)
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    before = watch.files()
    first.write_bytes(b"b")
    second.write_bytes(b"a")
    assert watch.files() != before


def _scheduled(result, *workers):
    prints = [
        (*row, worker) for row, worker in zip(result["prints"], workers, strict=True)
    ]
    return {**result, "prints": prints}


@pytest.mark.parametrize("phase", ["baseline", "void@nan", "half:0:hi@zero", "round"])
def test_retry_regrouped_returns_including_omitted_target(phase):
    prober = probes.Prober()
    run, calls = _runs({"void@nan": "decision"})
    retried = []

    def regroup(item, target, floor):
        result = run(item, target, floor)
        change = target[2] if target else "baseline"
        move = not retried and len(calls) > 1 and phase == change
        if move:
            retried.append(target)
        return _scheduled(result, 2 if move else 1, 1, 0)

    prober.run = regroup
    prober.probe(Item())
    assert len(retried) == 1
    assert calls.count(retried[0]) == (3 if phase == "baseline" else 2)
    assert prober.rows[0]["void"] is False
    assert prober.rows[0]["halves"]["0:hi"] and prober.rows[0]["round"]


def test_persistent_regrouping_does_not_imply_use():
    prober = probes.Prober()
    run, calls = _runs({})

    def regroup(item, target, floor):
        return _scheduled(run(item, target, floor), 0, 1, 1 if target else 2)

    prober.run = regroup
    prober.probe(Item())
    assert len(calls) == 4 and not any(prober.counts.values())
    assert prober.rows == [
        {
            "kind": "probe_skip",
            "test": Item.nodeid,
            "why": "unstable",
            "func": "p.py:f",
            "index": -1,
        }
    ]


def test_parallel_fills_are_bounded_and_use_fresh_replay(monkeypatch):
    monkeypatch.setenv(probes.JOBS, "2")
    monkeypatch.setenv(probes.VOID_ONLY, "1")
    monkeypatch.setattr(probes, "_can_fork", lambda: True)
    monkeypatch.setattr(probes, "_fork", lambda *_: pytest.fail("unsafe fork"))
    run, _ = _runs({})
    barrier = threading.Barrier(2, timeout=10)
    directories = set()

    def fresh(item, target, floor, directory):
        result = run(item, target, floor)
        if target:
            directories.add(directory)
            barrier.wait()
            assert len(directories) in (2, 4)
            barrier.wait()
        return json.dumps(
            {**result, "skip": None, "candidates": list(result["candidates"].items())}
        ).encode()

    monkeypatch.setattr(probes, "_fresh", fresh)
    prober = probes.Plugin("out").prober
    prober.probe(Item())
    assert prober.rows[0]["void"] is True
    assert len(directories) == len(probes.FILLS)
    assert all(not path.exists() for path in directories)


def test_file_digests_include_decisions_and_unreadable_outputs_skip():
    prober = probes.Prober()
    run, _ = _runs({})

    def files(item, target, floor):
        result = run(item, target, floor)
        return {**result, "files": {"output": "new" if target else "original"}}

    prober.run = files
    prober.probe(Item())
    assert prober.rows[0]["void"] is False
    assert prober.rows[0]["round"] is False
    assert not any(prober.rows[0]["halves"].values())

    def unreadable(item, target, floor):
        result = files(item, target, floor)
        return {**result, "files": None} if target else result

    prober.run = unreadable
    prober.probe(Item())
    assert prober.rows[1]["why"] == "file_write"


def test_filtered_worker_regrouping_when_target_is_absent():
    a = ("a", "x", "X", True, 1)
    b = ("b", "y", "Y", True, 2)
    target = ("target", "z", "Z", True, 1)
    base = {"prints": [target, a, b], "outcome": 1}
    changed = {"prints": [a, (*b[:4], 1)], "outcome": 1}
    assert probes.compare(base, changed, "target", set()) is None


def test_parallel_lost_replay_invalidates_inconclusive_batch():
    prober = probes.Prober(jobs=2)
    run, _ = _runs({})

    def interrupted(item, target, floor):
        if target:
            if target[2] == "void@nan":
                raise probes._Inconclusive("file_write")
            return None
        return run(item, target, floor)

    prober.run = interrupted
    prober.probe(Item())
    assert prober.rows == [{"kind": "probe_skip", "test": Item.nodeid, "why": "died"}]


@pytest.mark.parametrize(
    "extra", [{"files": {"changed": "data"}}, {"outcome": 2}, {"files": None}]
)
def test_grouping_retry_cannot_hide_unstable_baseline(extra):
    prober = probes.Prober()
    run, calls = _runs({})

    def regroup(item, target, floor):
        result = run(item, target, floor)
        if len(calls) == 2:
            return _scheduled({**result, **extra}, 0, 1, 1)
        return _scheduled(result, 0, 1, 2)

    prober.run = regroup
    prober.probe(Item())
    assert len(calls) == 2 and prober.rows[0]["why"] == "unstable"


def test_parallel_half_checks_stop_after_a_change():
    prober = probes.Prober(jobs=2)
    run, calls = _runs({})

    def changed(item, target, floor):
        result = run(item, target, floor)
        return {**result, "files": {"out": "changed"}} if target else result

    prober.run = changed
    prober.probe(Item())
    halves = [target[2] for target in calls if target and target[2].startswith("half:")]
    assert len(halves) == 4 and all(name.endswith("@nan") for name in halves)
    assert not any(prober.rows[0]["halves"].values())
    assert prober.rows[0]["round"] is False


def test_temporary_descriptors_require_private_regular_files(tmp_path, monkeypatch):
    scratch = tmp_path / "work"
    scratch.mkdir()
    watch = probes.Watch(scratch=scratch)
    file = scratch / "file"
    with file.open("wb") as stream:
        fd = stream.fileno()
        assert watch._private_fd(fd, "app.py:1")
        stream.write(b"first")
        stream.flush()
        assert list(watch.files()) == ["file"]
        alias = tmp_path / "external"
        alias.hardlink_to(file)
        assert not watch._private_fd(fd, "app.py:2")
        alias.unlink()

        def no_proc(_):
            raise FileNotFoundError

        monkeypatch.setattr(os, "readlink", no_proc)
        assert watch._private_fd(fd, "app.py:3")
        file.unlink()
        assert not watch._private_fd(fd, "app.py:4")


def test_unreadable_temporary_output_preserves_project_site(tmp_path):
    watch = probes.Watch(scratch=tmp_path)
    path = tmp_path / "out"
    assert watch._temporary(path, "app.py:6")
    path.mkdir()
    assert watch.files() is None
    assert watch.site == "app.py:6"


def test_excluded_tests_still_guard_writes_and_compare_temporary_files(tmp_path):
    write_tree(
        tmp_path,
        {
            "pyproject.toml": """
                [tool.pysayme]
                exclude = ["tests/**"]
            """,
            "proj.py": """
                import numpy as np
                def make():
                    return np.arange(8192)
                def compute():
                    return make()
            """,
            "tests/conftest.py": """
                import pytest
                @pytest.fixture
                def output(tmp_path_factory):
                    return tmp_path_factory.mktemp("private") / "result"
            """,
            "tests/test_io.py": """
                from pathlib import Path
                from proj import compute

                def test_external():
                    with Path("external").open("ab") as stream:
                        stream.write(b"x")

                def test_private(output):
                    output.write_bytes(compute().tobytes())
            """,
        },
    )
    facts = collect(
        tmp_path, tmp_path / "probe.jsonl", "--backend", "probes", "--void-only",
        passed=True,
    )  # fmt: skip
    assert (tmp_path / "external").read_bytes() == b"x"
    assert facts.skipped == [
        {
            "kind": "probe_skip",
            "test": "tests/test_io.py::test_external",
            "why": "file_write",
            "site": "tests/test_io.py:5",
            "destination": "external",
        }
    ]
    assert [(row["func"], row["void"]) for row in facts.probes] == [
        ("proj.py:make", False)
    ]
