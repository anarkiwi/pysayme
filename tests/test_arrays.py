"""The arrays backend of the memory facts: what project functions return."""

# pylint: disable=protected-access
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import mmap
import sys

import numpy as np
import pytest

from conftest import collect
from pysayme import arrays, churn, policy, trace
from pysayme.cli import main

PROJECT = """
import numpy as np

def counts(n):
    return (np.arange(n) % 10) * 1.0

def labels(n):
    return np.arange(n, dtype=np.int64) % 7

def index(n):
    return np.arange(n, dtype=np.int64)

def tiled(n):
    row = np.arange(n, dtype=np.float64) + 0.5
    return np.tile(row, (8, 1))

def window(n):
    big = np.random.default_rng(0).random(n * 64)
    return big[:n]

def pair(n):
    a = np.random.default_rng(1).random(n)
    return a, (a * 2).astype(np.float32)

def copied(x):
    return x.copy()
"""

TESTS = """
from proj import copied, counts, index, labels, pair, tiled, window

def test_returns():
    kept = window(1 << 12)
    assert counts(1 << 16).max() == 9.0
    assert tiled(1 << 12).shape == (8, 1 << 12)
    first, _ = pair(1 << 12)
    assert (copied(first) == first).all()
    for _ in range(70):
        labels(1 << 10)
    assert kept.size == 1 << 12

def test_labels():
    assert labels(1 << 16).max() == 6

def test_index():
    assert index(1 << 10)[-1] < index(1 << 12)[-1]
"""


@pytest.fixture(name="project")
def fixture_project(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.pysayme]\n")
    (tmp_path / "proj.py").write_text(PROJECT)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_proj.py").write_text(TESTS)
    return tmp_path


def _collect(project, out, tests=()):
    return collect(project, out, "--backend", "arrays", tests=tests)


def test_returned_arrays_are_measured_by_function_and_position(project):
    facts = _collect(project, project / "a.jsonl")
    assert facts.backends() == {"arrays"}
    head = facts.headers[0]
    assert head["exactness"]["distinct"] == "sampled"
    assert head["exactness"]["peak"] == "absent"
    by = {(r["func"], r["index"]): r for r in facts.returned()}
    counts = by[("proj.py:counts", -1)]
    assert counts["dtype"] == "<f8" and counts["fits"] == "<f4" and counts["narrower"]
    assert (counts["min"], counts["max"], counts["distinct"]) == (0.0, 9.0, 10)
    labels = by[("proj.py:labels", -1)]
    assert labels["fits"] == "|u1" and labels["calls"] == 71
    assert labels["ranges"] == {1 << 10: [0, 6], 1 << 16: [0, 6]}
    assert labels["ranges_dropped"] == 0
    assert head["exactness"]["ranges"] == "bounded"
    assert set(labels["tests"]) == {
        "tests/test_proj.py::test_returns",
        "tests/test_proj.py::test_labels",
    }
    assert by[("proj.py:tiled", -1)]["constant_axes"] == [0]
    window = by[("proj.py:window", -1)]
    assert window["views"] == 1 and window["view_ratio"] == 64
    assert by[("proj.py:pair", 1)]["dtype"] == "<f4"
    copied = by[("proj.py:copied", -1)]
    assert copied["inherited"] == 1 and copied["replicas"] == {"proj.py:pair": 1}
    assert len(facts.retained) == 1
    retained = next(iter(facts.retained.values()))
    assert retained["func"] == "proj.py:window" and retained["where"] == ""
    assert retained["held"] >= 1 and retained["ratio"] == 64
    assert retained["drag"] == 63 * (1 << 15)


def test_the_report_names_narrow_broadcast_replicated_and_retained_arrays(
    project, capsys
):
    out = project / "a.jsonl"
    _collect(project, out)
    rules = project / "p.toml"
    rules.write_text("arrays-min-bytes = 4096\narrays-top = 0\n")
    assert main(["churn", "report", "--policy", str(rules), str(out)]) == 0
    text = capsys.readouterr().out
    assert "proj.py:counts: <f8 holds values that fit <f4 (from 0.0 to 9.0; 10 " in text
    assert (
        "proj.py:tiled: <f8 holds values that fit <f4 (from 0.5 to 4095.5; over 256"
        in text
    )
    assert "proj.py:labels: <i8 holds values that fit |u1" in text
    assert "proj.py:copied" not in text.split("narrower dtype:")[1].split("\n\n")[0]
    assert "proj.py:tiled: <f8, axes 0," in text
    assert "proj.py:copied repeats proj.py:pair: 1 time," in text
    assert "proj.py:window: 33 kB of 2.1 MB" in text
    assert main(["churn", "report", str(out)]) == 0  # the default floor
    text = capsys.readouterr().out
    assert "0 returned arrays (at least 1.0 MB) whose values" in text


def test_the_memory_verdict_of_a_collected_run(project):
    facts = _collect(project, project / "v.jsonl")
    found, occurred, notes = policy.memory_verdict(facts)
    assert set(found) == {
        "narrow:proj.py:counts -> float64:float32",
        "narrow:proj.py:labels -> int64:uint8",
        "replica:proj.py:copied -> proj.py:pair",
        "retain:proj.py:window",
    }
    assert "alphabet" in found["narrow:proj.py:counts -> float64:float32"]
    assert "(fixed range at 2 sizes; 71 calls in 2 tests" in (
        found["narrow:proj.py:labels -> int64:uint8"]
    )
    assert "narrow:proj.py:index -> int64:uint16" in occurred
    assert "proj.py:index int64:uint16: range grows with size" in notes
    assert not any(k.startswith("broadcast:") for k in occurred)  # tiled: one return


def test_xdist_workers_each_write_and_the_controller_does_not(project):
    facts = _collect(project, project / "x.jsonl", ["-n", "2"])
    assert len(facts.headers) == 2
    [labels] = [r for r in facts.returned() if r["func"] == "proj.py:labels"]
    assert labels["calls"] == 71


# -- in process ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, fits",
    [
        (np.array([0, 1, 1], dtype=np.int64), "|b1"),
        (np.array([-3, 100], dtype=np.int64), "|i1"),
        (np.array([0, 300], dtype=np.int32), "<u2"),
        (np.array([-1, 1 << 40], dtype=np.int64), "<i8"),
        (np.array([0, 300], dtype=np.uint16), "<u2"),
        (np.array([0.5, np.nan], dtype=np.float64), "<f4"),
        (np.array([0.1], dtype=np.float64), "<f8"),
        (np.array([0.5], dtype=np.float32), "<f4"),
        (np.array([1 + 0j, 2 + 0j]), "<f4"),  # a float is never offered an integer
        (np.array([0.5 + 0j, 2.5 + 0j]), "<f4"),
        (np.array([0.5 + 1j]), "<c8"),
        (np.array([0.1 + 1j]), "<c16"),
        (np.array([], dtype=np.int64), "<i8"),
    ],
)
def test_the_narrowest_exact_dtype(value, fits):
    assert arrays.fits(value) == fits


def test_a_repeated_axis_and_the_buffer_under_a_view(tmp_path):
    tiled = np.tile(np.arange(4.0), (3, 1))
    assert arrays.repeated(tiled, 0) and not arrays.repeated(tiled, 1)
    almost = tiled.copy()
    almost[2, 3] = 9
    assert not arrays.repeated(almost, 0)
    assert arrays.root_bytes(np.ones(100)[:10]) == 800
    assert arrays.root_bytes(np.ones((10, 10))[1:][:, 2]) == 800
    assert arrays.root_bytes(np.frombuffer(bytes(64), dtype=np.uint8)[:8]) == 64
    assert arrays.root_bytes(np.frombuffer(bytearray(32), dtype=np.uint8)) == 32
    assert arrays.root_bytes(np.frombuffer(memoryview(bytes(16)), np.uint8)) == 16
    path = tmp_path / "m.bin"
    path.write_bytes(bytes(4096))
    mapped = np.memmap(path, dtype=np.uint8, mode="r")
    assert arrays.root_bytes(mapped[:10]) == 0
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        view = np.frombuffer(m, dtype=np.uint8)
        assert arrays.root_bytes(view) == 0
        del view
    assert arrays.root_bytes(np.ones(3)) == 0


def test_views_are_found_in_what_a_function_returns():
    base = np.ones(100)

    class Held:  # pylint: disable=too-few-public-methods
        """An object whose field is a view."""

        def __init__(self):
            self.part = base[:2]
            self.name = "x"

    value = ([base[:1], base[1:2]], {"k": base[3:], 4: base}, Held(), "s", base[:5])
    found = [where for where, _ in arrays.views(value)]
    assert found == ["[0][*]", "[0][*]", "[1]['k']", "[2].part", "[4]"]
    assert arrays.views(np.ones(3)) == []
    assert arrays.views(np.array([None, 1])[:1]) == []
    deep = [[[[base[:1]]]]]
    assert arrays.views(deep) == []
    assert [at for at, _ in arrays.returned((np.ones(2), 3, np.ones(1)))] == [0, 2]
    assert arrays.returned([base]) == [("[0]", base)]


def test_nested_returns_keep_distinct_paths_and_tuple_indexes(tmp_path):
    @dataclass(slots=True)
    class Result:
        """An array field without an instance dictionary."""

        data: np.ndarray

    base = np.arange(1024) % 7
    result = (base, {"kept": Result(base.copy())})
    rec = arrays.Recorder()
    rec.add("proj.py:run", result)
    path = tmp_path / "facts"
    churn.append(path, rec.records())
    facts = churn.load(path)
    rows = policy.returned_arrays(facts, policy.Policy(arrays_min_bytes=1))
    assert [r["index"] for r in rows["narrow"]] == [0, "[1]['kept'].data"]
    assert rows["replicas"][0]["index"] == "[1]['kept'].data"
    assert ("array proj.py:run[1]['kept'].data <i8", "calls") in churn.measures(facts)
    assert (
        "narrow:proj.py:run[1]['kept'].data -> int64:uint8"
        in policy.memory_verdict(facts).occurred
    )
    cycle = []
    cycle.extend([cycle, Result(base[:2])])
    assert [path for path, _ in arrays.views(cycle)] == ["[*].data"]
    assert [path for path, _ in arrays.returned(cycle)] == ["[1].data"]


def test_worker_and_main_returns_share_profiles_and_replicas(here, tmp_path, capsys):
    watch = arrays.Watch()
    assert watch.start()
    try:
        watch.begin("test_worker")
        first = here.labels(1024)
        with trace.Trace() as traced, ThreadPoolExecutor(max_workers=2) as workers:
            results = list(workers.map(here.labels, [1024] * 8))
            np.unique(first)
        assert [call.op for call in traced.calls] == ["numpy:unique"]
        assert all(np.array_equal(out, first) for out in results)
        (profile,) = [row for row in watch.checkpoint() if row["kind"] == "array"]
        assert profile["calls"] == 9
    finally:
        watch.stop()
    out = tmp_path / "worker.jsonl"
    churn.append(out, watch.records())
    profiles = churn.load(out).returned()
    assert len(profiles) == 1
    profile = profiles[0]
    assert profile["tests"] == {"test_worker": 9 * first.nbytes}
    assert profile["replicas"] == {"proj.py:labels": 8}
    assert profile["fits"] == "|u1"
    assert main(["churn", "report", str(out)]) == 0
    assert "skipped" not in capsys.readouterr().out


def test_older_facts_warn_about_unmeasured_worker_returns(tmp_path, capsys):
    out = tmp_path / "legacy.jsonl"
    churn.append(out, [dict(arrays.header(), worker_returns=8)])
    assert main(["churn", "report", str(out)]) == 0
    assert "skipped 8 project returns on worker threads" in capsys.readouterr().out


def test_the_dtypes_a_call_was_handed():
    def call(a, *rest, b=None, **more):
        return arrays.handed(sys._getframe(), call.__code__), a, rest, b, more

    got = call(
        np.ones(1, np.float32),
        [np.ones(1, np.int16)],
        b={"x": np.ones(1, np.uint8)},
        c=np.ones(1),
    )[0]
    assert got == {"<f4", "|u1", "<f8", "<i2"}
    assert call(1)[0] == set()


def test_the_recorder_profiles_merges_and_confirms_retention():
    facts = arrays.Recorder(floor=64)
    facts.scope = "t1"
    base = np.arange(1024, dtype=np.float64)
    facts.add("p.py:f", base[:4] * 1.0)  # under the floor: not measured
    view = base[:64]
    facts.add("p.py:view", view)
    facts.add("p.py:copy", view.copy())  # a replica of a live array
    facts.add("p.py:same", view)  # the same memory: no replica
    facts.add("p.py:nan", np.array([np.nan, 1.0, np.inf] * 10))
    facts.add("p.py:flat", np.zeros((4, 8)))
    facts.add("p.py:obj", np.array([object()] * 64))
    facts.add("p.py:tuple", (np.ones(64, np.int64), "x"), {"<i8"})
    facts.check()  # `base` still held here: unconfirmed
    del base
    facts.check()
    lines = facts.records()
    kinds = [line["kind"] for line in lines]
    assert kinds[0] == "run" and {"array", "replica", "retain"} <= set(kinds)
    by = {(r["func"], r.get("index")): r for r in lines[1:]}
    assert ("p.py:f", -1) not in by and ("p.py:obj", -1) not in by
    nan = by[("p.py:nan", -1)]
    assert nan["nonfinite"] == 1 and (nan["min"], nan["max"]) == (1.0, 1.0)
    assert by[("p.py:flat", -1)]["constant"] == 1
    assert by[("p.py:tuple", 0)]["inherited"] == 1
    assert [r["held"] for r in lines if r["kind"] == "replica"] == ["p.py:view"]
    [retained] = [r for r in lines if r["kind"] == "retain"]
    assert retained["held"] == 2 and retained["ratio"] == 16  # lines() checks too
    assert retained["drag"] == 2 * (8192 - 512) and retained["test"] == "t1"
    json.dumps(lines)  # a facts file's lines
    del view


def test_two_processes_facts_merge(tmp_path):
    out = tmp_path / "f.jsonl"
    for _ in range(2):
        facts = arrays.Recorder(floor=64)
        facts.scope = "t"
        held = np.arange(256, dtype=np.float64)
        first = held % 3
        facts.add("p.py:f", first)
        facts.add("p.py:g", held % 3)
        del first
        facts.add("p.py:h", np.tile(held[:8], (8, 1)).astype(np.int32))
        churn.append(out, facts.records())
    loaded = churn.load(out)
    by = {r["func"]: r for r in loaded.returned()}
    assert by["p.py:f"]["calls"] == 2 and by["p.py:f"]["bytes"].count == 2
    assert by["p.py:f"]["tests"] == {"t": 4096}
    assert by["p.py:h"]["fits"] == "|u1" and by["p.py:h"]["constant_axes"] == [0]
    assert by["p.py:g"]["replicas"] == {"p.py:f": 2}
    assert loaded.returned("p.py:g")[0]["func"] == "p.py:g"
    one = dict(next(r for r in loaded.returned() if r["func"] == "p.py:f"))
    record = {
        "kind": "array", "func": "p.py:f", "index": -1, "dtype": "<f8",
        "fits": "<f8", "axes": {}, "bytes": churn.Histogram().to_json(), "tests": {},
        "min": -1.0, "max": None, "distinct": 3, "view_ratio": None,
        **dict.fromkeys(churn.ARRAY_SUMS, 0),
    }  # fmt: skip
    loaded.add(record, 0)
    merged = loaded.arrays[("p.py:f", -1, "<f8")]
    assert merged["fits"] == "<f8" and merged["min"] == -1.0
    assert merged["max"] == one["max"]
    loaded.add(
        {"kind": "retain", "func": "p.py:v", "where": "", "calls": 1, "held": 0,
         "drag": 0, "view": 8, "root": 80, "ratio": None, "test": "-"}, 0,
    )  # fmt: skip
    loaded.add(
        {"kind": "retain", "func": "p.py:v", "where": "", "calls": 1, "held": 1,
         "drag": 64, "view": 16, "root": 160, "ratio": 10.0, "test": "t"}, 0,
    )  # fmt: skip
    got = loaded.retained[("p.py:v", "")]
    assert (got["calls"], got["root"], got["ratio"], got["test"]) == (2, 160, 10.0, "t")


def test_the_watch_holds_its_own_tool_id_and_measures_project_returns(here):
    watch = arrays.Watch(floor=64)
    assert watch.start()
    try:
        assert trace.TOOLS[watch.tool] == "pysayme.arrays"
        assert here.counts(1 << 12).size == 1 << 12
    finally:
        watch.stop()
    assert watch.tool is None
    assert list(watch.facts.arrays) == [("proj.py:counts", -1, "<f8")]
    assert watch.returned(json.dumps.__code__, 0, None) is sys.monitoring.DISABLE


def test_a_test_s_start_checks_the_views_the_last_left_and_scopes_the_next(tmp_path):
    out = tmp_path / "f.jsonl"
    watch = arrays.Watch(64)
    watch.facts.pending[1] = (lambda: None, ("p.py:f", ""))
    watch.calling[1] = {"p.py:kernel"}
    watch.begin("t::x")
    assert watch.facts.scope == "t::x" and not watch.facts.pending and not watch.calling
    churn.append(out, watch.records())
    assert churn.load(out).backends() == {"arrays"}


def test_a_policy_file_names_the_array_settings(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text("arrays-min-bytes = 10\narrays-top = 2\narrays-retain-ratio = 8\n")
    rules = policy.read_policy(path)
    assert (rules.arrays_min_bytes, rules.arrays_top, rules.arrays_retain_ratio) == (
        10,
        2,
        8,
    )
