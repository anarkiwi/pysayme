"""Memory mode: arrays held that need not be, statically and in a traced run."""

# pylint: disable=redefined-outer-name,protected-access,use-implicit-booleaness-not-comparison
import importlib.util
import textwrap

import numpy as np
import pytest

from pysayme import Config, memory
from pysayme import trace as tr
from pysayme.cli import main

HEAD = "import numpy as np\n"


def scan(source, **kw):
    return memory.scan(HEAD + textwrap.dedent(source), "m.py", Config(**kw))


def kinds(source):
    return sorted(f.kind for f in scan(source))


# -- COPY -----------------------------------------------------------------------------------


def test_a_copy_that_is_only_read_is_reported():
    found = scan("""
        def f(x: np.ndarray, w):
            out = []
            for i in range(0, x.size - w, w):
                seg = x[i:i + w].copy()
                out.append(float((seg * seg).mean()))
            return out
        """)
    assert [f.kind for f in found] == ["COPY"]
    assert found[0].key() == "mem:m.py:f -> COPY"
    assert "`seg` is only read" in str(found[0])


@pytest.mark.parametrize(
    "use",
    [
        "seg[0] = 1.0",  # written
        "seg *= 2",  # written in place
        "seg.sort()",  # written by a method
        "np.copyto(seg, x[:4])",  # written by numpy
        "np.multiply(x[:4], 2, out=seg)",  # an out buffer
        "x[0] = 0.0",  # the source is written: the copy is a snapshot
        "keep(seg)",  # a callee may write or keep it
        "self.seg = seg",  # stored
    ],
)
def test_a_copy_that_is_written_or_leaves_is_a_snapshot_and_is_not_reported(use):
    source = f"""
        def f(self, x: np.ndarray, keep):
            seg = x[:4].copy()
            {use}
            return float(seg.sum())
        """
    assert kinds(source) == []


def test_a_returned_copy_is_not_reported():
    assert kinds("def f(x: np.ndarray):\n    y = np.copy(x)\n    return y\n") == []


def test_np_array_of_an_array_and_astype_of_its_own_dtype_are_copies():
    source = """
        def f(x: np.ndarray):
            a = np.array(x)
            b = x.astype(x.dtype)
            c = np.array(x, copy=False)
            return float(a.sum() + b.sum() + c.sum())
        """
    assert [(f.kind, f.line) for f in scan(source)] == [("COPY", 4), ("COPY", 5)]


def test_a_copy_of_a_name_not_known_to_be_an_array_is_not_reported():
    assert kinds("def f(x):\n    y = x.copy()\n    return len(y)\n") == []


# -- tuple unpacking -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bind",
    [
        "u, s, vh = np.linalg.svd(m)",
        "_, s, _ = np.linalg.svd(m)",
        "q, s = np.linalg.qr(m)",
        "s, edges = np.histogram(m)",
        "s, other = m * 2, m + 1",
        "counts, s = np.unique(m, return_counts=True)",
    ],
)
def test_names_bound_by_tuple_unpacking_are_arrays(bind):
    found = scan(f"""
        def f(m: np.ndarray):
            {bind}
            t = s.copy()
            return float(t.sum())
        """)
    assert [f.kind for f in found] == ["COPY"], bind


@pytest.mark.parametrize(
    "bind",
    [
        "s, rest = np.unique(m)",  # one array: its first two elements
        "s, *rest = np.linalg.svd(m)",
        "s, n = np.linalg.lstsq(m, m)[:2]",
        "s, b = m",  # rows, or elements: the source cannot say
    ],
)
def test_unpacking_whose_parts_are_not_known_arrays_binds_nothing(bind):
    assert kinds(f"""
        def f(m: np.ndarray):
            {bind}
            t = s.copy()
            return float(t.sum())
        """) == []


def test_a_fresh_copy_of_unpacked_arrays_is_reported():
    found = scan("""
        import scipy.signal
        def f(x: np.ndarray):
            freqs, power = scipy.signal.welch(x)
            return np.copy(power * 2.0), freqs
        """)
    assert [f.kind for f in found] == ["FRESH"]


def test_a_split_part_is_a_view_of_what_was_split():
    assert kinds("""
        def f(x: np.ndarray):
            a, b = np.split(x, 2)
            t = a.copy()
            x[0] = 9.0
            return float(t.sum())
        """) == []


def test_a_view_changes_when_its_base_is_written():
    assert kinds("""
        def f(x: np.ndarray):
            v = x[1:]
            t = v.copy()
            x[1] = 9.0
            return float(t.sum())
        """) == []


# -- ROUNDTRIP, WIDEN, CHAIN ---------------------------------------------------------------


def test_an_array_through_a_list_and_back_is_a_roundtrip():
    source = """
        def f(x: np.ndarray):
            a = np.array(x.tolist())
            b = np.asarray([v for v in x])
            return a, b
        """
    assert kinds(source) == ["ROUNDTRIP", "ROUNDTRIP"]


def test_a_mask_stored_wide_is_reported_unless_it_is_written_afterwards():
    assert kinds(
        "def f(x: np.ndarray):\n    m = (x > 0).astype(np.float64)\n    return m\n"
    ) == ["WIDEN"]
    assert kinds(
        "def f(x: np.ndarray):\n    m = np.where(x > 0, 1, 0)\n    return m\n"
    ) == ["WIDEN"]
    initialised = """
        def f(x: np.ndarray):
            r = (x <= 0.4).astype(float)
            r[x > 0.4] = 0.5
            return r
        """
    assert kinds(initialised) == []


ENERGY = """
    def energy(x: np.ndarray):
        centered = x - x.mean()
        sq = centered * centered
        scaled = sq / x.shape[0]
        shifted = scaled + 1.0
        return shifted.sum()
    """


def test_named_single_use_intermediates_are_a_likely_chain():
    found = scan(ENERGY)
    assert [(f.kind, f.tier) for f in found] == [("CHAIN", "likely")]
    assert "2 intermediates: sq, scaled" in str(found[0])


def test_intermediates_of_scalars_are_no_chain():
    source = """
        def f(n, rate):
            head = np.round(4.0 * (n / rate - 3)) / 4.0
            first = head * rate + 1.0
            last = first * 2.0 + 1.0
            return last
        """
    assert kinds(source) == []


def test_find_leaves_out_likely_findings_unless_asked(tmp_path):
    path = tmp_path / "m.py"
    path.write_text(HEAD + textwrap.dedent(ENERGY))
    files = [(path, "m.py", None)]
    assert memory.find(files, Config()) == {}
    assert list(memory.find(files, Config(), likely=True)) == [
        "mem:m.py:energy -> CHAIN"
    ]


def test_the_memory_command_gates_on_new_findings_and_the_allowlist(tmp_path, capsys):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "m.py").write_text(
        HEAD + "def f(x: np.ndarray):\n    y = x.copy()\n    return float(y.sum())\n"
    )
    toml = tmp_path / "pyproject.toml"
    toml.write_text('[tool.pysayme]\nroots = ["pkg"]\n')
    assert main(["memory", "--config", str(toml)]) == 1
    assert "mem:pkg/m.py:f -> COPY" in capsys.readouterr().out
    toml.write_text(
        '[tool.pysayme]\nroots = ["pkg"]\n[tool.pysayme.allow]\n'
        '"mem:pkg/m.py:f -> COPY" = "the caller writes x while y is read"\n'
    )
    assert main(["memory", "--config", str(toml)]) == 0
    (tmp_path / "pkg" / "m.py").write_text(HEAD + "def f(x):\n    return x\n")
    assert main(["memory", "--config", str(toml)]) == 1
    assert "mem:pkg/m.py:f -> COPY" in capsys.readouterr().out  # stale


# -- the traced checks -------------------------------------------------------------------


def test_fits_finds_the_narrowest_exact_dtype():
    rng = np.random.default_rng(0)
    assert tr._fits((rng.standard_normal(600) > 0).astype(np.int64)) == "|b1"
    assert tr._fits(rng.integers(0, 200, 600)) == "|u1"
    assert tr._fits(rng.integers(-3, 3000, 600)) == "<i2"
    assert tr._fits(rng.integers(0, 2**40, 600)) == "<i8"
    assert tr._fits(np.arange(600, dtype=np.float64)) == "<f4"
    assert tr._fits(rng.standard_normal(600)) == "<f8"
    assert tr._fits(rng.standard_normal(600).astype(np.complex128)) == "<f8"
    exact = (rng.standard_normal(600) + 1j).astype(np.complex64).astype(np.complex128)
    assert tr._fits(exact) == "<c8"
    assert tr._fits(np.array([np.nan, 1.0, np.inf] * 200)) == "<f4"


@pytest.fixture(name="traced")
def fixture_traced(monkeypatch, tmp_path):
    """A project module in `tmp_path`, and a memory-profiling trace to run it under."""
    monkeypatch.chdir(tmp_path)
    for name in ("TRACE", "CHILDREN", "BASE", "CHILD_OUTPUT", "PURE", "PRIMITIVES"):
        monkeypatch.delenv(f"REDUNDANCY_{name}", raising=False)
    monkeypatch.setenv("REDUNDANCY_MEMORY", "1")
    tr.use("pyproject.toml")
    source = tmp_path / "proj.py"
    source.write_text(textwrap.dedent("""
            import numpy as np

            def labels(n, size=4096):
                return np.random.default_rng(n).integers(0, 200, size)

            def indices(size):
                return np.arange(size)

            def levels(n):
                return np.random.default_rng(n).choice([-3.0, -1.0, 1.0, 3.0], 4096)

            def grid(n):
                return np.arange(4096) * 0.25 + n

            def samples(n):
                x = np.random.default_rng(n).standard_normal(1024) + 1j
                return x.astype(np.complex64).astype(np.complex128)

            def doubled(x):
                return x * 2

            def signal(n):
                return np.random.default_rng(n).standard_normal(4096)

            def both(n):
                return labels(n), signal(n)

            def snapshot(x):
                return x.copy()

            def view(x):
                return x[1:]

            def cached(x, held={}):
                return held.setdefault(id(x), x)

            def head(n):
                big = np.random.default_rng(n).standard_normal(1 << 16)
                return big[:16]

            def passed_on(n):
                return head(n)

            def shared(x):
                return x[:16]

            def boxed(n):
                big = np.zeros(1 << 16)
                return {"head": big[:8], "n": n}

            def owned(n):
                return np.zeros(1 << 16)[:16].copy()

            def wide_view(n):
                return np.zeros(1 << 16)[1:]

            def windows(n):
                big = np.zeros(1 << 16)
                return [big[at : at + 4096] for at in range(0, 1 << 16, 4096)]

            def small_head(n):
                return np.zeros(512)[:8]

            def third(n):
                return np.zeros(3 << 12)[: 1 << 12]
            """))
    spec = importlib.util.spec_from_file_location("proj_memory", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    tr.use("pyproject.toml")


def judged(trace):
    return memory.judge(trace._memory_lines(), 4096)


def test_a_fixed_integer_range_across_sizes_is_a_finding(traced):
    with tr.Trace() as trace:
        traced.labels(1)
        traced.labels(2, 8192)
        traced.signal(2)
        traced.both(3)  # one size only: a notice
    found, occurred, notes = judged(trace)
    assert set(found) == {"narrow:proj.py:labels -> int64:uint8"}
    assert "fixed range" in found["narrow:proj.py:labels -> int64:uint8"]
    assert occurred == set(found) | {"narrow:proj.py:both[0] -> int64:uint8"}
    assert "proj.py:both[0] int64:uint8: seen at one size" in notes


def test_an_index_range_that_grows_with_size_is_a_notice(traced):
    with tr.Trace() as trace:
        traced.indices(1024)
        traced.indices(4096)
    found, _, notes = judged(trace)
    assert found == {}
    assert "proj.py:indices int64:uint16: range grows with size" in notes


def test_float_levels_are_a_finding_and_a_grid_of_many_values_a_notice(traced):
    with tr.Trace() as trace:
        traced.levels(1)
        traced.grid(1)
    found, _, notes = judged(trace)
    assert set(found) == {"narrow:proj.py:levels -> float64:float32"}
    assert "alphabet" in found["narrow:proj.py:levels -> float64:float32"]
    assert "proj.py:grid float64:float32: many distinct values" in notes


@pytest.mark.usefixtures("traced")
def test_a_short_grid_of_few_distinct_values_is_no_alphabet():
    with tr.Trace() as trace:
        trace.profile("proj.py:short", [(-1, np.arange(512) % 200 * 0.5)])
    found, _, notes = judged(trace)
    assert found == {} and "few values, but few repeats: a grid" in notes


@pytest.mark.usefixtures("traced")
def test_a_mask_in_one_size_and_a_real_complex_in_one_test_are_notices():
    with tr.Trace() as trace:
        trace.profile("proj.py:mask", [(-1, np.arange(4096) % 2)])
        trace.profile("proj.py:real", [(-1, np.arange(4096) + 0j)])
    found, _, notes = judged(trace)
    assert found == {}
    assert "proj.py:mask int64:bool: seen at one size" in notes
    assert "proj.py:real complex128:float32: no imaginary part in one test" in notes


def test_complex_that_round_trips_is_structural_from_one_call(traced):
    with tr.Trace() as trace:
        traced.samples(1)
    found, _, _ = judged(trace)
    assert set(found) == {"narrow:proj.py:samples -> complex128:complex64"}
    assert "structural" in found["narrow:proj.py:samples -> complex128:complex64"]


def test_the_narrowest_is_the_join_of_every_call(traced):
    with tr.Trace() as trace:
        traced.labels(1)
        trace.profile("proj.py:labels", [(-1, np.arange(4096) - 2000)])
    assert "proj.py:labels int64:int16" in judged(trace)[2]


def test_the_same_values_returned_twice_by_one_function_are_a_notice(traced):
    with tr.Trace() as trace:
        x = traced.signal(5)
        a, b = traced.doubled(x), traced.doubled(x)
    found, occurred, notes = judged(trace)
    assert found == {} and occurred == set()
    assert "proj.py:doubled: 1 times in 1 tests" in notes
    del a, b


def test_a_held_array_written_since_it_was_returned_is_compared_as_it_is(traced):
    with tr.Trace() as trace:
        x = traced.signal(5)
        x += 1.0  # no longer what signal returned
        y = traced.snapshot(np.random.default_rng(5).standard_normal(4096))
    assert not judged(trace)[0]
    del x, y


def test_a_live_copy_is_a_replica_and_a_view_or_the_same_array_is_not(traced):
    with tr.Trace() as trace:
        x = traced.signal(5)
        y = traced.snapshot(x)
        traced.view(x)
        traced.cached(x)
    found, _, _ = judged(trace)
    assert set(found) == {"replica:proj.py:snapshot -> proj.py:signal"}
    del x, y


def test_an_array_that_died_is_no_replica(traced):
    with tr.Trace() as trace:
        traced.signal(6)  # dropped at once
        traced.signal(6)
    assert not [k for k in judged(trace)[0] if k.startswith("replica:")]


def test_memory_records_are_written_beside_the_calls_and_read_apart(traced, tmp_path):
    out = tmp_path / "t.jsonl"
    with tr.Trace(output=str(out)) as trace:
        traced.labels(1)
        np.median(traced.signal(1))
    trace.dump()
    assert {r["kind"] for r in tr.read_memory(str(out))} == {"narrow"}
    assert [c["op"] for c in tr.read(str(out))] == ["numpy:median"]


def test_without_the_setting_nothing_is_profiled(traced, monkeypatch):
    monkeypatch.setenv("REDUNDANCY_MEMORY", "0")
    tr.settings.cache_clear()
    with tr.Trace() as trace:
        traced.labels(1)
    assert trace._memory_lines() == []


def test_a_width_the_function_was_handed_is_its_callers(traced):
    with tr.Trace() as trace:
        x = np.arange(4096, dtype=np.int64)
        traced.view(x)  # returns a slice of what it was given: x's width, not view's
        traced.snapshot(x)
    assert judged(trace)[0] == {}


@pytest.mark.usefixtures("traced")
def test_a_materialized_broadcast_is_a_finding_and_a_constant_a_notice():
    rng = np.random.default_rng(0)
    with tr.Trace() as trace:
        for n in (1, 2):
            row = rng.standard_normal(512)
            trace.profile("proj.py:tiled", [(-1, np.tile(row, (8, 1)))])
            trace.profile("proj.py:varied", [(-1, rng.standard_normal((8, 512)))])
            trace.profile("proj.py:filled", [(-1, np.full(4096, float(n)))])
        trace.profile("proj.py:once", [(-1, np.tile(row, (8, 1)))])
    found, occurred, notes = judged(trace)
    key = "broadcast:proj.py:tiled -> axis 0"
    assert key in found and "np.broadcast_to" in found[key]
    assert not any("varied" in k or "once" in k for k in occurred)
    assert "proj.py:filled: 2 calls" in notes


# -- FRESH: a copy of an array just made ------------------------------------------------------


@pytest.mark.parametrize(
    "line",
    [
        "out = x.astype(np.float32).copy()",
        "out = np.copy(x * 2.0)",
        "out = np.array(x[x > 0])",
        "out = x[idx].copy()",
        "out = np.exp(x).copy()",
        "out = np.fft.rfft(x).copy()",
        "out = x.sum(axis=0).copy()",
        "out = (x + 1.0).reshape(2, -1).copy()",
        "out = (x + 1.0).real.copy()",
        "out = self.data.astype(float).copy()",  # astype copies whatever the receiver
        "out = np.copy(np.concatenate([x, x]))",
    ],
)
def test_a_copy_of_a_fresh_array_is_reported_even_when_written(line):
    source = f"""
        def f(self, x: np.ndarray, idx: np.ndarray):
            {line}
            out[0] = 1.0
            return out
        """
    found = scan(source)
    assert [(f.kind, f.tier) for f in found] == [("FRESH", "proved")], line
    assert "drop the copy" in str(found[0])


def test_a_fresh_copy_returned_or_passed_is_reported_once():
    source = """
        def f(x: np.ndarray, keep):
            keep(np.copy(x[x > 0]))
            y = (x * x).copy()
            return x.astype(int).copy(), float(y.sum())
        """
    assert sorted((f.kind, f.line) for f in scan(source)) == [
        ("FRESH", 4), ("FRESH", 5), ("FRESH", 6)
    ]  # fmt: skip


@pytest.mark.parametrize(
    "line",
    [
        "out = x[:4].copy()",  # a view of x, written: a snapshot
        "out = x.reshape(2, -1).copy()",
        "out = x.T.copy()",
        "out = (x * 2.0).reshape(2, -1).T.copy()",  # laid out contiguously
        "out = (x * 2.0).transpose().copy()",
        "out = self.data.values().copy()",  # an unknown method of an unknown object
        "out = np.copy(helper(x))",  # a callee may return what it holds
        "out = np.exp(x, out=buf).copy()",
    ],
)
def test_a_copy_of_a_view_or_an_unknown_written_after_is_not_fresh(line):
    source = f"""
        def f(self, x: np.ndarray, helper, buf):
            {line}
            out[0] = 1.0
            return out
        """
    assert kinds(source) == []


def test_a_copy_of_what_may_be_a_view_is_likely():
    source = """
        def f(power):
            filled = np.asarray(power, dtype=np.float32).copy()
            filled[0] = 0.0
            return filled
        """
    assert [(f.kind, f.tier) for f in scan(source)] == [("FRESH", "likely")]


def test_a_read_only_copy_of_a_view_checks_the_root_is_not_written():
    source = """
        def f(x: np.ndarray):
            seg = x[:4].reshape(2, 2).copy()
            x[0] = 9.0
            return float(seg.sum())
        """
    assert kinds(source) == []


def test_a_view_that_alone_keeps_a_large_buffer_alive_is_retention(traced):
    with tr.Trace() as trace:
        kept = [traced.head(1), traced.passed_on(2), traced.boxed(3)]
        x = np.ones(1 << 16)
        s = traced.shared(x)  # the caller still holds x: not retention
        o = traced.owned(4)  # a copy: no base
        w = traced.wide_view(5)  # nearly the whole buffer: no ratio
        tiles = traced.windows(6)  # together they cover their buffer
        trace.check_retained()
        assert kept and s.base is x and o.base is None and w.base is not None
        assert len(tiles) == 16
    found, occurred, notes = judged(trace)
    retained = {k for k in found if k.startswith("retain:")}
    assert retained == {"retain:proj.py:head", "retain:proj.py:boxed['head']"}
    assert "alone keeps a 0.5 MB buffer alive" in found["retain:proj.py:head"]
    assert "3 returns" not in found["retain:proj.py:head"]  # passed_on's is head's
    assert occurred >= set(found)
    assert "proj.py:shared: 128 B" not in notes and "proj.py:shared:" in notes


def test_retention_is_gated_on_the_ratio_not_the_bytes(traced):
    with tr.Trace() as trace:
        kept = [traced.small_head(1), traced.third(2)]
        trace.check_retained()
        assert kept
    records = trace._memory_lines()
    found, _, notes = memory.judge(records, 1 << 20)  # min_bytes plays no part
    assert set(found) == {"retain:proj.py:small_head"}
    assert "64x the views" in found["retain:proj.py:small_head"]
    assert "third" not in notes  # confirmed, under the ratio: neither
    found, _, _ = memory.judge(records, 1 << 20, retain_ratio=2)
    assert set(found) == {"retain:proj.py:small_head", "retain:proj.py:third"}


def test_views_are_found_inside_containers_and_objects():
    class Holder:  # pylint: disable=too-few-public-methods
        """An object whose field holds a view."""

        def __init__(self, a):
            self.a = a

    big = np.zeros(100)
    got = tr._views((big[:2], [Holder(big[:3])], {"k": big}, big))
    assert [where for where, _ in got] == ["[0]", "[1][*].a"]
    assert tr._root_bytes(big[:2]) == 800
    assert tr._root_bytes(np.frombuffer(bytes(4096), np.uint8)[:8]) == 4096
