"""Input kinds, probe inputs, output digests and in-process probe runs."""

import ast
import faulthandler
import signal
import sys
import time
import typing

import numpy as np
import pytest

from conftest import write_tree
from pysayme import probe, runtime

F, C, B, I, R, Y = "f8[]", "c16[]", "bool[]", "int", "float", "bytes"
NONE = frozenset({"?"})


@pytest.mark.parametrize(
    "ann, strict, want",
    [
        ("bytes", True, {Y}),
        ("np.ndarray", True, {F}),
        ("npt.NDArray[np.complex128]", True, {C}),
        ("NDArray[np.bool_]", True, {B}),
        ("NDArray[np.int64]", True, NONE),
        ("int | None", True, {I}),
        ("Optional[float]", True, {R}),
        ("Union[bytes, np.ndarray]", True, {Y, F}),
        ("'np.ndarray'", True, {F}),
        ("list[float]", True, {F}),
        ("Sequence[str]", True, NONE),
        ("Annotated[int, 'n']", True, {I}),
        ("str", True, NONE),
        ("Phy", True, NONE),
        ("Phy", False, probe.UNKNOWN),
        ("Phy | int", False, {I}),
        ("Any", True, probe.UNKNOWN),
        ("_ArrayLikeFloat_co", False, {F}),
        ("f(x)", True, NONE),
        ("f(x)", False, probe.UNKNOWN),
        ("'not valid('", True, probe.UNKNOWN),
    ],
)
def test_annotation_kinds(ann, strict, want):
    node = ast.parse(ann, mode="eval").body
    assert probe.annotation_kinds(node, strict) == frozenset(want)


def test_annotation_objects():
    assert probe.annotation_kinds(int) == {I}
    assert probe.annotation_kinds(typing.Optional[bytes]) == {Y}
    assert probe.annotation_kinds("np.ndarray") == {F}
    assert probe.annotation_kinds(None) == probe.UNKNOWN


DOC = """Summary.

    Parameters
    ----------
    x, y : array_like
        Values.
    n : int, optional
    mode : {'wrap', 'reflect'}, optional
        Edges.
    *args : tuple
    z : array_like of bool
    w : array_like of complex
    s : str
    c : int or sequence of floats
    e :

    Returns
    -------
    out : ndarray
    """


def test_doc_types_and_kinds():
    types = probe.doc_types(DOC)
    assert set(types) == {"x", "y", "n", "mode", "args", "z", "w", "s", "c", "e"}
    assert probe.doc_kinds(types["x"]) == ({F}, ())
    assert probe.doc_kinds(types["n"]) == ({I}, ())
    assert probe.doc_kinds(types["mode"]) == (NONE, ("reflect", "wrap"))
    assert probe.doc_kinds(types["z"])[0] == {B}
    assert probe.doc_kinds(types["w"])[0] == {C}
    assert probe.doc_kinds(types["s"])[0] == NONE
    assert probe.doc_kinds(types["c"])[0] == {I, F}
    assert probe.doc_kinds(types["e"])[0] == probe.UNKNOWN
    assert probe.doc_kinds("{oops")[0] == NONE
    assert not probe.doc_kinds("{1, [2]}")[1]
    assert not probe.doc_types(None) and not probe.doc_types("Parameters\n---")


def sample(x, n: int, *rest, flag=True, mode="wrap", scale=1.0, **kw):
    """Parameters
    ----------
    x : array_like
    mode : {'wrap', 'reflect'}
    """
    return x, n, flag, mode, rest, scale, kw


def gen(x):
    yield x


async def coro(x):
    return x


def test_spec():
    s = probe.spec(sample)
    assert s.kinds == ({F}, {I})
    assert s.bindings == ((), (("flag", False),), (("mode", "reflect"),))
    assert probe.spec(np.sin) == probe.Spec(({F},))
    assert probe.spec(np.add).kinds == ({F}, {F})
    for bad in (gen, coro, dict, lambda: 0, lambda a, b, c, d: 0, getattr):
        assert probe.spec(bad) is None
    assert probe.spec(lambda a, *, b: 0) is None
    assert probe.spec(lambda a, /, b=1: 0).bindings == ((),)
    assert probe.spec(np.frompyfunc(sample, 4, 1)) is None


def test_stub_kinds(tmp_path, monkeypatch):
    write_tree(
        tmp_path,
        {
            "stubbed.py": "def f(a, b):\n    return a\n",
            "stubbed.pyi": "def f(a: bytes, b: Mystery) -> int: ...\n"
            "def f(a: int, b) -> int: ...\n",
            "broken.py": "def g(a):\n    return a\n",
            "broken.pyi": "def g(a: ) ->",
        },
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import broken  # pylint: disable=import-outside-toplevel,import-error
    import stubbed  # pylint: disable=import-outside-toplevel,import-error

    assert probe.spec(stubbed.f, "stubbed").kinds == ({Y, I}, probe.UNKNOWN)
    assert probe.spec(broken.g, "nowhere").kinds == (probe.UNKNOWN,)
    del sys.modules["stubbed"], sys.modules["broken"]


def test_kind_tuples():
    assert probe.kind_tuples((probe.UNKNOWN, {Y})) == [(F, Y), (I, Y)]
    assert not probe.kind_tuples((NONE,))


def test_project_specs():
    tree = ast.parse("""
import pytest
def one(a: bytes, b=1): pass
def kw(a, *, b): pass
def none(): pass
def test_x(a): pass
@pytest.fixture
def fix(a): pass
class K:
    @staticmethod
    def s(a: int, b, c): pass
    def m(self, a): pass
""")
    got = list(probe.project_specs(tree))
    assert got == [
        ("one", 3, ({Y},)),
        ("K.s", 11, ({I}, probe.UNKNOWN, probe.UNKNOWN)),
    ]


def test_make_is_seeded():
    for kind in probe.KINDS:
        a = probe.make(kind, 0, 1, 2)
        b = probe.make(kind, 0, 1, 2)
        assert probe.digest(a) == probe.digest(b)
        assert probe.digest(a) != probe.digest(probe.make(kind, 1, 1, 2))
    assert len(probe.make(Y, 0, 0, 3)) == 17 and probe.make(I, 0, 1, 0) == 8
    assert (
        probe.make(F, 0, 0, 1).shape == (64,) and probe.make(B, 0, 0, 0).dtype == bool
    )
    assert probe.make(C, 0, 2, 0).dtype == np.complex128


def test_digest():
    x = np.random.default_rng(0).standard_normal(9)
    d = probe.digest
    assert d(x) == d(x * (1 + 1e-14)) and d(x) != d(x * 1.001)
    assert d(np.arange(3, dtype=np.uint8)) == d(np.arange(3))
    assert d(np.arange(3)) != d(np.arange(3.0))
    assert d(3) == d(np.int64(3)) and d(2.5) == d(np.float32(2.5)) and d(True)[1]
    assert d(x, True) == d(-x * -4.0, True) and d(x) != d(2 * x)
    assert d(np.zeros(3), True) == d(np.zeros(3))
    assert d(np.array([1.0, np.nan, np.inf])) != d(np.array([1.0, np.inf, np.nan]))
    assert d(np.zeros(0))[1] and d(x + 1j * x)[1]
    assert d({1: "a", 2: b"b"}) == d({2: b"b", 1: "a"}) and d({1, 2}) == d({2, 1})
    assert d([1, (2,)]) == d([1, (2,)]) and d("ab") != d(b"ab")
    assert (
        d(None)[1]
        and not d(object())[1]
        and d([1, object()])[1]
        and not d([object()])[1]
    )
    assert not d(np.array(["s"]))[1] and not d(probe.Raised("E"))[1]
    assert not d(b"x" * (probe.OUTPUT_CAP + 1))[1]
    assert not d(np.zeros(probe.OUTPUT_CAP + 1))[1]


def test_digest_tells_containers_and_scalar_origins_apart():
    d = probe.digest
    x = np.array([1.5, -2.0, 0.25])
    assert d(x.tolist()) != d(tuple(x)) and d(x.tolist()) != d(x)
    assert d(list(x)) != d(x.tolist()) and d(tuple(x)) == d(tuple(x.copy()))
    assert d([np.float64(1.5)]) == d([np.asarray(1.5)]) != d([1.5])
    assert d([True]) != d([np.True_]) and d({"k": 1}) != d({"k": np.int64(1)})
    assert d({1: 2}) != d({(1, 2)}) and d(1.5) == d(np.float64(1.5))
    assert d(np.True_) == d(True) and d([[1.0]]) != d([(1.0,)])


def test_shape_probes():
    n = probe.n_probes(probe.SHAPES)
    assert n == probe.KINDLY + probe.N_FOREIGN + probe.N_PAIRS
    ints = [probe.make(I, probe.SHAPES, 0, i) for i in range(probe.KINDLY)]
    assert ints[0] is True and ints[2] == -7
    assert len(probe.make(F, probe.SHAPES, 0, 0)) == 1200
    a, b = (probe.make(F, probe.SHAPES, j, 1) for j in (0, 1))
    assert not np.array_equal(a, b) and np.allclose(a, b, rtol=1e-11, atol=0)
    assert probe.make(B, probe.SHAPES, 1, 1).dtype == bool
    assert probe.make("float", probe.SHAPES, 0, 1) != probe.make(
        "float", probe.SHAPES, 1, 1
    )
    assert len(probe.make(Y, probe.SHAPES, 0, 2)) == 5
    pairs = probe.KINDLY + probe.N_FOREIGN
    foreign = [probe.make(F, probe.SHAPES, 0, i) for i in range(probe.KINDLY, pairs)]
    assert foreign[0] is None and "a/b/c" in foreign
    assert probe.make(I, probe.SHAPES, 1, probe.KINDLY) == "a/b/c"
    assert probe.make(C, probe.SHAPES, 0, 2).dtype == np.complex128


@pytest.mark.parametrize("kind", [F, C, B, Y])
def test_shape_probes_repeat_values(kind):
    x = probe.make(kind, probe.SHAPES, 0, 3)
    assert len(x) == len(probe.REPEATED) and len(set(list(x))) < len(x)
    assert x[0] == x[2] and not np.array_equal(x, probe.make(kind, probe.SHAPES, 1, 3))


def test_pair_probes_are_equal_only_up_to_a_tolerance_or_a_sequence_type():
    pairs = probe.KINDLY + probe.N_FOREIGN
    for i in range(pairs, probe.n_probes(probe.SHAPES)):
        a, b, c = (probe.make(F, probe.SHAPES, j, i) for j in range(3))
        assert a != b and b == c and repr(a) != repr(b)
    assert {type(probe.make(I, probe.SHAPES, j, pairs + 3)) for j in (0, 1)} == {
        list,
        tuple,
    }
    assert probe.make("int", probe.SHAPES, 0, 3) != probe.make(
        "int", probe.SHAPES, 1, 3
    )
    assert probe.make("float", probe.SHAPES, 1, 3) == 2.5


def test_shape_digests():
    late, err = probe.Raised("_Late"), probe.Raised("TypeError")
    got = probe.shape_digests(["a", [1.0], late, err, object(), np.True_, False])
    assert got[0][2] == "s" and got[1][2] == "" and got[2:5] == ((), None, ())
    assert got[5][2] == got[6][2] == "b" and got[5][0] != got[6][0]
    assert got[1][0] == probe.digest([1.0])[0]
    assert got[1][1] == probe.digest([1.0], True)[0]


def test_fingerprint_gates():
    ins = [[np.arange(n)] for n in (1, 2, 3, 4)]
    fp = probe.fingerprint([0, 1, 4, 9], ins)
    assert fp.exact_ok and fp.scale_ok
    assert not probe.fingerprint([5, 5, 5, 5], ins).exact_ok
    same = probe.fingerprint([a[0] for a in ins], ins)
    assert not same.exact_ok
    doubled = probe.fingerprint([2 * a[0] for a in ins], ins)
    assert doubled.exact_ok and not doubled.scale_ok
    raised = [probe.Raised("ValueError")] * 2 + [probe.Raised("TypeError")] * 2
    assert not probe.fingerprint(raised, ins).exact_ok
    arrays = [[probe.make(F, 0, 0, i)] for i in range(probe.N_PROBES)]
    assert probe.fingerprint([np.cumsum(a[0]) for a in arrays], arrays).exact_ok
    for fn in (len, lambda x: [x], lambda x: (x, np.ones(len(x)))):
        assert not probe.fingerprint([fn(a[0]) for a in arrays], arrays).exact_ok
    with np.errstate(divide="ignore"):
        inf = [np.where(a[0] > 0, 1 / a[0], -np.inf) for a in arrays]
    other = [np.where(a[0] > 0, a[0], -np.inf) for a in arrays]
    assert (
        probe.fingerprint(inf, arrays).scale != probe.fingerprint(other, arrays).scale
    )


def test_fingerprint_masks_whole_number_cuts_of_an_input():
    arrays = [[probe.make(F, 0, 0, i)] for i in range(probe.N_PROBES)]
    for cut in probe.near_identities(arrays[0][0]):
        assert cut.dtype.kind in "if" and np.all(cut == np.round(cut))
    for fn in (
        lambda x: x.astype(np.int64),
        np.floor,
        lambda x: np.ceil(x).astype(np.int64),
        np.rint,
        lambda x: [np.trunc(x)],
    ):
        assert not probe.fingerprint([fn(a[0]) for a in arrays], arrays).exact_ok
    for fn in (
        lambda x: np.cumsum(x.astype(np.int64)),
        lambda x: np.trunc(2 * x),
        lambda x: x.astype(np.int64) + 1,
    ):
        assert probe.fingerprint([fn(a[0]) for a in arrays], arrays).exact_ok
    assert not probe.near_identities(np.arange(4)) and not probe.near_identities(b"x")
    assert not probe.near_identities(np.ones(1)) and not probe.near_identities(True)


@pytest.mark.parametrize(
    "fn, informs",
    [
        (np.asarray, False),
        (lambda n: np.roll(n, 2), False),
        (np.float64, False),
        (lambda n: np.asarray(n + 1), True),
        (np.arange, True),
    ],
)
def test_fingerprint_masks_an_int_returned_as_an_array(fn, informs):
    ints = [[probe.make(I, 0, 0, i)] for i in range(probe.N_PROBES)]
    assert probe.fingerprint([fn(a[0]) for a in ints], ints).exact_ok is informs


def slow(n):
    time.sleep(n / 100)
    return n + 1


@pytest.fixture(name="watchdog")
def fixture_watchdog(monkeypatch):
    """faulthandler's C watchdog, recorded rather than armed: one that fires ends the
    whole process, and here that is the xdist worker. `test_watchdog_ends_held_calls`
    runs the real one in a child."""
    armed = {}
    monkeypatch.setattr(
        faulthandler,
        "dump_traceback_later",
        lambda s, exit=False: armed.update(s=s, exit=exit),
    )
    monkeypatch.setattr(faulthandler, "cancel_dump_traceback_later", armed.clear)
    return armed


def ticking():
    """Whether the interval timer `probe._call` arms is still running."""
    return signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0)


@pytest.mark.usefixtures("watchdog")
def test_run(tmp_path, monkeypatch):
    here = (None, __name__, "slow")
    got = probe.run((here, ((),), ((I,),), 0))
    assert got[(), (I,)].exact_ok
    write_tree(tmp_path, {"loose.py": "def rev(b):\n    return b[::-1] + b'!'\n"})
    loose = (str(tmp_path), str(tmp_path / "loose.py"), "rev")
    fps = probe.run((loose, ((),), ((Y,), (I,)), 1))
    assert fps[(), (Y,)].exact_ok and not fps[(), (I,)].exact_ok
    assert probe.run((loose, ((),), ((Y,),), 1)) == {((), (Y,)): fps[(), (Y,)]}
    assert probe.run(((None, __name__, "missing"), ((),), ((I,),), 0)) is None
    shaped = probe.run((here, ((),), ((I,),), probe.SHAPES))[(), (I,)]
    assert shaped[0][0] == probe.digest(2)[0] and shaped[probe.KINDLY] is None
    monkeypatch.setattr(probe, "CALL_TIMEOUT", 0.01)
    assert probe.run((here, ((),), ((I,),), 0)) is None
    assert not ticking()


@pytest.mark.usefixtures("watchdog")
def test_answered_takes_only_what_run_gives_the_task():
    key = ((), (I,))
    tasks = [((None, __name__, "slow"), *key, ps) for ps in range(probe.SHAPES + 1)]
    tasks = [(target, (b,), (k,), ps) for target, b, k, ps in tasks]
    got = [probe.run(task) for task in tasks]
    for a, task in enumerate(tasks):
        for b, result in enumerate(got):
            assert probe.answered(task, result) == (a == b or {a, b} == {0, 1})
    task, (plain, _, edge, shaped) = tasks[0], (g[key] for g in got)
    assert isinstance(plain, probe.Fingerprint) and plain.exact_ok
    for wrong in (
        None,
        5,
        [key],
        {},
        {key: None},
        {key: tuple(plain)},
        {key: plain, ((), (Y,)): plain},
        {key: plain._replace(exact=plain.exact[:-1])},
        {key: plain._replace(scale=list(plain.scale))},
        {key: plain._replace(scale=("s",) * len(plain.scale))},
        {key: plain._replace(exact_ok=1)},
    ):
        assert not probe.answered(task, wrong), wrong
    digests = (b"a", b"b")
    for task, row, entries in (
        (tasks[probe.EDGE], edge, ((), digests[:1], (b"a", "b"), (*digests, ""), 5)),
        (tasks[probe.SHAPES], shaped, (digests, (*digests, 5), (*digests, "", ""), 5)),
    ):
        assert probe.answered(task, {key: (None,) + row[1:]})
        for entry in entries:
            assert not probe.answered(task, {key: (entry,) + row[1:]}), entry
        assert not probe.answered(task, {key: row[1:]})
        assert not probe.answered(task, {key: list(row)})


def test_a_call_arms_the_watchdog_past_its_alarm_and_disarms_both(watchdog):
    seen = []

    def look():
        seen.append((dict(watchdog), ticking()))
        return 7

    assert probe._call(look, (), {}) == 7  # pylint: disable=protected-access
    assert seen == [({"s": 2 * probe.CALL_TIMEOUT + 1, "exit": True}, True)]
    assert not watchdog and not ticking()


def test_an_alarm_that_cuts_the_cleanup_short_stops_the_timers_itself(
    watchdog, monkeypatch
):
    # pylint: disable=protected-access
    monkeypatch.setattr(probe, "CALL_TIMEOUT", 0.02)
    cancel = faulthandler.cancel_dump_traceback_later
    cut = []

    def interrupted():
        if not cut:
            cut.append(1)
            raise probe._Late  # a tick landing as the cleanup starts
        cancel()

    monkeypatch.setattr(faulthandler, "cancel_dump_traceback_later", interrupted)
    with pytest.raises(probe._Late):
        probe._call(lambda: 1, (), {})
    assert watchdog and ticking()
    deadline = time.monotonic() + 30
    while ticking() and time.monotonic() < deadline:
        time.sleep(probe.CALL_TIMEOUT)
    assert not ticking() and not watchdog


def test_watchdog_ends_held_calls(tmp_path, monkeypatch):
    write_tree(
        tmp_path,
        {
            "held.py": "import signal, time\n"
            "def hold(n):\n"
            "    signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGALRM])\n"
            "    time.sleep(60)\n"
        },
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    task = ((None, "held", "hold"), ((),), ((I,),), 0)
    start = time.monotonic()
    with runtime.Workers(probe.run, 1) as pool:
        assert pool.map([task], 300, progress=False) == [None]
    assert time.monotonic() - start < 30
