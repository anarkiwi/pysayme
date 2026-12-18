"""Which library callables are API: reached from the top-level package through
``__all__`` or re-exports, and not an operator by another name."""

import ast
import fcntl
import operator

import numpy as np
import pytest
import scipy.ndimage
import scipy.signal

from conftest import install, write_tree
from pysayme import behaviour, extract, probe, runtime, sources


def record(name, bound=(), all_names=None, declared=None, explicit=(), imports=()):
    return extract.Module(
        name,
        tuple(imports),
        (),
        frozenset(bound),
        None if all_names is None else frozenset(all_names),
        (),
        all_names is not None if declared is None else declared,
        frozenset(explicit),
    )


def test_api_modules_follow_all_and_explicit_reexports():
    mods = [
        record("pd", ["api", "concat", "core"], ["api", "concat"]),
        record("pd.api", ["flatten"], ["flatten"]),
        record("pd.core", ["ops"]),
        record("pd.core.ops", ["rsub"], ["rsub"]),
        record("tc", ["nn", "fx", "tensor"], ["tensor"], explicit=["nn", "fx"]),
        record("tc.nn", ["functional"]),
        record("tc.nn.functional", ["relu"]),
        record("tc.fx", ["experimental"], ["trace"]),
        record("tc.fx.experimental", ["groupby"]),
        record("tc._C", ["ops"]),
        record("_tc", ["x"]),
        record("tgen.gen", ["Builder"]),
    ]
    assert sources.api_modules(mods) == {
        "pd",
        "pd.api",
        "tc",
        "tc.nn",
        "tc.nn.functional",
        "tc.fx",
    }
    assert "tgen.gen" not in sources.api_modules(mods)


def test_api_modules_runtime_links_and_undeclared_fallback():
    mods = [record("sp", ["submodules"], declared=True), record("sp.signal", ["f"])]
    assert sources.api_modules(mods) == {"sp"}
    assert sources.api_modules(mods, {("sp", "sp.signal"), ("sp", "np")}) == {
        "sp",
        "sp.signal",
    }
    flat = [record("p65"), record("p65.devices"), record("p65.devices.mpu", ["step"])]
    assert sources.api_modules(flat + [record("p65._x")]) == {
        "p65",
        "p65.devices",
        "p65.devices.mpu",
    }


def test_module_info_records_declared_and_explicit():
    src = "from . import nn as nn, fx\nimport os as os\n__all__ = ['t']\n"
    info = extract.module_info(ast.parse(src), "tc", True)
    assert info.declared and info.explicit == {"nn", "os"}
    assert not extract.module_info(ast.parse("x = 1\n"), "m", False).declared


PDLIKE = {
    "pdlike/__init__.py": """
        from pdlike.core.frame import concat_frames
        from . import api

        __all__ = ["api", "concat_frames"]
    """,
    "pdlike/api/__init__.py": """
        from pdlike.core.tools import flatten_rows

        __all__ = ["flatten_rows"]
    """,
    "pdlike/core/__init__.py": "",
    "pdlike/core/frame.py": """
        def concat_frames(frames, axis):
            out = []
            for frame in frames:
                if frame.empty or frame.shape[axis] == 0:
                    continue
                out.append(frame.values if axis else frame.values.T)
            return out[0].stack(out[1:]) if len(out) > 1 else out
    """,
    "pdlike/core/tools.py": """
        def flatten_rows(rows):
            flat = []
            for row in rows:
                for cell in row:
                    if cell is not None and cell == cell:
                        flat.append(float(cell) * 2.5)
            return flat
    """,
    "pdlike/core/ops.py": """
        __all__ = ["groupby_rows", "rsub"]


        def rsub(left, right):
            return right - left


        def groupby_rows(rows, key):
            groups = {}
            for row in rows:
                k = row[key] if key < len(row) else None
                groups.setdefault(k, []).append(len(row) * 3)
            return {k: sum(v) for k, v in groups.items() if k is not None}
    """,
}

FLAT = {
    "flat65/__init__.py": "",
    "flat65/devices/__init__.py": "",
    "flat65/devices/mpu.py": """
        def step(pc, ops):
            seen = {}
            while pc not in seen and pc < len(ops):
                seen[pc] = ops[pc]
                pc += ops[pc] % 7 + 1
            return sorted(seen.items(), key=lambda kv: kv[1])
    """,
}


@pytest.fixture(name="libs")
def fixture_libs(tmp_path, monkeypatch):
    site = install(tmp_path / "site", "pdlike", PDLIKE)
    install(site, "flat65", FLAT)
    monkeypatch.syspath_prepend(str(site))
    return site


@pytest.mark.usefixtures("libs")
@pytest.mark.parametrize("introspect", [True, False])
def test_library_index_counts_only_reachable_definitions(introspect):
    funcs, _ = sources.library_index(
        ["pdlike", "flat65"], introspect=introspect, progress=False
    )
    assert {f.qualname: f.public for f in funcs} == {
        "pdlike:concat_frames": True,
        "pdlike.api:flatten_rows": True,
        "pdlike.core.ops:groupby_rows": False,
        "flat65.devices.mpu:step": True,
    }


@pytest.mark.usefixtures("libs")
def test_probeable_callables_are_api_only():
    by_name = sources.indexes_by_name(["pdlike", "flat65"], progress=False, jobs=2)
    paths = {n: sorted(c.path for c in i.callables) for n, i in by_name.items()}
    assert paths == {
        "pdlike": [
            "pdlike.api:flatten_rows",
            "pdlike:concat_frames",
        ],
        "flat65": ["flat65.devices.mpu:step"],
    }
    assert "pdlike.core.ops" not in by_name["pdlike"].api


def test_resolve_prefers_an_api_path(tmp_path):
    entries = [(tmp_path / "m.py", "d/m.py", "m")]
    rec = ("compiled", "m", "f", "builtin_function_or_method", "(x)", "")
    spec = probe.Spec((frozenset({"f8[]"}),))
    collected = {"m.inner": [("f", rec, spec)], "m.zz.deeper": [("f", rec, spec)]}
    _, compiled, probed = runtime.resolve(
        entries, collected, frozenset({"m.zz.deeper"})
    )
    assert [c.path for c in probed] == ["m.zz.deeper:f"]
    assert [c.path for c in compiled] == ["m.zz.deeper:f"]
    _, _, probed = runtime.resolve(entries, collected, frozenset({"m"}))
    assert not probed
    assert runtime.links({"m": [("sub", ("module", "m.sub"), None)]}) == {
        ("m", "m.sub")
    }


def rsub(left, right):
    """Docstring."""
    return right - left


def apply_op(a, b):
    return op(a, b)  # pylint: disable=undefined-variable # noqa: F821


def negate_and(a, b):
    return not a and -b < 3


def two_steps(x):
    y = x + 1
    return y


def through_attr(x):
    return x.real + 1


def with_const(x):
    return np.roll(x, 2)


def keyworded(x, y):
    return np.add(x, y, out=None)


@pytest.mark.parametrize(
    "fn, want",
    [
        (operator.mul, True),
        (operator.sub, True),
        (rsub, True),
        (apply_op, True),
        (negate_and, True),
        (lambda a, b: b * a, True),
        (two_steps, False),
        (through_attr, False),
        (with_const, False),
        (keyworded, False),
        (np.sinc, False),
        (np.logical_and, False),
        (np.bitwise_count, False),
        (scipy.signal.windows.hann, False),
        (scipy.ndimage.uniform_filter1d, False),
        (print, False),
    ],
)
def test_operator_only(fn, want):
    assert probe.operator_only(fn) is want
    if want:
        assert probe.spec(fn) is None


REAL = {
    "numpy": (
        "numpy",
        "numpy.lib._function_base_impl",
        "numpy.lib._shape_base_impl",
        "numpy._core.arrayprint",
        "numpy._core.fromnumeric",
        "numpy._core.numeric",
        "numpy._core.shape_base",
    ),
    "scipy": (
        "scipy",
        "scipy.signal",
        "scipy.signal.windows",
        "scipy.signal.windows._windows",
        "scipy.ndimage",
        "scipy.ndimage._filters",
    ),
}
SURVIVE = {
    "numpy:sinc",
    "numpy:logical_and",
    "numpy:bitwise_count",
    "scipy.signal.windows:hann",
    "scipy.ndimage:uniform_filter1d",
}

APP = {
    "app/__init__.py": "",
    "app/dsp.py": """
        import numpy as np


        def sinc_of(x: np.ndarray) -> np.ndarray:
            y = np.pi * np.where(x == 0, 1.0e-20, x)
            return np.sin(y) / y


        def window(n: int) -> np.ndarray:
            if n == 1:
                return np.ones(1)
            k = np.arange(n)
            return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / (n - 1))


        def both(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return (a != 0) & (b != 0)


        def ones_in(n: int) -> int:
            return bin(abs(n)).count("1")


        def boxcar(x: np.ndarray, size: int) -> np.ndarray:
            left, right = size // 2, size - size // 2 - 1
            padded = np.concatenate([x[left - 1 :: -1] if left else x[:0], x,
                                     x[: -right - 1 : -1] if right else x[:0]])
            c = np.concatenate([[0.0], np.cumsum(padded)])
            return (c[size:] - c[:-size]) / size
    """,
}
APP_KEYS = {
    "app/dsp.py:sinc_of -> numpy:sinc",
    "app/dsp.py:window -> scipy.signal.windows:hann",
    "app/dsp.py:both -> numpy:logical_and",
    "app/dsp.py:ones_in -> numpy:bitwise_count",
    "app/dsp.py:boxcar -> scipy.ndimage:uniform_filter1d",
}


@pytest.fixture(name="real", scope="module")
def fixture_real(tmp_path_factory, worker_id):
    """Indexes of a slice of the installed numpy and scipy, built by the first xdist
    worker to want them and read from its cache by the rest."""
    found = [
        (n, [e for e in sources.dist_files(n) if e[2] in mods])
        for n, mods in REAL.items()
    ]
    base = tmp_path_factory.getbasetemp()
    cache = (base if worker_id == "master" else base.parent) / "real-index"
    cache.mkdir(exist_ok=True)
    with pytest.MonkeyPatch.context() as mp, open(cache / "lock", "wb") as lock:
        mp.setenv("PYSAYME_CACHE", str(cache))
        fcntl.flock(lock, fcntl.LOCK_EX)
        return sources.build(found, jobs=2, progress=False)


def test_real_api_survives(real):
    paths = {c.path for i in real for c in i.callables}
    assert SURVIVE <= paths
    assert {"scipy.signal", "scipy.signal.windows", "scipy.ndimage"} <= real[1].api


@pytest.mark.parametrize("edges", [False, True])
def test_real_matches_survive(real, tmp_path, edges):
    root = write_tree(tmp_path, APP)
    files = sources.project_files(["app"], root)
    project = behaviour.project_candidates(files)
    idx = [
        i._replace(callables=[c for c in i.callables if c.path in SURVIVE])
        for i in real
    ]
    found = behaviour.find(
        project, idx, jobs=2, cache=False, progress=False, edges=edges
    )
    assert {f.key() for f in found} == APP_KEYS


WRAPLIB = {
    "wraplib/__init__.py": """
        __all__ = ["product"]


        def product(a: int, b: int) -> int:
            out = a
            out *= b
            return out
    """,
}
WRAPAPP = {
    "wapp/__init__.py": "",
    "wapp/sdcc.py": """
        def mul16(a: int, b: int) -> int:
            return (a * b) & 0xFFFF


        def times(a: int, b: int) -> int:
            return b * a
    """,
}


@pytest.mark.parametrize("edges", [False, True])
def test_edge_probes_drop_a_product_that_wraps(tmp_path, monkeypatch, edges):
    site = install(tmp_path / "site", "wraplib", WRAPLIB)
    monkeypatch.syspath_prepend(str(site))
    root = write_tree(tmp_path / "proj", WRAPAPP)
    project = behaviour.project_candidates(sources.project_files(["wapp"], root))
    idx = sources.indexes(["wraplib"], jobs=2, progress=False)
    found = behaviour.find(project, idx, 2, False, progress=False, edges=edges)
    want = {"wapp/sdcc.py:times -> wraplib:product"}
    if not edges:
        want.add("wapp/sdcc.py:mul16 -> wraplib:product")
    assert {f.key() for f in found} == want


def testedges_agree():
    a, b = (b"1", b"s"), (b"2", b"s")
    assert behaviour.edges_agree(None, (a,), False)
    assert behaviour.edges_agree((a, None), (b, a), True)
    assert not behaviour.edges_agree((a, None), (b, a), False)


LOOKALIKES = {
    "numpy:unstack",
    "numpy:array2string",
    "numpy:format_float_positional",
    "numpy:take",
    "numpy:array_split",
    "numpy:binary_repr",
    "numpy:base_repr",
}
LOOKAPP = {
    "look/__init__.py": "",
    "look/shapes.py": """
        import math

        import numpy as np


        def json_default(x):
            if hasattr(x, "tolist"):
                return x.tolist()
            return str(x)


        def json_default_strict(x):
            if isinstance(x, np.generic):
                return x.item()
            if isinstance(x, np.ndarray):
                return x.tolist()
            raise TypeError(type(x).__name__)


        def table_floats(entry):
            if isinstance(entry, str):
                return [float(v) for v in entry.split(",")]
            if isinstance(entry, dict):
                return [float(entry["lo"]), float(entry["hi"])]
            return [float(v) for v in entry]


        def flatten_names(groups):
            out = []
            for g in groups:
                if isinstance(g, (list, tuple, np.ndarray)):
                    out.extend(flatten_names(g))
                else:
                    out.append(g)
            return out


        def as_list(x):
            if isinstance(x, (np.ndarray, list, tuple)):
                return list(x)
            return None


        def to_jsonable(x):
            if isinstance(x, dict):
                return {k: to_jsonable(v) for k, v in x.items()}
            if isinstance(x, (list, tuple, np.ndarray)):
                return [to_jsonable(v) for v in x]
            if isinstance(x, float) and not math.isfinite(x):
                return None
            return x


        def drop_outer(points):
            cut = 2.0 * max(abs(p) for p in points)
            return [p for p in points if abs(p) < cut]


        def listify(x):
            if isinstance(x, (str, int, float)):
                return [x]
            return list(x)


        def tail_path(p):
            return "/".join(str(p).split("/")[-2:])


        def format_unit(v):
            if v is None:
                return "-"
            return f"{v}"


        def qualified(obj):
            if callable(obj):
                return f"{obj.__module__}.{obj.__qualname__}"
            return str(obj)


        def wire_value(v):
            if isinstance(v, bool):
                return "1" if v else "0"
            return str(v)


        def format_hz(hz: float) -> str:
            if abs(hz) >= 1e6:
                return f"{hz / 1e6}M"
            if abs(hz) >= 1e3:
                return f"{hz / 1e3}k"
            return f"{hz}"


        def read_all(store, name):
            v = store[name][()]
            if isinstance(v, bytes):
                return v.decode()
            return v


        def split_rows(x):
            return tuple(x[i] for i in range(len(x)))


        def chunks(x: np.ndarray, n: int) -> list:
            q, r = divmod(len(x), n)
            out, start = [], 0
            for i in range(n):
                stop = start + q + (i < r)
                out.append(x[start:stop])
                start = stop
            return out


        def to_bin(n: int) -> str:
            return format(n, "b")
    """,
}
LOOK_KEYS = {
    "look/shapes.py:split_rows -> numpy:unstack",
    "look/shapes.py:chunks -> numpy:array_split",
}


def test_list_and_str_lookalikes_do_not_match(real, tmp_path):
    root = write_tree(tmp_path, LOOKAPP)
    project = behaviour.project_candidates(sources.project_files(["look"], root))
    idx = [
        i._replace(callables=[c for c in i.callables if c.path in LOOKALIKES])
        for i in real
    ]
    found = behaviour.find(project, idx, 2, False, progress=False)
    assert {f.key() for f in found} == LOOK_KEYS
    found = behaviour.find(project, idx, 2, False, ambiguous=True, progress=False)
    assert {f.key() for f in found} - LOOK_KEYS == {
        "look/shapes.py:to_bin -> numpy:binary_repr"
    }


CMPLIB = {
    "cmplib/__init__.py": """
        __all__ = ["config_equals", "all_close", "uniq"]


        def _parts_equal(a, b):
            return a == b


        def config_equals(q1, q2):
            if q1 is None or q2 is None:
                return q1 == q2
            try:
                same = _parts_equal(q1.activation, q2.activation)
                return same and _parts_equal(q1.weight, q2.weight)
            except AttributeError:
                return q1 == q2


        def all_close(a, b, rtol=1e-9):
            if isinstance(a, dict) and isinstance(b, dict):
                return sorted(a) == sorted(b) and all(
                    all_close(a[k], b[k], rtol) for k in a
                )
            seq = (list, tuple)
            if isinstance(a, seq) and isinstance(b, seq):
                return len(a) == len(b) and all(
                    map(lambda x, y: all_close(x, y, rtol), a, b)
                )
            if isinstance(a, float) or isinstance(b, float):
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    return abs(a - b) <= rtol * max(abs(a), abs(b))
            return a == b


        def uniq(seq, idfun=None, as_list=True):
            seen, out = set(), []
            for s in seq:
                k = s if idfun is None else idfun(s)
                if k not in seen:
                    seen.add(k)
                    out.append(s)
            return out if as_list else iter(out)
    """,
}
CMPAPP = {
    "capp/__init__.py": "",
    "capp/nest.py": """
        import math


        def nested_close(a, b):
            if isinstance(a, dict):
                return (
                    isinstance(b, dict)
                    and a.keys() == b.keys()
                    and all(nested_close(a[k], b[k]) for k in a)
                )
            if isinstance(a, (list, tuple)):
                return len(a) == len(b) and all(
                    nested_close(x, y) for x, y in zip(a, b)
                )
            return abs(a - b) < 1e-9


        def exactly(a, b):
            return a == b


        def tree_equal(a, b, *, rtol=1e-9, atol=0.0) -> bool:
            if a is b:
                return True
            if a is None or b is None:
                return a is b
            num = (int, float)
            if isinstance(a, num) and isinstance(b, num):
                if isinstance(a, float) or isinstance(b, float):
                    return math.isclose(a, b, rel_tol=rtol, abs_tol=atol)
                return a == b
            if isinstance(a, dict) and isinstance(b, dict):
                return a.keys() == b.keys() and all(
                    tree_equal(a[k], b[k], rtol=rtol, atol=atol) for k in a
                )
            if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
                if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))):
                    return False
                return len(a) == len(b) and all(
                    tree_equal(x, y, rtol=rtol, atol=atol)
                    for x, y in zip(a, b, strict=True)
                )
            return a == b


        def as_list(spec):
            return list(spec)


        def unique(seq):
            return list(dict.fromkeys(seq))
    """,
}


@pytest.mark.parametrize(
    "lib, want",
    [
        ("cmplib:config_equals", "capp/nest.py:exactly"),
        ("cmplib:all_close", "capp/nest.py:tree_equal"),
        ("cmplib:uniq", "capp/nest.py:unique"),
    ],
)
def test_tolerant_equality_is_not_exact_equality(tmp_path, monkeypatch, lib, want):
    site = install(tmp_path / "site", "cmplib", CMPLIB)
    monkeypatch.syspath_prepend(str(site))
    root = write_tree(tmp_path / "proj", CMPAPP)
    project = behaviour.project_candidates(sources.project_files(["capp"], root))
    idx = [
        i._replace(callables=[c for c in i.callables if c.path == lib])
        for i in sources.indexes(["cmplib"], jobs=2, progress=False)
    ]
    found = behaviour.find(project, idx, 2, False, progress=False)
    assert {f.key() for f in found} == {f"{want} -> {lib}"}


def test_shapes_agree():
    s, t, n = (b"1", b"1", "s"), (b"2", b"2", "s"), (b"3", b"3", "")
    kindly = (s, (), None, n)
    assert behaviour.shapes_agree(None, kindly, False)
    assert behaviour.shapes_agree(kindly + (None, s), kindly + (None, s), False)
    assert not behaviour.shapes_agree(kindly + (None,), kindly + (s,), False)
    assert not behaviour.shapes_agree(kindly + (s,), kindly + (t,), True)
    assert behaviour.shapes_agree(kindly + ((),), kindly + (s,), False)
    numeric = (n, n, n, n)
    assert behaviour.shapes_agree(numeric + (None,), numeric + (n,), False)
    assert behaviour.shapes_agree((n, None, n, n, s), (n, n, (), n, t), False)
    assert not behaviour.shapes_agree((n,) * 4, (n, s, n, n), False)


def test_shapes_agree_on_pair_probes_only_for_truth_values():
    yes, no, num = (b"y", b"y", "b"), (b"n", b"n", "b"), (b"3", b"3", "")
    head = (num,) * (probe.KINDLY + probe.N_FOREIGN)
    assert not behaviour.shapes_agree(head + (yes,), head + (no,), False)
    assert behaviour.shapes_agree(head + (yes,), head + (yes,), False)
    assert behaviour.shapes_agree(head + (yes, None), head + (num, no), False)
    assert behaviour.shapes_agree(head + ((), yes), head + (no, ()), False)
