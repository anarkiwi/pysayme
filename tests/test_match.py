"""The prefix-filtered join against brute force; match selection; constants."""

import ast
from textwrap import dedent

import numpy as np
import pytest

from pysayme import extract, match
from pysayme.extract import Const, Func


def funcs(sets, prefix, public=None):
    return [
        Func(f"{prefix}:f{i}", f"{prefix}.py", i, np.asarray(s, np.uint64), pub)
        for i, (s, pub) in enumerate(zip(sets, public or [True] * len(sets)))
    ]


def brute(psets, lsets, copy, inlined, min_inlined):
    """{(project, library): (inlined?, score)} by dense set algebra."""
    universe = np.unique(np.concatenate(psets + lsets))

    def dense(sets):
        m = np.zeros((len(sets), len(universe)), np.int64)
        for i, s in enumerate(sets):
            m[i, np.searchsorted(universe, s)] = 1
        return m

    p, lib = dense(psets), dense(lsets)
    shared = p @ lib.T
    ps, ls = p.sum(1)[:, None], lib.sum(1)[None, :]
    jac = shared / (ps + ls - shared)
    inl = shared / ls
    is_copy = jac >= copy
    is_inl = ~is_copy & (inl >= inlined) & (ls >= min_inlined)
    return {
        (i, j): (bool(is_inl[i, j]), float(inl[i, j] if is_inl[i, j] else jac[i, j]))
        for i, j in zip(*np.nonzero(is_copy | is_inl))
    }


def random_sets(rng, n_proj, n_lib, universe):
    """Library sets, and project sets that are noisy copies, supersets or random."""
    skew = rng.zipf(1.3, universe * 4) % universe
    lsets = [
        np.unique(rng.choice(skew, rng.integers(5, 80)).astype(np.uint64))
        for _ in range(n_lib)
    ]
    psets = []
    for _ in range(n_proj):
        base = lsets[rng.integers(n_lib)]
        keep = base[rng.random(len(base)) < rng.uniform(0.5, 1.0)]
        extra = rng.choice(universe, rng.integers(0, 2 * len(base) + 1))
        psets.append(
            np.unique(
                np.concatenate([keep, extra.astype(np.uint64), [np.uint64(universe)]])
            )
        )
    return psets, lsets


@pytest.mark.parametrize("jobs", [1, 3])
@pytest.mark.parametrize("seed", range(6))
def test_join_matches_brute_force(seed, jobs):
    rng = np.random.default_rng(seed)
    psets, lsets = random_sets(rng, 300, 60, 300)
    copy, inlined, min_inlined = [
        (match.COPY, match.INLINED, match.MIN_INLINED),
        (0.3, 0.5, 10),
    ][seed % 2]
    want = brute(psets, lsets, copy, inlined, min_inlined)
    assert want
    pi, li, inl, score = match._join(  # pylint: disable=protected-access
        funcs(psets, "p"), funcs(lsets, "l"), copy, inlined, min_inlined, jobs
    )
    got = {(int(i), int(j)): (bool(k), s) for i, j, k, s in zip(pi, li, inl, score)}
    assert got.keys() == want.keys()
    for key, (kind, s) in want.items():
        assert got[key][0] == kind and got[key][1] == pytest.approx(s)
    pi, li, inl, _ = match._join(  # pylint: disable=protected-access
        funcs(psets, "p"), funcs(psets, "p"), copy, inlined, min_inlined, jobs
    )
    got = {(int(i), int(j)): bool(k) for i, j, k in zip(pi, li, inl)}
    assert got == {
        k: v[0] for k, v in brute(psets, psets, copy, inlined, min_inlined).items()
    }


def test_join_boundaries():
    """Jaccard exactly COPY and containment exactly INLINED both qualify."""
    r = np.arange
    lib = [r(0, 15), r(100, 130), r(200, 215)]
    proj = [
        np.concatenate([r(0, 9), r(50, 55)]),
        np.concatenate([r(100, 121), r(300, 400)]),
        np.concatenate([r(200, 208), r(500, 507)]),
    ]
    got = {
        (int(i), int(j)): (bool(k), round(float(s), 9))
        for i, j, k, s in zip(
            *match._join(  # pylint: disable=protected-access
                funcs(proj, "p"), funcs(lib, "l"), match.COPY, match.INLINED, 30
            )
        )
    }
    assert got == {(0, 0): (False, 0.45), (1, 1): (True, 0.7)}


def test_find_selection():
    r = np.arange
    a, b, c = r(0, 40), r(1000, 1040), r(2000, 2040)
    lib = funcs(
        [a, a.copy(), b, np.concatenate([b[:20], r(3000, 3020)]), c],
        "lib",
        [True, True, True, True, False],
    )
    lib[1].qualname = "vendored.copy:f0"
    proj = funcs(
        [a, np.concatenate([b[:20], r(3000, 3010), b[20:30]]), c, r(9000, 9040)],
        "proj",
    )
    found = match.find(proj, lib)
    assert [(m.project.qualname, m.library.qualname, m.kind) for m in found] == [
        ("proj:f0", "lib:f0", "copy")
    ]
    assert found[0].score == 1.0 and found[0].rivals == 1
    assert str(found[0]).startswith("proj.py:0 proj:f0 duplicates lib:f0 (lib.py:0)")
    every = {
        m.project.qualname: m
        for m in match.find(proj, lib, private=True, ambiguous=True)
    }
    assert set(every) == {"proj:f0", "proj:f1", "proj:f2"}
    assert every["proj:f1"].rivals == 2
    assert every["proj:f2"].library.qualname == "lib:f4"
    assert match.find([], lib) == [] and match.find(proj, []) == []
    lib[1].qualname = "lib:other"
    assert "proj:f0" in {m.project.qualname for m in match.find(proj, lib)}


def test_find_inlined():
    r = np.arange
    lib = funcs([r(0, 40)], "lib")
    proj = funcs([np.concatenate([r(0, 30), r(100, 200)])], "proj")
    (m,) = match.find(proj, lib)
    assert (m.kind, m.score) == ("inlined", 0.75)
    assert " inlines " in str(m)
    assert match.find(proj, lib, min_inlined=41) == []


def test_find_self():
    r = np.arange
    a, b, c, d, e, f, g = (r(k * 1000, k * 1000 + 40) for k in range(7))
    sets = {
        "b.py:g": a,
        "a.py:f": a.copy(),
        "c.py:outer": b,
        "c.py:outer.inner": b.copy(),
        "e.py:big": np.concatenate([c, r(10000, 10100)]),
        "d.py:h": c[:35],
        "tests/test_x.py:test_a": d,
        "tests/test_y.py:Case.test_b": d.copy(),
        "tests/test_x.py:helper": e[:35],
        "tests/test_y.py:test_c": np.concatenate([e, r(11000, 11100)]),
        "tests/test_x.py:test_d": f,
        "tests/test_y.py:test_e": np.concatenate([f, r(12000, 12100)]),
        "g.py:w": g,
        "h.py:p": np.concatenate([g[:30], r(7000, 7010)]),
        "h.py:q": np.concatenate([g[10:], r(8000, 8010)]),
    }
    fs = [Func(q.partition(":")[2], q.partition(":")[0], 1, s) for q, s in sets.items()]
    found = match.find_self(fs)
    assert [(m.key(), m.kind) for m in found] == [
        ("a.py:f -> b.py:g", "copy"),
        ("d.py:h -> e.py:big", "inlined"),
        ("tests/test_x.py:helper -> tests/test_y.py:test_c", "inlined"),
        ("tests/test_x.py:test_a -> tests/test_y.py:Case.test_b", "copy"),
        ("tests/test_x.py:test_d -> tests/test_y.py:test_e", "inlined"),
    ]
    assert str(found[0]) == "a.py:1 f duplicates b.py:1 g score=1.00"
    assert str(found[1]) == "d.py:1 h is inlined in e.py:1 big score=1.00"
    every = {m.key(): m for m in match.find_self(fs, ambiguous=True)}
    assert set(every) - {m.key() for m in found} == {
        "g.py:w -> h.py:p",
        "g.py:w -> h.py:q",
    }
    assert every["g.py:w -> h.py:p"].rivals == 2
    assert match.find_self([]) == []


def test_canonical():
    c = match.canonical
    assert c({"a": 1, "b": (1, 2)}) == c({"b": (1, 2), "a": 1})
    assert c({1, 2, 3}) == c(frozenset((3, 2, 1)))
    assert c([1, 2]) == c((1, 2)) != c((2, 1))
    assert c(1) != c("1") and c((1,)) != c({1})


def const(q, v, public=True):
    return Const(q, "x.py", 1, v, public)


def test_find_constants():
    lib = [
        const("lib:TIMEOUT", 300),
        const("lib:COLORS", ("r", "g", "b")),
        const("lib:STEPS", (1, 2, 3, 4)),
        const("lib:EVENS", (2, 4, 8)),
        const("lib:_SECRET", ("p", "q", "r")),
        const("lib._m:HIDDEN", ("x", "y", "z"), public=False),
        const("lib:MAP", {"a": 1, "b": 2, "c": 3}),
        const("lib:PAIR", ("k", "v")),
    ]
    proj = [
        const("TIMEOUT", 300),
        const("DELAY", 300),
        const("PALETTE", ("r", "g", "b")),
        const("SEQ", (1, 2, 3, 4)),
        const("POW", (2, 4, 8)),
        const("SECRET", ("p", "q", "r")),
        const("HIDDEN", ("x", "y", "z")),
        const("TABLE", {"c": 3, "b": 2, "a": 1}),
        const("DUO", ("k", "v")),
        const("STEPS", (1, 2, 3, 4)),
    ]

    def names(found):
        return {(p.qualname, lb.qualname) for p, lb in found}

    public = {
        ("TIMEOUT", "lib:TIMEOUT"),
        ("PALETTE", "lib:COLORS"),
        ("POW", "lib:EVENS"),
        ("TABLE", "lib:MAP"),
        ("STEPS", "lib:STEPS"),
    }
    assert names(match.find_constants(proj, lib)) == public
    assert names(match.find_constants(proj, lib, private=True)) == public | {
        ("SECRET", "lib:_SECRET"),
        ("HIDDEN", "lib._m:HIDDEN"),
    }


def test_shape_counts_free_names():
    a = np.arange(0, 40)
    lib = funcs([a, a.copy()], "lib")
    proj = funcs([a.copy()], "proj")
    assert [m.rivals for m in match.find(proj, lib)] == [1]
    lib[1].free = 1
    assert not match.find(proj, lib)
    assert [m.rivals for m in match.find(proj, lib, ambiguous=True)] == [2]


def test_self_join_template_ignores_callees():
    a = np.arange(0, 40)
    fs = funcs([a, a.copy(), a.copy()], "p")
    for i, f in enumerate(fs):
        f.path, f.free = f"m{i}.py", i
    assert len(match.find_self(fs)) == 3


def test_balanced_chunks_cover_rows_evenly():
    balanced = match._balanced  # pylint: disable=protected-access
    sizes = np.array([100, 1, 1, 1, 100, 1, 1, 100])
    bounds = balanced(sizes, 3)
    assert bounds[0] == 0 and bounds[-1] == len(sizes)
    totals = [sizes[a:b].sum() for a, b in zip(bounds[:-1], bounds[1:])]
    assert len(totals) == 3 and max(totals) <= 103
    assert list(balanced(np.array([5]), 4)) == [0, 1]


def parsed(files, min_shingles=12):
    """Detailed Funcs of {path: source}, as the gate indexes the project."""
    out = []
    for path, src in files.items():
        tree = ast.parse(dedent(src))
        out += extract.functions(tree, path, min_shingles=min_shingles, detail=True)
    return out


def keys(found):
    return {m.key() for m in found}


CHECKPOINT = {
    "iq/checkpoint.py": '''
        import os
        import subprocess


        def _git(path, *args):
            """One git command's stdout in the tree at `path`, or None."""
            try:
                found = subprocess.run(
                    ["git", "-C", str(path or "."), *args],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=5,
                )
            except OSError:
                return None
            return found.stdout.strip() if found.returncode == 0 else None


        def git_rev(path=None):
            """The revision of the tree at `path`."""
            named = os.environ.get(REVISION_ENV, "").strip()
            return named or _git(path, "rev-parse", "--short", "HEAD") or ""


        def git_tag(path=None):
            """The tag naming the tree at `path` exactly."""
            named = os.environ.get(TAG_ENV, "").strip()
            return named or _git(path, "describe", "--tags", "--exact-match") or ""
        ''',
}

CLOCK = {
    "ts/functional.py": """
        import numpy as np


        def _clock_impaired(data, jitter_ppm, drift_ppm, rng):
            n = np.arange(len(data))
            drift = np.cumsum(rng.normal(0, drift_ppm * 1e-6, len(data)))
            jitter = rng.normal(0, jitter_ppm * 1e-6, len(data))
            return np.interp(n + n * drift + jitter, n, data)


        def clock_drift(data, drift_ppm=10, rng=None):
            rng = rng or np.random.default_rng()
            return _clock_impaired(data, 0, drift_ppm, rng)


        def clock_jitter(data, jitter_ppm=10, rng=None):
            rng = rng or np.random.default_rng()
            return _clock_impaired(data, jitter_ppm, 0, rng)
        """,
}


@pytest.mark.parametrize(
    "files, pair",
    [
        (CHECKPOINT, "iq/checkpoint.py:git_rev -> iq/checkpoint.py:git_tag"),
        (CLOCK, "ts/functional.py:clock_drift -> ts/functional.py:clock_jitter"),
    ],
)
def test_self_pairs_sharing_one_call_are_not_copies(files, pair):
    fs = parsed(files)
    assert pair in keys(match.find_self(fs, defined=()))
    assert pair not in keys(match.find_self(fs))


MODULATE = """
    import numpy as np


    def ofdm_modulate(grid, fft_size, prefix, carriers):
        symbols = np.zeros((len(grid), fft_size), complex)
        symbols[:, carriers] = grid
        time = np.fft.ifft(symbols, axis=1) * np.sqrt(fft_size)
        out = [np.concatenate([t[-p:], t]) for t, p in zip(time, prefix)]
        return np.concatenate(out) / np.sqrt(np.mean(np.abs(grid) ** 2))
"""

NR = """
    import numpy as np
    from ts.lte import ofdm_modulate as lte_modulate


    def ofdm_modulate(grid, fft_size, spacing_hz):
        symbols = np.zeros((len(grid), fft_size), complex)
        symbols[:, centred(fft_size)] = grid
        time = np.fft.ifft(symbols, axis=1) * np.sqrt(fft_size)
        prefix = lengths(fft_size, spacing_hz)
        out = [np.concatenate([t[-p:], t]) for t, p in zip(time, prefix)]
        return CALLEE(grid, fft_size, prefix, centred(fft_size)) + np.concatenate(out)
"""


@pytest.mark.parametrize("callee, reported", [("lte_modulate", False), ("other", True)])
def test_self_pair_where_one_calls_the_other(callee, reported):
    fs = parsed({"ts/lte.py": MODULATE, "ts/nr.py": NR.replace("CALLEE", callee)})
    pair = "ts/lte.py:ofdm_modulate -> ts/nr.py:ofdm_modulate"
    assert (pair in keys(match.find_self(fs))) is reported


COPIES = """
    def summarize(rows, key):
        totals = {}
        for row in rows:
            name = row[key].strip().lower()
            if not name or name.startswith("#"):
                continue
            totals[name] = totals.get(name, 0) + row["count"] * row["weight"]
        ranked = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
        return _render(ranked, key)
"""


def test_real_copy_calling_one_project_function_is_still_reported():
    other = COPIES.replace("summarize", "tally").replace(
        "_render(ranked, key)", "_render(ranked, 'x')"
    )
    helper = """
        def _render(ranked, key):
            lines = [f"{key}: {name} {total:.3f}" for name, total in ranked if total]
            width = max((len(line) for line in lines), default=0)
            return "\\n".join(line.rjust(width) for line in lines)
    """
    fs = parsed({"a.py": COPIES, "b.py": other, "c.py": helper})
    (m,) = match.find_self(fs)
    assert m.key() == "a.py:summarize -> b.py:tally" and m.kind == "copy"


FUZZ = {
    "tests/test_status_fuzz.py": """
        def test_random_status_programs_are_exact(seed):
            assert differential(
                program(seed, size=40, kind="status", flags=0xFF, origin=0xC000),
                lift_entry(seed, 0xC000, depth=3, fuse=True, inline=False),
                cycles=4096,
                decimal=False,
                trace=None,
                budget=64,
                strict=True,
            )
            assert {op.mode for op in OPS} <= MODES
    """,
    "tests/test_carry_fuzz.py": """
        def test_random_carry_programs_are_exact(seed):
            assert differential(
                program(seed, size=40, kind="carry", flags=0xFF, origin=0xC000),
                lift_entry(seed, 0xC000, depth=3, fuse=True, inline=False),
                cycles=4096,
                decimal=False,
                trace=None,
                budget=64,
                strict=True,
            )
            while QUEUE:
                QUEUE.pop().close()
    """,
}


def test_pair_sharing_mostly_calls_is_dropped():
    fs = parsed(FUZZ, min_shingles=0)
    pair = "tests/test_carry_fuzz.py:test_random_carry_programs_are_exact -> "
    pair += "tests/test_status_fuzz.py:test_random_status_programs_are_exact"
    kw = {"min_shingles": 4}
    assert pair in keys(match.find_self(fs, defined=(), **kw))
    helpers = {"program", "lift_entry", "differential"}
    assert pair not in keys(match.find_self(fs, defined=helpers, **kw))
    assert pair in keys(match.find_self(fs, **kw))
    assert pair in keys(match.find_self(fs, defined={"program"}, **kw))


def test_library_wrapper_is_not_a_copy():
    lib = parsed({"lib/core.py": COPIES.replace("_render", "render")})
    lib[0].qualname = "lib.core:summarize"
    wrapper = COPIES.replace("_render(ranked, key)", "summarize(rows, key)")
    proj = parsed({"p.py": wrapper})
    assert match.find(proj, lib) == []
    proj = parsed({"p.py": wrapper.replace("return summarize(", "return other(")})
    assert [m.key() for m in match.find(proj, lib)] == [
        "p.py:summarize -> lib.core:summarize"
    ]


def test_find_scope():
    a = np.arange(0, 40)
    lib = funcs([a], "lib")
    proj = funcs([a.copy(), a.copy()], "proj")
    proj[1].path = "tests/test_p.py"
    out = match.find(proj, lib, scope=([False, True], [False]))
    assert [m.project.path for m in out] == ["tests/test_p.py"]
    assert len(match.find(proj, lib, scope=([False, False], [True]))) == 2


def test_find_constants_trivial_and_scope():
    lib = [
        const("sig:REGISTRY", {}),
        const("sig:HALF", 0.5),
        const("sig:UNKNOWN", "unknown"),
        const("sig:TIMEOUT", 300),
        const("sig:COLORS", ("r", "g", "b")),
    ]
    proj = [
        const("REGISTRY", {}),
        const("HALF", 0.5),
        const("UNKNOWN", "unknown"),
        const("RESOLVED", "resolved"),
        const("TIMEOUT", 300),
        const("PALETTE", ("r", "g", "b")),
    ]
    got = {(p.qualname, lb.qualname) for p, lb in match.find_constants(proj, lib)}
    assert got == {("TIMEOUT", "sig:TIMEOUT"), ("PALETTE", "sig:COLORS")}
    wide = [False] * 4 + [True, False]
    scoped = match.find_constants(proj, lib, scope=(wide, [False] * 5))
    assert [(p.qualname, lb.qualname) for p, lb in scoped] == [
        ("TIMEOUT", "sig:TIMEOUT")
    ]


def test_test_thresholds_apply_to_pairs_of_tests():
    r = np.arange
    half = (r(0, 60), r(20, 80))
    sets = {
        "tests/test_a.py:test_x": half[0],
        "tests/test_a.py:test_y": half[1],
        "pkg/a.py:f": half[0] + 1000,
        "pkg/b.py:g": half[1] + 1000,
        "tests/test_b.py:test_z": half[0] + 2000,
        "pkg/c.py:h": half[1] + 2000,
    }
    fs = [Func(q.partition(":")[2], q.partition(":")[0], 1, s) for q, s in sets.items()]
    every = {m.key(): m for m in match.find_self(fs)}
    assert set(every) == {
        "tests/test_a.py:test_x -> tests/test_a.py:test_y",
        "pkg/a.py:f -> pkg/b.py:g",
        "pkg/c.py:h -> tests/test_b.py:test_z",
    }
    pair = str(every["tests/test_a.py:test_x -> tests/test_a.py:test_y"])
    assert pair.endswith("; make them one test with pytest.mark.parametrize")
    assert "parametrize" not in str(every["pkg/c.py:h -> tests/test_b.py:test_z"])
    marks = [p.startswith("tests/") for p in (f.path for f in fs)]
    strict = match.find_self(fs, tests=(marks, (0.6, 0.8, 40, 12)))
    assert keys(strict) == set(every) - {
        "tests/test_a.py:test_x -> tests/test_a.py:test_y"
    }
    loose = match.find_self(fs, copy=0.6, tests=(marks, (0.45, 0.7, 30, 12)))
    assert keys(loose) == {"tests/test_a.py:test_x -> tests/test_a.py:test_y"}


def test_test_thresholds_for_library_matches():
    r = np.arange
    lib = funcs([r(0, 60)], "lib")
    proj = [
        Func("test_q", "tests/test_q.py", 1, r(20, 80)),
        Func("q", "pkg/q.py", 1, r(20, 80)),
    ]
    assert len(match.find(proj, lib)) == 2
    found = match.find(proj, lib, tests=([True, False], (0.6, 0.8, 40)))
    assert [m.project.path for m in found] == ["pkg/q.py"]


LIBRARY = """
    from .codes import compile_pattern
    from .core import search

    def _window(image, start, end):
        return image

    def find_all(image, pattern, start=None, end=None):
        buf, lo, hi = _window(image, start, end)
        return search(buf, compile_pattern(pattern), lo, hi)
"""
PROJECT = """
    {imports}

    def binding(model, pattern, lo=None, hi=None):
        view, first, last = {window}(model, lo, hi)
        return {call}(view, {compiler}(pattern), first, last)
"""


def library_pair(project, **kw):
    """(find()'s matches, the two Funcs) of the project function PROJECT makes of
    `project` against the library's ``find_all``."""
    fill = {"window": "_window", "compiler": "compile_pattern", "imports": ""}
    p_tree = ast.parse(dedent(PROJECT.format(**{**fill, **project})))
    l_tree = ast.parse(dedent(LIBRARY))
    (p,) = extract.functions(p_tree, "app/mod.py", min_shingles=12)
    (lib,) = extract.functions(l_tree, "lib/lib/scan.py", "lib.scan", 12)
    return match.find([p], [lib], **kw), p, lib


def test_a_copy_calling_what_the_library_calls_scores_as_before():
    spellings = [
        {"call": "search", "imports": "from lib.scan import search"},
        {"call": "find", "imports": "from lib import search as find"},
        {"call": "search"},
        {"call": "_my_search", "imports": "from app.util import _my_search"},
    ]
    for project in spellings:
        (found,), p, lib = library_pair(project)
        assert found.score == 1.0 and found.kind == "copy"
        assert match.clashes(p, lib, {"lib"}) == 0


def test_the_same_shape_calling_another_known_function_shares_less():
    project = {"call": "Binding", "imports": "from lib.formats import Binding"}
    (found,), p, lib = library_pair(project)
    shared = len(np.intersect1d(p.shingles, lib.shingles))
    assert shared == len(p.shingles) == len(lib.shingles)
    assert match.clashes(p, lib, {"lib"}) == 4
    assert match.clashes(p, lib, {"other"}) == 0
    assert found.score == pytest.approx((shared - 4) / (shared + 4))
    assert not library_pair(project, copy=found.score + 0.01)[0]
    (same,), _, _ = library_pair({"call": "search"}, copy=found.score + 0.01)
    assert same.score == 1.0


def test_a_renaming_reexport_names_the_callee_it_stands_for():
    project = {"call": "lookup", "imports": "from lib import lookup"}
    (found,), p, lib = library_pair(project)
    assert found.score < 1.0
    renames = {"lib.lookup": "lib.scan.search"}
    assert match.identity("lib.lookup", renames) == "search"
    assert match.identity("a.b", {"a.b": "c.d", "c.d": "a.b"}) in ("b", "d")
    assert match.clashes(p, lib, {"lib"}, renames) == 0
    (kept,), _, _ = library_pair(project, renames=renames)
    assert kept.score == 1.0


def test_two_known_callees_in_one_shingle_must_both_agree():
    project = {
        "call": "search",
        "compiler": "parse",
        "imports": "from lib.scan import search; from lib.codes import parse",
    }
    _, p, lib = library_pair(project)
    assert match.clashes(p, lib, {"lib"}) > 0
    project["compiler"] = "local_parse"
    _, p, lib = library_pair(project)
    assert match.clashes(p, lib, {"lib"}) == 0


def test_the_self_join_does_not_look_at_known_callees():
    left = {"call": "Binding", "imports": "from lib.formats import Binding"}
    right = {"call": "search", "imports": "from lib.scan import search"}
    fill = {"window": "_window", "compiler": "compile_pattern"}
    files = {
        f"app/{n}.py": PROJECT.format(**{**fill, **one})
        for n, one in (("a", left), ("b", right))
    }
    (found,) = match.find_self(parsed(files))
    assert found.score == 1.0 and found.key() == "app/a.py:binding -> app/b.py:binding"


def test_a_test_pair_that_clashes_is_held_to_the_test_thresholds():
    project = {"call": "Binding", "imports": "from lib.formats import Binding"}
    _, p, lib = library_pair(project)
    shared = len(p.shingles)
    score = (shared - 4) / (shared + 4)
    marks = np.array([True])
    assert match.find([p], [lib], copy=0.99, tests=(marks, (score, 0.99, 99)))
    assert not match.find([p], [lib], copy=0.3, tests=(marks, (score + 0.01, 1, 99)))


def test_a_pair_the_callees_disqualify_still_makes_its_function_ambiguous():
    project = {"call": "Binding", "imports": "from lib.formats import Binding"}
    (found,), p, lib = library_pair(project)
    twin = Func("lib.other:same", "lib/lib/other.py", 1, p.shingles, True, free=7)
    cut = found.score + 0.01
    assert [m.library for m in match.find([p], [twin], copy=cut)] == [twin]
    assert not match.find([p], [lib, twin], copy=cut)
    (only,) = match.find([p], [lib, twin], copy=cut, ambiguous=True)
    assert only.library is twin and only.rivals == 2


def test_short_library_copy_requires_shared_content():
    project = funcs([np.arange(12)], "project")
    library = funcs([np.arange(4, 16)], "library")
    assert not match.find(project, library)
    (candidate,) = match.find(project, library, min_shared=8)
    assert candidate.score == 0.5
    assert match.find(project, funcs([np.arange(12)], "library"))
