"""Advise mode: ranked refactoring advice for loops (never a gate)."""

# pylint: disable=redefined-outer-name,duplicate-code
import ast
import sys
import textwrap

import pytest
from conftest import launch

from pysayme import Config, advise
from pysayme.cli import main

HEAD = "import math\nimport numpy as np\nimport requests\n"

HEAVY = """
    def analyze(path):
        total = 0
        for line in open(path):
            for tok in line.split():
                total += len(tok)
        return total
"""

CASES = {
    "PARALLEL": HEAVY
    + """
    def per_file(paths):
        out = []
        for p in paths:
            out.append(analyze(p))
        return out
    """,
    "CONCURRENT": """
    def fetch_all(urls):
        got = []
        for u in urls:
            got.append(requests.get(u).text)
        return got
    """,
    "JIT": """
    def iir(x: np.ndarray):
        out = []
        y = 0.0
        for v in x:
            y = 0.9 * y + v
            out.append(y)
        return out
    """,
    "MEMBERSHIP": """
    def dedupe(items):
        seen = []
        out = []
        for x in items:
            if x not in seen:
                seen.append(x)
                out.append(x)
        return out
    """,
    "PAIRWISE": """
    def closest(points):
        best = 1e9
        for i in range(len(points)):
            for j in range(len(points)):
                best = min(best, math.hypot(points[i][0] - points[j][0], points[i][1] - points[j][1]))
        return best
    """,
    "LIST_HEAD": """
    def drain(q):
        out = []
        for _ in range(1000):
            out.append(q.pop(0))
        return out
    """,
    "STRCAT": """
    def build(words):
        s = ""
        for w in words:
            s += w + ","
        return s
    """,
    "REPEATED": """
    def rescan(keys, table):
        out = []
        for k in keys:
            out.append(max(table) + k)
        return out
    """,
    "VECTORIZE": """
    def dot(x: np.ndarray, y: np.ndarray):
        acc = 0.0
        for i in range(len(x)):
            acc += x[i] * y[i]
        return acc
    """,
    "GIL_THREADS": """
    from concurrent.futures import ThreadPoolExecutor

    def crunch(n):
        total = 0
        for i in range(n):
            total += i * i % 7
        return total

    def run_all(ns):
        with ThreadPoolExecutor(4) as ex:
            return list(ex.map(crunch, ns))
    """,
    "NOGIL_MISSING": """
    from concurrent.futures import ThreadPoolExecutor
    from numba import njit

    @njit
    def crunch(n):
        total = 0
        for i in range(n):
            total += i * i % 7
        return total

    def run_all(ns):
        with ThreadPoolExecutor(4) as ex:
            return [ex.submit(crunch, n) for n in ns]
    """,
}

QUIET = {
    "shared_state": HEAVY
    + """
    class Acc:
        def go(self, files):
            for f in files:
                self.total += analyze(f)
    """,
    "small_literal": HEAVY
    + """
    def tiny():
        return [analyze(i) for i in range(5)]
    """,
    "cheap_body": """
    def f(items):
        out = []
        for v in items:
            out.append(v + 1)
        return out
    """,
    "early_exit": HEAVY
    + """
    def first(paths):
        for p in paths:
            if analyze(p):
                return p
    """,
    "set_membership": """
    def dedupe(items):
        seen = set()
        for x in items:
            if x not in seen:
                seen.add(x)
    """,
}


def run(source, **kw):
    cfg = Config(vectorize_min_trip=64)
    return advise.scan(HEAD + textwrap.dedent(source), "m.py", cfg, **kw)


@pytest.mark.parametrize("kind", CASES)
def test_each_kind_is_advised(kind):
    kinds = {a.kind for a in run(CASES[kind])}
    assert kind in kinds


@pytest.mark.parametrize("name", QUIET)
def test_safe_or_small_loops_stay_quiet(name):
    # `analyze` is the heavy callee fixture; only the loop around it is under test
    assert [a for a in run(QUIET[name]) if a.qualname != "analyze"] == []


def test_pairwise_replaces_the_jit_note_on_the_same_loop():
    found = run(CASES["PAIRWISE"])
    assert [a.kind for a in found] == ["PAIRWISE"]


def test_comprehension_variables_are_not_carried_state():
    src = """
        def f(items, table):
            out = []
            for it in items:
                out.append(sorted({e for e in table[it] if e > 0}))
                out.append(sum(analyze(e) for e in table[it]))
            return out
        """
    found = run(src + HEAVY)
    assert not [a for a in found if a.kind in ("SERIAL", "JIT")]


def test_serial_names_the_carried_variable():
    src = """
        def chain(paths):
            state = 0
            for p in paths:
                state = analyze(p) + state * 2
            return state
        """
    found = run(HEAVY + src, serial_cost=1000)
    serial = [a for a in found if a.kind == "SERIAL"]
    assert serial and "carried: state" in serial[0].why


def test_insert_at_the_head_is_list_head():
    src = """
        def prepend(items):
            out = []
            for x in items:
                out.insert(0, x)
                out.insert(1, x)
            return out
        """
    found = run(src)
    heads = [a for a in found if a.kind == "LIST_HEAD"]
    assert [a.why.split("`")[1] for a in heads] == ["out.insert(0 ...)"]


def test_a_name_read_before_its_augmented_assignment_is_carried():
    loop = ast.parse("for p in paths:\n    y = acc * 2\n    acc += p\n").body[0]
    flow = advise._flow(loop, {"p"})  # pylint: disable=protected-access
    assert flow.carried() == ["acc"]


def test_flow_reads_comprehensions_in_the_order_they_run_and_names_shared_stores():
    loop = ast.parse(
        "for p in paths:\n"
        "    out[p] = [e * k for e in table[p] if e]\n"
        "    best = {e: n for e in seen}\n"
        "    self.total = len(best)\n"
        "    cache[0] = p\n"
        "    k = p\n"
    ).body[0]
    flow = advise._flow(loop, {"p"})  # pylint: disable=protected-access
    assert flow.carried() == ["k"]  # read by the first comprehension, written after
    assert flow.first["e"] == "store" and flow.first["best"] == "store"
    assert flow.shared == ["self.total", "cache[0]"] and not flow.early


GIL = ("GIL_THREADS", "NOGIL_MISSING")

CRUNCH = """
    def crunch(n):
        total = 0
        for i in range(n):
            total += i * i % 7
        return total
"""


def gil(source, **kw):
    """The GIL advice on `source` as (kind, line of the submission, why)."""
    ast.parse(HEAD + textwrap.dedent(source))  # a fixture typo must not pass as quiet
    return [(a.kind, a.line, a.why) for a in run(source, **kw) if a.kind in GIL]


@pytest.mark.parametrize(
    "submit",
    [
        "from multiprocessing.pool import ThreadPool\n"
        "def go(ns):\n    return ThreadPool(4).map(crunch, ns)\n",
        "import multiprocessing.dummy as mpd\n"
        "def go(ns):\n    pool = mpd.Pool(4)\n    return pool.imap_unordered(crunch, ns)\n",
        "import threading\n"
        "def go(ns):\n    return [threading.Thread(target=crunch, args=(n,)) for n in ns]\n",
        "from joblib import Parallel, delayed\n"
        "def go(ns):\n"
        "    return Parallel(n_jobs=4, prefer='threads')(delayed(crunch)(n) for n in ns)\n",
        "import joblib\n"
        "def go(ns):\n    par = joblib.Parallel(backend='threading')\n"
        "    return par(joblib.delayed(crunch)(n) for n in ns)\n",
        "import functools\nfrom concurrent.futures import ThreadPoolExecutor\n"
        "def go(ns):\n    ex = ThreadPoolExecutor()\n"
        "    return [ex.submit(functools.partial(crunch, n)) for n in ns]\n",
    ],
    ids=["ThreadPool", "dummy", "Thread", "joblib_prefer", "joblib_backend", "partial"],
)
def test_threads_over_a_python_loop_are_gil_bound(submit):
    found = gil(textwrap.dedent(CRUNCH) + submit)
    assert len(found) == 1
    kind, line, why = found[0]
    assert kind == "GIL_THREADS" and "`crunch`" in why
    # the advice sits on the submission, after crunch's six lines and the imports
    assert line > 9 and "line " in why
    pool_line = int(why.split("(line ", 1)[1].split(")")[0])
    assert pool_line <= line


def test_gil_threads_names_the_function_the_pool_and_the_task_count():
    [(kind, line, why)] = gil(CASES["GIL_THREADS"])
    assert kind == "GIL_THREADS"
    assert why.startswith(
        "`crunch` submitted to ThreadPoolExecutor (line 14), ~100 tasks"
    )
    assert line == 15


def test_threads_follow_the_module_functions_a_lambda_calls():
    src = """
    from concurrent.futures import ThreadPoolExecutor

    def go(ns):
        with ThreadPoolExecutor() as ex:
            return list(ex.map(lambda n: crunch(n) + crunch(n + 1), ns))
    """
    assert [k for k, _, _ in gil(CRUNCH + src)] == ["GIL_THREADS"]


def test_a_local_def_is_resolved_before_a_module_one():
    src = """
    from concurrent.futures import ThreadPoolExecutor

    def work(path):
        return open(path).read()

    def go(ns):
        @log_calls
        def work(n):
            return sum(i * i for i in range(n)) + sum(i for i in range(n))
        with ThreadPoolExecutor() as ex:
            return list(ex.map(work, ns))
    """
    assert [k for k, _, _ in gil(src)] == ["GIL_THREADS"]


METHODS = """
    from concurrent.futures import ThreadPoolExecutor

    class Jobs:
        def step(self, n):
            total = 0
            for i in range(n):
                total += i * i % 7
            return total

        def lane(self, n):
            return [self.step(k) for k in range(n)]

        def go(self, ns):
            with ThreadPoolExecutor() as self.pool:
                return list(self.pool.map(self.lane, ns))
"""


def test_methods_of_self_are_followed():
    [(kind, _, why)] = gil(METHODS)
    assert kind == "GIL_THREADS" and why.startswith(
        "`lane` submitted to ThreadPoolExecutor"
    )
    # a method that waits on a pipe makes its callers release the GIL
    assert (
        gil(METHODS.replace("total = 0", "self.conn.send(n)\n            total = 0"))
        == []
    )


GIL_QUIET = {
    "io": """
    from concurrent.futures import ThreadPoolExecutor

    def fetch(u):
        pages = []
        for _ in range(3):
            pages.append(requests.get(u).text)
        return pages

    def go(urls):
        with ThreadPoolExecutor() as ex:
            return list(ex.map(fetch, urls))
    """,
    "io_in_callee": HEAVY
    + """
    from concurrent.futures import ThreadPoolExecutor

    def count(paths):
        return [analyze(p) for p in paths]

    def go(groups):
        with ThreadPoolExecutor() as ex:
            return list(ex.map(count, groups))
    """,
    "numpy": """
    from concurrent.futures import ThreadPoolExecutor

    def norms(blocks):
        return [np.linalg.norm(b) for b in blocks]

    def go(groups):
        with ThreadPoolExecutor() as ex:
            return list(ex.map(norms, groups))
    """,
    "hashing": """
    import hashlib
    from concurrent.futures import ThreadPoolExecutor

    def digest(chunks):
        return [hashlib.sha256(c).hexdigest() for c in chunks]

    def go(groups):
        with ThreadPoolExecutor() as ex:
            return list(ex.map(digest, groups))
    """,
    "process_pool": CRUNCH
    + """
    from concurrent.futures import ProcessPoolExecutor

    def go(ns):
        with ProcessPoolExecutor() as ex:
            return list(ex.map(crunch, ns))
    """,
    "joblib_processes": CRUNCH
    + """
    from joblib import Parallel, delayed

    def go(ns):
        return Parallel(n_jobs=4)(delayed(crunch)(n) for n in ns)
    """,
    "nogil": """
    from concurrent.futures import ThreadPoolExecutor
    import numba

    @numba.njit(nogil=True)
    def crunch(n):
        total = 0
        for i in range(n):
            total += i
        return total

    def go(ns):
        with ThreadPoolExecutor() as ex:
            return list(ex.map(crunch, ns))
    """,
    "calls_nogil": """
    from concurrent.futures import ThreadPoolExecutor
    from numba import njit

    @njit(nogil=True)
    def kernel(n):
        return n * 2

    def crunch(ns):
        return [kernel(n) for n in ns]

    def go(groups):
        with ThreadPoolExecutor() as ex:
            return list(ex.map(crunch, groups))
    """,
    "no_loop": """
    from concurrent.futures import ThreadPoolExecutor

    def scale(n):
        return n * 2 + 1

    def go(ns):
        with ThreadPoolExecutor() as ex:
            return list(ex.map(scale, ns))
    """,
    "unresolved": """
    from concurrent.futures import ThreadPoolExecutor
    from somewhere import crunch

    def go(ns):
        with ThreadPoolExecutor() as ex:
            return list(ex.map(crunch, ns))
    """,
    "not_a_pool": CRUNCH
    + """
    def go(ns, ex):
        return list(ex.map(crunch, ns)) + [threading_like(target=crunch)]
    """,
}


@pytest.mark.parametrize("name", GIL_QUIET)
def test_threads_that_release_the_gil_or_are_not_threads_stay_quiet(name):
    assert gil(GIL_QUIET[name]) == []


#: The edit to each `GIL_QUIET` case that makes it GIL-bound: (old, new, kind).
NEAR_MISS = {
    "io": ("requests.get(u).text", "u * 2", "GIL_THREADS"),
    "io_in_callee": ("open(path)", "path.split()", "GIL_THREADS"),
    "numpy": ("np.linalg.norm(b)", "abs(b)", "GIL_THREADS"),
    "hashing": ("hashlib.sha256(c).hexdigest()", "c * 2", "GIL_THREADS"),
    "process_pool": ("ProcessPoolExecutor", "ThreadPoolExecutor", "GIL_THREADS"),
    "joblib_processes": ("n_jobs=4", "n_jobs=4, prefer='threads'", "GIL_THREADS"),
    "nogil": ("nogil=True", "", "NOGIL_MISSING"),
    "calls_nogil": ("nogil=True", "", "GIL_THREADS"),
    "no_loop": (
        "n * 2 + 1",
        "sum(range(n)) + sum(i * i for i in range(n))",
        "GIL_THREADS",
    ),
    "unresolved": (
        "from somewhere import crunch",
        "def crunch(n):\n        return sum(i * i for i in range(n)) + sum(range(n))",
        "GIL_THREADS",
    ),
}


@pytest.mark.parametrize("name", NEAR_MISS)
def test_the_quiet_cases_fire_once_they_hold_the_gil(name):
    old, new, kind = NEAR_MISS[name]
    assert old in GIL_QUIET[name]
    assert [k for k, _, _ in gil(GIL_QUIET[name].replace(old, new))] == [kind]


def test_object_mode_numba_holds_the_gil():
    src = """
    from concurrent.futures import ThreadPoolExecutor
    from numba import jit

    @jit(forceobj=True)
    def crunch(n):
        return sum(i * i for i in range(n)) + sum(range(n))

    def go(ns):
        with ThreadPoolExecutor() as ex:
            return list(ex.map(crunch, ns))
    """
    assert [k for k, _, _ in gil(src)] == ["GIL_THREADS"]


def test_threads_over_io_keep_the_concurrent_advice():
    src = """
    from concurrent.futures import ThreadPoolExecutor

    def fetch_all(urls):
        got = []
        for u in urls:
            got.append(requests.get(u).text)
        return got

    def go(groups):
        with ThreadPoolExecutor() as ex:
            return list(ex.map(fetch_all, groups))
    """
    kinds = [a.kind for a in run(src)]
    assert kinds == ["CONCURRENT"]


def test_nogil_missing_only_for_nopython_numba():
    src = CASES["NOGIL_MISSING"].replace("@njit", "@numba.jit(nopython=True)")
    src = "    import numba\n" + src
    assert [k for k, _, _ in gil(src)] == ["NOGIL_MISSING"]
    [(_, line, why)] = gil(CASES["NOGIL_MISSING"])
    assert "`crunch`" in why and "nogil=True" in why and line == 17


def test_gil_kinds_score_on_cumulative_time():
    assert {"GIL_THREADS", "NOGIL_MISSING"} <= advise.CUMULATIVE_KINDS
    src = CASES["GIL_THREADS"].replace("def run_all", "def f")
    [found] = [
        a for a in run(src, profile=_profile_at(13, 10.0, 0.01)) if a.kind in GIL
    ]
    assert "cumulative" in found.why and "10s" in found.why


def test_libs_hint_and_ranking():
    found = run(CASES["PARALLEL"], libs=["joblib"])
    top = max(found, key=lambda a: a.score)
    assert "joblib" in top.why
    cost = {a.kind: a.score for a in run(CASES["PAIRWISE"]) + run(CASES["STRCAT"])}
    assert cost["PAIRWISE"] > cost["STRCAT"]


def _profile_at(line, total, own):
    """A Profile, built without a file, of the one function `f` (m.py, `def` on
    `line`) with the given times."""
    prof = advise.Profile.__new__(advise.Profile)
    prof.rows = [("m.py", line, "f", total, own, 4)]
    return prof


def _profile(total, own):
    """`_profile_at` the `def` on line 5."""
    return _profile_at(5, total, own)


def test_profile_scores_overhead_kinds_on_own_time_and_parallel_on_cumulative():
    src = """
    def f(x: np.ndarray, paths):
        out = []
        y = 0.0
        for v in x:
            y = 0.9 * y + v
            out.append(y)
        for p in paths:
            out.append(analyze(p))
        return out
    """
    src += HEAVY
    # nearly all of f's time is in a callee: parallel gains it, a JIT does not
    found = {a.kind: a for a in run(src, profile=_profile(10.0, 0.01))}
    assert found["PARALLEL"].score > found["JIT"].score + 10
    assert "cumulative" in found["PARALLEL"].why and "10s" in found["PARALLEL"].why
    assert "own (callees excluded)" in found["JIT"].why and "0.01s" in found["JIT"].why
    # the same function with its time in its own bytecode ranks the JIT with the parallel loop
    own = {a.kind: a for a in run(src, profile=_profile(10.0, 10.0))}
    assert own["JIT"].score > found["JIT"].score + 10


@pytest.fixture
def project(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pysayme]\nroots = ["src"]\ndists = ["numpy"]\n'
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text(
        HEAD + textwrap.dedent(CASES["PAIRWISE"] + CASES["STRCAT"])
    )
    return tmp_path


def test_advise_ranks_and_filters(project):
    cfg_path = project / "pyproject.toml"
    from pysayme import load_config, sources  # pylint: disable=import-outside-toplevel

    cfg = load_config(cfg_path)
    files = sources.project_files(cfg.roots, cfg.base, cfg.exclude)
    got = advise.advise(files, cfg, top=0, min_score=0)
    assert [a.kind for a in got][:1] == ["PAIRWISE"]
    only = advise.advise(files, cfg, top=0, min_score=0, kinds=("STRCAT",))
    assert [a.kind for a in only] == ["STRCAT"]
    assert len(advise.advise(files, cfg, top=1, min_score=0)) == 1


def test_cli_advise_never_fails(project, capsys):
    cfg = str(project / "pyproject.toml")
    assert main(["advise", "--config", cfg, "--min-score", "0"]) == 0
    out, err = capsys.readouterr()
    assert "static estimates" in err and "--profile" in err
    assert "  1." in out and "PAIRWISE" in out
    assert main(["advise", "--config", cfg, "--kind", "PARALLEL"]) == 0
    assert "nothing worth refactoring" in capsys.readouterr().out


def test_cli_kind_selects_the_gil_advice(tmp_path, capsys):
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pysayme]\nroots = ["src"]\ndists = ["numpy"]\n'
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text(
        HEAD + textwrap.dedent(CASES["GIL_THREADS"] + CASES["STRCAT"])
    )
    cfg = str(tmp_path / "pyproject.toml")
    assert main(["advise", "--config", cfg, "--min-score", "0"]) == 0
    both = capsys.readouterr().out
    assert "GIL_THREADS" in both and "STRCAT" in both
    assert (
        main(["advise", "--config", cfg, "--min-score", "0", "--kind", "GIL_THREADS"])
        == 0
    )
    only = capsys.readouterr().out
    assert "GIL_THREADS" in only and "STRCAT" not in only and "  2." not in only


_HOT_SOURCE = """
    def analyze(path):
        total = 0
        for line in open(path):
            for tok in line.split():
                total += len(tok)
        return total

    def hot(paths):
        out = []
        for p in paths:
            out.append(analyze(p))
        return out

    def cold(paths):
        out = []
        for p in paths:
            out.append(analyze(p))
        return out
    """
HOT = "import numpy as np\n" + textwrap.dedent(_HOT_SOURCE)


@pytest.fixture
def profiled(tmp_path):
    """A project whose `hot` ran under cProfile and whose `cold` did not."""
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pysayme]\nroots = ["src"]\ndists = ["numpy"]\n'
    )
    (tmp_path / "src").mkdir()
    module = tmp_path / "src" / "work.py"
    module.write_text(HOT)
    data = tmp_path / "data.txt"
    data.write_text("a b c\n" * 50)
    launch(
        [
            sys.executable,
            "-c",
            "import cProfile, sys, work; cProfile.run('work.hot([sys.argv[1]] * 80)', sys.argv[2])",
            data,
            tmp_path / "out.prof",
        ],
        cwd=module.parent,
        check=True,
    )
    return tmp_path


def test_profile_ranks_by_measured_time_and_drops_what_never_ran(profiled):
    from pysayme import load_config, sources  # pylint: disable=import-outside-toplevel

    cfg = load_config(profiled / "pyproject.toml")
    files = sources.project_files(cfg.roots, cfg.base, cfg.exclude)
    prof = advise.Profile(profiled / "out.prof")
    got = advise.advise(files, cfg, top=0, min_score=0, profile=prof)
    assert {a.qualname for a in got} == {"hot"}
    assert any("measured 80 iterations per call" in a.why for a in got)
    both = advise.advise(
        files, cfg, top=0, min_score=0, profile=prof, keep_unprofiled=True
    )
    assert {a.qualname for a in both} == {"hot", "cold"}
    cold = next(a for a in both if a.qualname == "cold")
    assert "not seen running" in cold.why
    assert cold.score < min(a.score for a in both if a.qualname != "cold")


def test_cli_profile(profiled, capsys):
    cfg = str(profiled / "pyproject.toml")
    assert (
        main(
            [
                "advise",
                "--config",
                cfg,
                "--min-score",
                "0",
                "--profile",
                str(profiled / "out.prof"),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "measured" in out and "cold" not in out
    assert (
        main(["advise", "--config", cfg, "--profile", str(profiled / "missing.prof")])
        == 2
    )
    assert "cannot read profile" in capsys.readouterr().err


def test_cli_profile_external_checkout(profiled, capsys):
    checkout = profiled / "tool"
    checkout.mkdir()
    args = [
        "advise",
        "--config",
        str(checkout / "pyproject.toml"),
        "--min-score",
        "0",
        "--profile",
        str(profiled / "out.prof"),
        str(profiled / "src"),
    ]
    assert main(args) == 0
    out, err = capsys.readouterr()
    assert "measured function times" in err and "estimated loop shares" in err
    assert "../src/work.py" in out and "hot" in out and "cold" not in out


@pytest.mark.parametrize(
    "expr, expected",
    [
        ("sum(v in seen for v in items)", True),
        ("any(v not in seen for v in items)", True),
        ("[v for v in items if v in seen]", True),
        ("sum(v in seen for v in range(2))", False),
        ("any(0 in seen for seen in items)", False),
        ("any(v for v in choose(0 in seen))", False),
        ("any(v in keys for v in items)", False),
    ],
)
def test_comprehension_membership(expr, expected):
    findings = run(f"def f(items, keys: set, seen: list):\n    return {expr}")
    assert [a.kind for a in findings if a.kind == "MEMBERSHIP"] == [
        "MEMBERSHIP"
    ] * expected


@pytest.mark.parametrize(
    "setup",
    [
        "self.ids = list(ids)",
        "self.ids = sorted(ids)",
        "self.ids = [x for x in ids]",
        "self.ids: list[int] = ids",
        "self.ids = ids",
    ],
)
def test_generator_membership_in_instance_list(setup):
    source = f"""
    class Index:
        def count(self, queries):
            return sum(1 for q in queries if q in self.ids)

        def __init__(self, ids: list[int]):
            {setup}
    """
    (finding,) = run(source)
    assert finding.kind == "MEMBERSHIP" and finding.qualname == "Index.count"
    assert finding.source == "q in self.ids"
    assert "scans list `self.ids`" in finding.why


def test_field_membership_is_local_to_class_and_receiver():
    source = """
    class Linear:
        ids: list[int]

        def count(self, queries):
            return sum(q not in self.ids for q in queries)

        def shadow(self, objects):
            return sum(1 in self.ids for self in objects)

        def other(self, obj, queries):
            return sum(q in obj.ids for q in queries)

    class Hashed:
        def __init__(self, ids):
            self.ids = set(ids)

        def count(self, queries):
            return sum(q in self.ids for q in queries)
    """
    assert [a.qualname for a in run(source)] == ["Linear.count"]


@pytest.mark.parametrize(
    "setup",
    [
        "self.ids = set(ids)",
        "self.ids = {}",
        "self.ids = ids",
        "self.ids = []\n            self.ids = set(ids)",
    ],
)
def test_non_list_and_unknown_attribute_membership_stays_quiet(setup):
    source = f"""
    class Index:
        def __init__(self, ids):
            {setup}

        def count(self, queries):
            return sum(1 for q in queries if q in self.ids)
    """
    assert not run(source)


def test_membership_uses_class_local_allocation_without_module_scope():
    source = """
class Linear:
    values = list(range(100))
    ids = values

    def count(self, queries):
        return sum(1 for q in queries if q in self.ids)
"""
    tree = ast.parse(source)
    cfg = Config()
    methods = list(advise.vectorize.scopes(tree, cfg))[1:]
    (finding,) = advise.trace_loops(tree, "m.py", cfg, methods, None)
    assert finding.kind == "MEMBERSHIP"


@pytest.mark.parametrize("imports", ["", HEAD])
def test_vectorize_counts_untyped_inputs_without_gating(tmp_path, capsys, imports):
    (tmp_path / "pyproject.toml").write_text('[tool.pysayme]\nroots = ["."]\n')
    (tmp_path / "work.py").write_text(
        imports + "def work(x, y, z: list):\n"
        "    for value in x: print(value)\n"
        "    for i in range(len(y)): print(y[i])\n"
        "    for i, value in enumerate(x): print(value)\n"
        "    for pair in zip(x, y): print(pair)\n"
        "    for item in x[1:]: print(item)\n"
        "    for v in z: print(v)\n"
        "    for j in range(100): print(j)\n"
    )
    assert main(["vectorize", "--config", str(tmp_path / "pyproject.toml")]) == 0
    assert "skipped 5" in capsys.readouterr().out


def test_growth_rewrite_takes_precedence_over_counter_jit():
    source = """
    def grow(n):
        values = np.zeros(0)
        count = 0
        for i in range(n):
            values = np.append(values, i)
            count += i
        return values, count
    """
    (item,) = run(source)
    assert item.kind == "VECTORIZE"
    assert "GROW" in item.why and "concatenate" in item.action


@pytest.mark.parametrize("expr", ["x in seen", "seen.count(x)"])
def test_membership_weights_known_literal_size(expr):
    source = f"""
    def find(keys, seen: list):
        INITIAL
        for x in keys:
            {expr}
    """
    (unknown,) = run(source.replace("INITIAL", "pass"))
    (small,) = run(source.replace("INITIAL", "seen = [1, 2, 3]"))
    (large,) = run(source.replace("INITIAL", f"seen = {list(range(50))}"))
    assert unknown.score < small.score < 10 < large.score
    assert "unknown length" in unknown.why and "initial length 3" in small.why


def test_static_priority_and_per_kind_limit(tmp_path):
    paths = ["p/tests/helpers.py", "q/scripts/load_test_runner.py", "src/app.py"]
    files = []
    for i, rel in enumerate(paths):
        path = tmp_path / rel
        path.parent.mkdir(parents=True)
        path.write_text(
            HEAD + textwrap.dedent(CASES["PAIRWISE"] if i < 2 else CASES["STRCAT"])
        )
        files.append((path, rel, ""))
    cfg = Config(vectorize_exclude=[])
    items = advise.advise(files, cfg, top=0, min_score=0)
    assert [item.kind for item in items] == ["STRCAT", "PAIRWISE", "PAIRWISE"]
    assert items[0].score < items[1].score
    limited = advise.advise(files, cfg, top=0, min_score=0, per_kind=1)
    assert limited == items[:2]


def test_cli_static_kind_cap_and_override(project, capsys):
    for index in range(4):
        path = project / "src" / f"more{index}.py"
        path.write_text(HEAD + textwrap.dedent(CASES["PAIRWISE"]))
    args = ["advise", "--config", str(project / "pyproject.toml"), "--top", "4"]
    assert main(args) == 0
    report = capsys.readouterr().out
    assert report.count("PAIRWISE") == 2 and "STRCAT" in report
    for option in (["--per-kind", "0"], ["--kind", "PAIRWISE"]):
        assert main(args + option) == 0
        assert capsys.readouterr().out.count("PAIRWISE") == 4
    assert main(args + ["--per-kind", "-1"]) == 2
