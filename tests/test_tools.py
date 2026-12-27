"""The debugging tools: worker-pool traces, report comparison, pair explanation."""

import ast
import json
import sys
import tomllib
from pathlib import Path

import pytest

from conftest import UNRELATED, launch, write_tree
from pysayme import extract, probe, runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

# pylint: disable=wrong-import-position,wrong-import-order,import-error
import check_links
import compare_reports
import compare_traces
import corpus_pair
import corpus_scores
import coverage_floor
import explain_behaviour
import explain_pair
import gate_history
import import_cost
import replay_child
import stress_tests
import trace_figure
import trace_workers
import vectorize_forms


@pytest.fixture(name="traced")
def fixture_traced(tmp_path, monkeypatch):
    root = write_tree(
        tmp_path / "mods",
        {
            "tmods/__init__.py": "",
            "tmods/good.py": "def double(x):\n    return 2 * x\n",
        },
    )
    for name in ("_attempt", "map"):
        monkeypatch.setattr(runtime.Workers, name, getattr(runtime.Workers, name))
    trace_workers.install()
    tasks = [
        ((str(root), "tmods.good", "double"), ((),), (("int",),), 0),
        ((str(root), "tmods.missing", "nothing"), ((),), (("int",),), 0),
    ]
    paths = []
    for run in range(2):
        path = tmp_path / f"run{run}.jsonl"
        with open(path, "w", encoding="utf-8") as out:
            monkeypatch.setitem(trace_workers.STATE, "out", out)
            with runtime.Workers(probe.run, 1) as pool:
                pool.map(tasks, 30, desc="project behaviour", progress=False)
        paths.append(path)
    return paths


def test_trace_records_attempts_and_results(traced):
    rows = trace_figure.load(traced[0])
    tries = [r for r in rows if "attempt" in r]
    assert [r["why"] for r in tries] == ["ok", "none", "none"]
    assert tries[1]["pid"] != tries[2]["pid"]
    assert tries[0]["task"] == "tmods.good:double|0" and tries[0]["peak"] > 0
    res = compare_traces.results(traced[0])
    assert res[("project behaviour", "tmods.missing:nothing|0")] is None
    assert res[("project behaviour", "tmods.good:double|0")] is not None
    assert trace_workers.task_name("numpy") == "numpy"
    assert trace_workers.task_name((1,)).startswith("(1,)")


def test_compare_traces(traced, capsys):
    assert compare_traces.main([str(p) for p in traced]) == 0
    assert "{}" in capsys.readouterr().out
    one, two = (compare_traces.results(p) for p in traced)
    two[("verify", "x")] = "a"
    assert compare_traces.differing([one, two]) == [("verify", "x", [None, "a"])]


def test_replay_child(traced):
    rows = trace_figure.load(traced[0])
    first = next(r["pid"] for r in rows if "attempt" in r)
    tool = Path(replay_child.__file__)
    got = launch(
        [sys.executable, str(tool), str(traced[0]), str(first)],
        check=True,
    )
    out = got.stdout.splitlines()
    assert out[0] == "tmods.good:double|0\tok"
    assert out[1].startswith("tmods.missing:nothing|0\traised ModuleNotFoundError")
    assert replay_child.child_tasks(traced[0], -1) == []


def test_trace_figure(traced, tmp_path):
    rows = trace_figure.load(traced[0])
    pid = next(r["pid"] for r in rows if "attempt" in r)
    out = tmp_path / "fig.png"
    args = [str(traced[0]), "project behaviour", str(1 << 30), str(out)]
    assert trace_figure.main(args + [str(pid)]) == 0
    assert out.stat().st_size > 0
    assert trace_figure.main(args) == 0


def test_compare_reports(project, capsys):
    (project / "proj" / "other.py").write_text(UNRELATED.replace("unrelated(", "o("))
    src = Path(__file__).resolve().parents[1] / "src"
    got = compare_reports.report(src, project)
    assert "proj/mod.py:unrelated -> proj/other.py:o" in got["found"]
    assert got["dists"] == ["fakelib"] and got["allow"] == []
    assert got["narrowings"] == [] and got["unchecked"] == []
    old = {"found": {"a": "", "b": ""}, "allow": ["a", "x"], "dists": ["d", "e"]}
    new = {"found": {"b": "", "c": ""}, "allow": ["a", "x"], "dists": ["e"]}
    new["unchecked"] = ["scripts/ (2 files)"]
    assert compare_reports.compare(old, new) == {
        "dropped": ["a"],
        "added": ["c"],
        "stale before": ["x"],
        "stale now": ["a", "x"],
        "dists dropped": ["d"],
        "narrowings without a reason": [],
        "unchecked": ["scripts/ (2 files)"],
    }
    both = project / "both.json"
    args = [str(src), str(src), str(project), "--json", str(both)]
    assert compare_reports.main(args) == 0
    assert "dropped (0):" in capsys.readouterr().out
    assert json.loads(both.read_text(encoding="utf-8")) == {"old": got, "new": got}


def test_explain_pair(tmp_path, capsys):
    body = "    return _fmt(x, width=80, sep=' | ', pad='.', head=True, tail=K)\n"
    write_tree(
        tmp_path,
        {
            "a.py": "def f(x):\n" + body + "def _fmt(x, **kw):\n    return x\n",
            "b.py": "def g(x):\n" + body.replace("K", "f(x)"),
        },
    )
    out = explain_pair.explain(tmp_path, "a.py:f -> b.py:g")
    assert out[0].startswith("sizes ") and out[2] == "g calls f: True"
    assert out[3].startswith("cut ['_fmt']: ")
    assert out[4].startswith("shared callee _fmt (project: True) sites 1 1")
    assert explain_pair.main(["a.py:f -> b.py:g", "--base", str(tmp_path)]) == 0
    assert "f calls g: False" in capsys.readouterr().out


def test_explain_pair_against_a_library(tmp_path, capsys):
    body = "    out, lo, hi = _window(x, a, b)\n    return CALL(out, lo, hi, a)\n"
    write_tree(
        tmp_path,
        {
            "app/a.py": "from lib.formats import Binding\n\ndef f(x, a, b):\n"
            + body.replace("CALL", "Binding"),
            "site/lib/__init__.py": "",
            "site/lib/scan.py": "from .core import search\n\ndef _window(): ...\n\n"
            "def g(x, a, b):\n" + body.replace("CALL", "search"),
        },
    )
    key, site = "app/a.py:f -> lib.scan:g", str(tmp_path / "site")
    out = explain_pair.explain_library(tmp_path, key, site)
    assert out[0].endswith("jaccard 1.00 containment of right 1.00")
    named = "both name a callee in one shingle: ['lib.formats.Binding'] / "
    assert out[1] == named + "['lib.core.search']"
    assert out[-1] == "clashing 2: shared 10 jaccard 0.71 containment of right 0.83"
    args = [key, "--base", str(tmp_path), "--library", site]
    assert explain_pair.main(args) == 0
    assert capsys.readouterr().out.splitlines() == out


def test_corpus_scores(tmp_path, capsys):
    body = "    out, lo, hi = _window(x, a, b)\n    return CALL(out, lo, hi, a)\n"
    lib = "def _window(): ...\n\ndef g(x, a, b):\n" + body.replace("CALL", "search")
    pair = '[[pair]]\nproject = "app"\nleft = "a.py:{0}"\nright = "lib.scan:g"\n'
    write_tree(
        tmp_path,
        {
            "pairs.toml": pair.format("f")
            + 'library = "lib"\ncopy = false\n'
            + pair.format("h")
            + 'library = "lib"\ncopy = true\n'
            + pair.format("f").replace("lib.scan:g", "a.py:h")
            + "copy = true\n",
            "app/a.py.txt": "from lib.formats import Binding\n\ndef f(x, a, b):\n"
            + body.replace("CALL", "Binding")
            + "\ndef h(x, a, b):\n"
            + body.replace("CALL", "mine"),
            "lib/src/lib/scan.py.txt": "from .core import search\n\n" + lib,
        },
    )
    assert corpus_scores.main([str(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines()[2:] == [
        "| app | `f` -> `lib.scan:g` | not a copy | 2 / 5 | 1.00 | 0.71 |",
        "| app | `h` -> `lib.scan:g` | copy | 0 / 5 | 1.00 | 1.00 |",
    ]


def test_explain_behaviour(tmp_path, capsys):
    write_tree(
        tmp_path,
        {"fmt.py": "def text(x):\n    return str(x)\n\n\ndef n(k: int):\n    pass\n"},
    )
    mine, theirs, tuples = explain_behaviour.targets(
        tmp_path, "fmt.py:text -> numpy:array2string"
    )
    assert mine(3) == "3" and theirs.__name__ == "array2string"
    assert tuples == [("f8[]",), ("int",)]
    out = explain_behaviour.explain(mine, theirs, ("f8[]",), [0, probe.SHAPES])
    assert len(out) == probe.N_PROBES + probe.n_probes(probe.SHAPES)
    assert out[0].startswith("probe 0 = in [array(")
    assert out[probe.N_PROBES + probe.KINDLY].startswith(
        f"shape {probe.KINDLY} X in [None]"
    )
    key = "fmt.py:text -> numpy:array2string"
    assert explain_behaviour.main([key, "--base", str(tmp_path), "--set", "1"]) == 0
    got = capsys.readouterr().out
    assert "kinds ('int',)" in got and "verify 3 X" in got
    assert explain_behaviour.main([key, "--base", str(tmp_path), "--kinds", "int"]) == 0


def test_check_links_anchors(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "README.md").write_text(
        "# Sub\n\n## A, b (`c = d`)\n## A, b (`c = d`)\n"
    )
    doc = tmp_path / "doc.md"
    doc.write_text(
        "# Top\n"
        "[ok](sub/README.md#a-b-c--d) [dup](sub/#a-b-c--d-1) [self](#top)\n"
        "[web](https://example.com/x.md) [file](sub/README.md)\n"
        "```\n[fenced](missing.md)\n```\n"
    )
    assert not check_links.broken(doc)
    assert check_links.main([str(tmp_path)]) == 0


def test_check_links_broken(tmp_path, capsys):
    doc = tmp_path / "doc.md"
    doc.write_text("# Top\n[gone](missing.md)\n[anchor](#nowhere)\n")
    assert check_links.broken(doc) == [(2, "missing.md"), (3, "#nowhere")]
    assert check_links.main([str(doc)]) == 1
    assert "doc.md:2: missing.md" in capsys.readouterr().out


def test_repository_docs_links():
    root = Path(__file__).resolve().parents[1]
    files = check_links.markdown([root / "README.md", root / "docs"])
    assert {str(f): check_links.broken(f) for f in files if check_links.broken(f)} == {}


def test_stress_counts_the_failed_runs_beside_busy_processes(tmp_path, capsys):
    write_tree(
        tmp_path,
        {"test_one.py": "def test_one():\n    assert True\n"},
    )
    args = ["-q", "-p", "no:cacheprovider", "-o", "addopts=", str(tmp_path)]
    assert stress_tests.main(["--runs", "2", "--load", "1", "--", *args]) == 0
    assert "runs failed: 0/2" in capsys.readouterr().out
    bad = [*args[:-1], str(tmp_path / "missing.py")]
    assert stress_tests.main(["--runs", "1", "--", *bad]) == 1
    assert "runs failed: 1/1" in capsys.readouterr().out
    write_tree(
        tmp_path,
        {"slow/test_slow.py": "import time\n\ndef test_slow():\n    time.sleep(60)\n"},
    )
    ok, tail = stress_tests.run_once([*args[:-1], str(tmp_path / "slow")], 0.5)
    assert not ok and tail.startswith("timed out")


def _coverage_report(tmp_path, percents):
    path = tmp_path / "coverage.json"
    files = {
        name: {"summary": {"percent_covered": percent}}
        for name, percent in percents.items()
    }
    path.write_text(json.dumps({"files": files, "totals": {"percent_covered": 95.0}}))
    return str(path)


def test_coverage_floor_holds_each_module_to_the_floor(tmp_path, capsys):
    report = _coverage_report(
        tmp_path,
        {"src/pysayme/a.py": 99.0, "src/pysayme/sub/b.py": 40.0, "tests/t.py": 10.0},
    )
    assert coverage_floor.load(report) == {"a.py": 99.0, "sub/b.py": 40.0}
    assert coverage_floor.main([report, "--floor", "85"]) == 1
    out = capsys.readouterr().out
    assert "sub/b.py: 40.0 < 85" in out and "a.py: 99" not in out
    assert "2 modules, the least covered sub/b.py (40.0)" in out
    assert coverage_floor.main([report, "--floor", "40"]) == 0
    assert coverage_floor.main([report, "--under", "lib/"]) == 1
    assert "no module under lib/" in capsys.readouterr().out


def test_coverage_floor_exceptions_lower_one_module_and_only_shrink():
    percents = {"a.py": 99.0, "b.py": 40.0, "c.py": 60.0}
    table = {"b.py": (35.0, "runs only on a GPU"), "c.py": (70.0, "being written")}
    assert coverage_floor.below(percents, 85.0, table) == [("c.py", 60.0, 70.0)]
    assert not coverage_floor.stale(percents, 85.0, table)
    table = {"a.py": (50.0, "was untested"), "gone.py": (10.0, "was removed")}
    assert coverage_floor.stale(percents, 85.0, table) == ["a.py", "gone.py"]
    assert [row[0] for row in coverage_floor.below(percents, 85.0, table)] == [
        "b.py",
        "c.py",
    ]


def test_import_cost_names_what_a_module_loads(capsys):
    got = import_cost.cost("json.tool", 2, after="json")
    assert got["seconds"] > 0 and "json.tool" in got["loaded"]
    assert "json" not in got["loaded"]  # loaded before the clock started
    assert import_cost.main(["colorsys", "--runs", "1", "--heavy", "colorsys"]) == 0
    assert "colorsys: 0.0" in (out := capsys.readouterr().out)
    assert out.rstrip().endswith("heavy: colorsys")
    assert import_cost.main(["colorsys", "--runs", "1"]) == 0
    assert capsys.readouterr().out.rstrip().endswith("heavy: none")


NESTED = """
    import functools


    class Reader:
        size = 4

        @functools.cache
        def word(self, addr):
            return self.mem[addr] | (self.mem[addr + 1] << 8)

        def other(self):
            return self.size


    def accessors(data, load):
        def byte(addr):
            off = addr - load
            if not 0 <= off < len(data):
                raise ValueError(addr)
            return data[off]

        return byte
"""


def test_corpus_pair_keeps_each_function_under_its_qualified_name(tmp_path, capsys):
    base = write_tree(tmp_path / "base", {"pkg/m.py": NESTED})
    refs = ["pkg/m.py:Reader.word", "pkg/m.py:accessors.byte"]
    assert corpus_pair.main([str(tmp_path / "out"), str(base), *refs]) == 0
    written = tmp_path / "out/pkg/m.py.txt"
    assert capsys.readouterr().out.split() == [str(written)]

    def shingled(path):
        tree = extract.parse(path)
        return {
            name: extract.shingles(node).tolist()
            for name, node, _ in extract.walk_defs(tree)
            if isinstance(node, extract.DEFS[:2]) and extract.body(node)
        }

    whole, cut = shingled(base / "pkg/m.py"), shingled(written)
    assert set(cut) == {"Reader.word", "accessors", "accessors.byte"}
    for name in ("Reader.word", "accessors.byte"):
        assert cut[name] and cut[name] == whole[name]
    assert "@functools.cache" in written.read_text(encoding="utf-8")


CALLERS = """
    import os
    from .near import close as near, far
    from lib.scan import search, unused

    LIMIT = 4


    class Found:
        pass


    def helper(x):
        return x


    def lookup(image, start):
        buf = helper(image)
        return Found(search(near(buf), start), os.sep)
"""


def test_corpus_pair_keeps_what_names_the_callees(tmp_path):
    base = write_tree(tmp_path / "base", {"pkg/m.py": CALLERS})
    dest, ref = tmp_path / "out", "pkg/m.py:lookup"
    whole = extract.functions(extract.parse(base / "pkg/m.py"), "m.py", "pkg.m", 0)[1]

    def cut(*flags):
        assert corpus_pair.main([str(dest), str(base), *flags, ref]) == 0
        text = (dest / "pkg/m.py.txt").read_text(encoding="utf-8")
        (fn,) = extract.functions(ast.parse(text), "m.py", "pkg.m", 8)
        return text, fn

    text, fn = cut()
    assert "from .near import close as near\n" in text
    assert "from lib.scan import search\n" in text
    assert "unused" not in text and "helper(x)" not in text and "LIMIT" not in text
    assert set(fn.callees) < set(whole.callees)
    text, fn = cut("--defs")
    assert "def helper(): ...\n" in text and "class Found: ...\n" in text
    assert (
        fn.callees == whole.callees and fn.shingles.tolist() == whole.shingles.tolist()
    )


def test_gate_history_exports_the_parent_under_the_commits_settings(tmp_path, capsys):
    repo, dest = tmp_path / "repo", tmp_path / "dest"
    before = '[project]\nname = "p"\n\n[tool.pysayme]\nroots = ["old"]\n'
    after = (
        '[project]\nname = "p"\n\n[tool.pysayme]\nroots = ["src"]\n\n'
        '[tool.pysayme.allow]\n"a -> b" = "why"\n\n[tool.pysayme.tests]\ncopy = 0.7\n'
        "\n[tool.other]\nx = 1\n"
    )
    old = "def kept():\n    return 1\n\n\ndef gone():\n    return 2\n"
    new = "def kept():\n    return 1\n\n\ndef added():\n    return 3\n"

    def commit(pyproject, source, message):
        write_tree(repo, {"pyproject.toml": pyproject, "src/m.py": source})
        for args in (["add", "-A"], ["commit", "-q", "-m", message]):
            gate_history.git(repo, "-c", "user.name=t", "-c", "user.email=t@t", *args)

    repo.mkdir()
    gate_history.git(repo, "init", "-q")
    commit(before, old, "one")
    commit(after, new, "two")
    assert gate_history.main([str(repo), "HEAD", str(dest)]) == 0
    assert capsys.readouterr().out.split() == ["src/m.py:gone"]
    assert (dest / "src/m.py").read_text(encoding="utf-8") == old
    table = tomllib.loads((dest / "pyproject.toml").read_text(encoding="utf-8"))
    assert table["tool"] == {"pysayme": {"roots": ["src"], "tests": {"copy": 0.7}}}
    assert table["project"] == {"name": "p"}
    listed = gate_history.git(dest, "ls-files").decode().split()
    assert listed == ["pyproject.toml", "src/m.py"]


def test_vectorize_forms_prints_findings_and_applies_them(tmp_path, capsys):
    source = (
        "import numpy as np\n"
        "def f(x: np.ndarray, n):\n"
        "    out = []\n"
        "    for v in x:\n"
        "        out.append(v * 2)\n"
        "    a = np.zeros(0)\n"
        "    for i in range(n):\n"
        "        a = np.append(a, i)\n"
        "    return out, a, [int(v) for v in x]\n"
    )
    path = tmp_path / "m.py"
    path.write_text(source)
    assert vectorize_forms.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "MAP" in out and "GROW" in out and "TOLIST" not in out
    assert vectorize_forms.main([str(path), "--likely"]) == 0
    assert "TOLIST" in capsys.readouterr().out
    assert vectorize_forms.main([str(path), "--apply"]) == 0
    applied = capsys.readouterr().out
    assert "out.extend(x * 2)" in applied and "for v in x:" not in applied
    assert "np.append(a, i)" in applied  # advice in words leaves the loop standing
    ns = {}
    exec(applied, ns)  # pylint: disable=exec-used
    got = ns["f"](ns["np"].arange(3.0), 2)
    assert got[0] == [0.0, 2.0, 4.0] and got[2] == [0, 1, 2]
