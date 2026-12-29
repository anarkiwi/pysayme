"""Memory facts (`pysayme.churn`) and the default policy over them (`pysayme.policy`)."""

# pylint: disable=protected-access,unbalanced-tuple-unpacking
import json
import math
import sys

import pytest
from conftest import launch
from test_peak import RANKING, RANKING_TESTS, _project, _run

from pysayme import churn, policy
from pysayme.cli import main
from pysayme.policy import Policy


def test_histograms_merge_exactly_and_answer_percentiles():
    a, b, whole = churn.Histogram(), churn.Histogram(), churn.Histogram()
    for at, value in enumerate([0, 3, 1000, -50, 1 << 20, 7, 7, 1 << 30]):
        (a if at % 2 else b).add(value, f"t{at}")
        whole.add(value, f"t{at}")
    merged = churn.Histogram.from_json(json.loads(json.dumps(a.to_json())))
    merged.merge(b)
    assert merged.to_json() == whole.to_json()
    assert (merged.count, merged.total) == (
        8,
        sum([0, 3, 1000, -50, 1 << 20, 7, 7, 1 << 30]),
    )
    assert (merged.low, merged.high, merged.high_test) == (-50, 1 << 30, "t7")
    assert merged.percentile(100) == 1 << 30 and merged.percentile(0) == -50
    median = merged.percentile(50)
    assert 7 <= median <= 7 * math.sqrt(2)  # the upper edge of 7's bin
    assert churn.Histogram().percentile(50) is None


def test_a_bin_holds_values_within_a_factor_of_root_two():
    for value in (1, 2, 3, 1000, 1 << 20):
        at = churn._bin(value)
        assert churn._edge(at - 1) <= value < churn._edge(at) * 1.0000001


def _record(rec, func, given, excess, **kw):
    call = {"func": func, "test": kw.pop("test", "t"), "excess": excess,
            "over": excess - given, "given": given, "made": 0,
            "kept": kw.pop("kept", 0), "within": None,
            "imported": kw.pop("imported", False)}  # fmt: skip
    rec.later(func, given, excess)
    rec.add(call)


def test_the_reader_merges_workers_and_files(tmp_path):
    one, two = churn.Recorder(10), churn.Recorder(10)
    _record(one, "m.py:f", 100, 1000)
    _record(one, "m.py:f", 100, 500)
    _record(two, "m.py:f", 100, 2000)
    path = tmp_path / "a.jsonl"
    with open(path, "w", encoding="utf-8") as out:  # two workers append to one file
        for rec in (one, two):
            out.writelines(json.dumps(r) + "\n" for r in rec.records())
    other = tmp_path / "b.jsonl"
    other.write_text(
        "\n".join(json.dumps(r) for r in churn.Recorder(10).records()) + "\n"
    )
    facts = churn.load([path, other])
    assert len(facts.headers) == 3
    assert facts.funcs["m.py:f"]["calls"] == 3
    assert facts.histogram("m.py:f", "excess").high == 2000
    firsts = [c for c in facts.events("m.py:f") if c["first_at_size"]]
    assert [(c["worker"], c["later"]) for c in firsts] == [(0, 500), (1, None)]
    [row] = facts.functions("excess", 100)
    assert row["value"] == 2000 and row["amplification"] is None


def test_the_header_says_what_the_backend_measures(tmp_path):
    project = _project(tmp_path, RANKING, RANKING_TESTS)
    facts = _run(project, project / "s.jsonl")
    [head] = facts.headers
    assert head["schema"] == churn.SCHEMA and head["backend"] == "tracemalloc"
    assert head["floor"] == 1 << 20 and head["caps"] == churn.CAPS
    assert head["exactness"]["peak"] == "exact"
    assert head["exactness"]["volume"] == "absent"
    assert {"python", "numpy"} <= set(head["versions"])
    assert facts.functions("excess")  # histograms for every function over the floor


def test_scaling_is_the_slope_across_input_sizes():
    rec = churn.Recorder(1)
    for n in (1 << 10, 1 << 12, 1 << 14):
        _record(rec, "m.py:square", n, n * n)
    facts = churn.Facts()
    for record in rec.records():
        facts.add(record, 0)
    assert facts.scaling("m.py:square") == pytest.approx(2.0, abs=0.05)


def test_a_policy_file_overrides_the_defaults(tmp_path):
    rules = tmp_path / "policy.toml"
    rules.write_text('by = "bytes"\ninclude-first-calls = true\ntop = 3\n')
    got = policy.read_policy(rules)
    assert got == Policy(by="bytes", include_first_calls=True, top=3)
    assert got.but(top=5, by=None).top == 5 and got.but(by=None).by == "bytes"
    rules.write_text("min_bytes = 1\n")
    with pytest.raises(ValueError, match="unknown policy keys"):
        policy.read_policy(rules)


def test_including_first_calls_puts_a_one_time_cost_back(tmp_path):
    project = _project(tmp_path, RANKING, RANKING_TESTS)
    facts = _run(project, project / "s.jsonl")
    plain = {r["func"] for r in policy.ranked(facts, Policy(top=0))}
    assert "proj.py:planned" not in plain
    first = {
        r["func"] for r in policy.ranked(facts, Policy(top=0, include_first_calls=True))
    }
    assert "proj.py:planned" in first
    # its peak is the imported module's own code: folded, not ranked apart
    assert "over" not in policy.fold(facts)["proj.py:imports"]
    assert "over" in policy.fold(facts, Policy(include_imports=True))["proj.py:imports"]


def test_churn_report_judges_a_saved_facts_file(tmp_path, capsys):
    project = _project(tmp_path, RANKING, RANKING_TESTS)
    path = project / "s.jsonl"
    facts = _run(project, path)
    assert main(["churn", "report", str(path), "--top", "2"]) == 0
    out = capsys.readouterr().out
    first, second = (r["func"] for r in policy.ranked(facts, Policy(top=2)))
    assert out.index(first + ":") < out.index(second + ":")
    assert "one-time costs, left out of the ranking" in out and "proj.py:planned" in out
    rules = tmp_path / "p.toml"
    rules.write_text("include-first-calls = true\ninclude-imports = true\ntop = 0\n")
    assert main(["churn", "report", str(path), "--policy", str(rules)]) == 0
    out = capsys.readouterr().out
    assert "proj.py:planned:" in out and "one-time costs" not in out
    assert main(["churn", "report", str(tmp_path / "none.jsonl")]) == 2


@pytest.mark.parametrize(
    "text, settings",
    [
        (
            "probes-min-bytes = 10\nprobes-top = 2\n",
            {"probes_min_bytes": 10, "probes_top": 2},
        ),
        (
            "copies-min-bytes = 10\ncopies-top = 2\n",
            {"copies_min_bytes": 10, "copies_top": 2},
        ),
    ],
)
def test_a_policy_file_names_each_backend_s_settings(tmp_path, text, settings):
    path = tmp_path / "p.toml"
    path.write_text(text)
    rules = policy.read_policy(path)
    assert {k: getattr(rules, k) for k in settings} == settings


def test_the_backends_scope_is_check_s_roots_and_excludes(tmp_path, monkeypatch):
    from pysayme import trace  # pylint: disable=import-outside-toplevel

    (tmp_path / "pyproject.toml").write_text(
        '[tool.pysayme]\nroots = ["./src/", "one.py"]\n'
        '[tool.pysayme.exclude]\n"src/gen/*" = "generated"\n'
    )
    monkeypatch.delenv(trace.ROOTS, raising=False)
    monkeypatch.delenv(trace.EXCLUDE, raising=False)
    trace.use(tmp_path / "pyproject.toml")
    try:
        assert trace.project_scope() == (("src", "one.py"), ("src/gen/*",))
        assert trace.in_scope("src/pkg/a.py") and trace.in_scope("one.py")
        assert trace.in_scope("tests/test_a.py")  # test code: told apart later
        assert not trace.in_scope("src/gen/b.py") and not trace.in_scope("scripts/x.py")
        assert not trace.in_scope("srcx/a.py") and not trace.in_scope("../tmp/r.py")
        monkeypatch.setenv(trace.ROOTS, str(tmp_path.parent / "outside"))
        trace.project_scope.cache_clear()
        assert trace.in_scope("../outside/code.py")
        assert not trace.in_scope("../other/test_code.py")
        monkeypatch.setenv(trace.ROOTS, "scripts")
        monkeypatch.setenv(trace.EXCLUDE, "")
        trace.project_scope.cache_clear()
        assert trace.in_scope("scripts/x.py") and not trace.in_scope("src/pkg/a.py")
    finally:
        monkeypatch.delenv(trace.ROOTS)
        monkeypatch.delenv(trace.EXCLUDE)
        trace.use("pyproject.toml")
    assert trace.project_scope()[0] == ("src", "tests", "tools")  # pysayme's own


SCOPED = {
    "pyproject.toml": '[tool.pysayme]\nroots = ["pkg"]\nexclude = ["pkg/gen.py"]\n',
    "pkg/__init__.py": "",
    "pkg/core.py": """
        import numpy as np


        def made(n):
            return np.ones(n)
    """,
    "pkg/gen.py": """
        import numpy as np


        def generated(n):
            return np.ones(n)
    """,
    "scripts/helper.py": """
        import numpy as np


        def scripted(n):
            return np.ones(n)
    """,
    "tests/test_scope.py": """
        import importlib.util
        import sys

        import numpy as np

        from pkg.core import made
        from pkg.gen import generated

        sys.path.insert(0, "scripts")
        from helper import scripted


        def test_scope(tmp_path):
            (tmp_path / "reader.py").write_text(
                "import numpy as np\\ndef read(n):\\n    return np.ones(n)\\n"
            )
            spec = importlib.util.spec_from_file_location("reader", tmp_path / "reader.py")
            reader = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(reader)
            for f in (made, generated, scripted, reader.read):
                assert f(1 << 12).sum() == 1 << 12
    """,
}


@pytest.mark.parametrize("backend", ["tracemalloc", "arrays"])
def test_only_files_in_the_roots_count_as_the_project(tmp_path, backend):
    from conftest import collect, write_tree  # pylint: disable=import-outside-toplevel

    write_tree(tmp_path, SCOPED)
    facts = collect(
        tmp_path, tmp_path / "f.jsonl", "--backend", backend, "--min-bytes", "1",
        passed=True,
    )  # fmt: skip
    named = {f.partition(":")[0] for f in facts.totals}
    named |= {f.partition(":")[0] for f, _, _ in facts.arrays}
    assert named <= {"pkg/core.py", "pkg/__init__.py"} and "pkg/core.py" in named, named


def test_churn_collect_sets_each_backend_s_variables(tmp_path, monkeypatch):
    """`cli.BACKENDS`: each backend's facts file, and a floor only where it takes one."""
    import argparse  # pylint: disable=import-outside-toplevel

    from pysayme import cli, peak  # pylint: disable=import-outside-toplevel

    monkeypatch.setenv(peak.FOCUS, "left:over")
    path = str(tmp_path / "f.jsonl")
    floors = {}
    for name, (module, _) in cli.BACKENDS.items():
        a = argparse.Namespace(
            backend=name, no_children=name == "copies", min_bytes=None, native=True,
            void_only=name == "probes", probe_jobs=4,
            keep_captures=None, stall_ms=5.0, sample_ms=None,
        )  # fmt: skip
        env, plugin = cli._backend(a, path)  # pylint: disable=protected-access
        assert (env.get("PYSAYME_PROBES_JOBS") == "4") == (name == "probes")
        assert (env.get("PYSAYME_PROBES_VOID_ONLY") == "1") == (name == "probes")
        assert (env.get("PYSAYME_GIL_STALL_MS") == "5.0") == (name == "gil")
        assert "PYSAYME_GIL_SAMPLE_MS" not in env
        assert plugin == module.__name__ and env[module.ENV] == path
        floors[name] = env.get(module.ENV + "_MIN_BYTES")
        assert (peak.FOCUS in env) == (name != "tracemalloc")
        assert (env.get("PYSAYME_CHURN_NATIVE") == "1") == (name == "memray")
        assert (env.get("PYSAYME_CHILDREN") == "0") == (name == "copies")
    assert floors == {
        "tracemalloc": str(1 << 20), "memray": None, "arrays": "4096",
        "probes": str(1 << 16), "process": None, "copies": None, "gil": None,
    }  # fmt: skip


def test_a_header_s_versions_are_read_without_importing_the_libraries():
    code = (
        "import sys\nfrom pysayme import churn\ngot = churn.versions()\n"
        "assert 'scipy' not in sys.modules, sorted(sys.modules)\n"
        "import numpy, scipy\n"
        "assert (got['numpy'], got['scipy']) == (numpy.__version__, scipy.__version__)"
    )
    launch([sys.executable, "-c", code], check=True)


def test_dead_probe_cannot_pass_as_empty(tmp_path, capsys, monkeypatch):
    from pysayme import cli, probes  # pylint: disable=import-outside-toplevel

    path = tmp_path / "out.jsonl"
    churn.append(
        path, [probes.header(), {"kind": "probe_skip", "test": "lost", "why": "died"}]
    )
    for verb in ("verdicts", "report", "diff"):
        args = [str(path)] * (2 if verb == "diff" else 1)
        assert main(["churn", verb, *args]) == 2
        assert "probe process died for lost" in capsys.readouterr().err
    args = ["churn", "collect", "--backend", "probes", "--facts", str(path), "--append"]
    saved = path.read_bytes()
    monkeypatch.setattr(
        cli, "_pytest", lambda *args: type("Result", (), {"returncode": -9})
    )
    assert main(args) == 2
    assert "pytest exited -9" in capsys.readouterr().err
    assert path.read_bytes() == saved


def test_probe_worker_crash_survives_other_worker_facts(tmp_path, capsys):
    from pysayme import probes  # pylint: disable=import-outside-toplevel

    path = tmp_path / "workers.jsonl"
    churn.append(path, [probes.header()])
    controller = probes.Plugin(path)
    controller.pytest_handlecrashitem("t.py::test_lost")
    controller.pytest_sessionfinish(None)
    assert main(["churn", "verdicts", str(path)]) == 2
    assert "test_lost" in capsys.readouterr().err


@pytest.mark.parametrize("backend, jobs", [("probes", "0"), ("arrays", "2")])
def test_invalid_probe_jobs_keep_existing_facts(tmp_path, backend, jobs):
    out = tmp_path / "facts"
    out.write_text("saved")
    assert (
        main(
            [
                "churn",
                "collect",
                "--backend",
                backend,
                "--probe-jobs",
                jobs,
                "--facts",
                str(out),
            ]
        )
        == 2
    )
    assert out.read_text() == "saved"
