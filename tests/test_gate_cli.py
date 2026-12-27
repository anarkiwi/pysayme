"""The gate end to end on the fixture project, and the command line."""

import dataclasses

import pytest

from conftest import KEYS, UNRELATED, install, write_tree
from pysayme import (
    Config,
    behaviour,
    check,
    extract,
    gate,
    load_config,
    report,
    runtime,
)
from pysayme.cli import main

#: What `pysayme check` closes with on the fixture project.
SUMMARY = ["summary:", "  2 library duplicates", "  2 redefined constants"]


def test_report_on_project(project):
    cfg = load_config(project / "pyproject.toml", progress=False)
    found = report(cfg)
    assert set(found) == KEYS
    assert found["proj/mod.py:mysum -> fakelib:accumulate"].startswith(
        "proj/mod.py:15 mysum duplicates fakelib:accumulate"
    )
    assert " inlines " in found["proj/mod.py:pipeline -> fakelib:transform"]
    assert "redefines fakelib:COLORS" in found["proj/mod.py:PALETTE -> fakelib:COLORS"]
    cfg.private = True
    assert set(report(cfg)) - KEYS == {"proj/mod.py:grid_of -> fakelib._hidden:secret"}


def test_the_gate_parses_each_project_file_once(project, monkeypatch):
    (project / "proj" / "broken.py").write_text("def (:\n")
    cfg = load_config(project / "pyproject.toml", progress=False)
    report(cfg)  # the library's index is cached from here on
    parses = []
    parse = extract.parse
    monkeypatch.setattr(
        extract, "parse", lambda path: parses.append(str(path)) or parse(path)
    )
    assert set(report(cfg)) == KEYS
    mine = sorted(p for p in parses if p.startswith(str(project / "proj")))
    assert mine == sorted(str(p) for p in (project / "proj").rglob("*.py"))


def test_report_self(project, capsys):
    copy = UNRELATED.replace("def unrelated(", "def elsewhere(")
    (project / "proj" / "other.py").write_text(copy)
    cfg = load_config(project / "pyproject.toml", progress=False)
    key = "proj/mod.py:unrelated -> proj/other.py:elsewhere"
    found = report(cfg)
    assert set(found) - KEYS == {key}
    assert found[key] == (
        "proj/mod.py:1 unrelated duplicates proj/other.py:2 elsewhere score=1.00"
    )
    assert "call one from the" in str(check(cfg, found))
    cfg.self_join = False
    assert set(report(cfg)) == KEYS
    args = ["--config", str(project / "pyproject.toml"), "--no-self"]
    assert main(args) == 1
    assert "elsewhere" not in capsys.readouterr().out


def test_one_run_reports_constants_whatever_functions_it_also_reports(project, capsys):
    copy = UNRELATED.replace("def unrelated(", "def elsewhere(")
    (project / "proj" / "other.py").write_text(copy)
    (project / "proj" / "consts.py").write_text("STEPS = (1, 2, 3, 4)\n")
    cfg = load_config(project / "pyproject.toml", progress=False)
    const = "proj/consts.py:STEPS -> fakelib:STEPS"
    copied = "proj/mod.py:unrelated -> proj/other.py:elsewhere"
    found = report(cfg)
    assert set(found) - KEYS == {const, copied}
    assert found[const] == (
        "proj/consts.py:1 STEPS = (1, 2, 3, 4) redefines fakelib:STEPS "
        "(fakelib/fakelib/__init__.py:10)"
    )
    assert main(["--config", str(project / "pyproject.toml")]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert found[const] in lines and found[copied] in lines
    (project / "proj" / "other.py").unlink()
    (project / "proj" / "mod.py").write_text("")
    assert report(cfg) == {const: found[const]}


def test_check():
    found = {"a": "A dup", "b": "B dup"}
    res = check(Config(allow={"a": "why", "gone": "old", "c": " "}), found)
    assert (res.new, res.stale, res.unreasoned) == (
        {"b": "B dup"},
        ["c", "gone"],
        ["c"],
    )
    assert not res.ok
    text = str(res)
    assert text.startswith("B dup\n\nEach line above")
    assert "no longer match:\n  c\n  gone" in text and "need a reason:\n  c" in text
    assert "A dup" not in text
    ok = check(Config(allow={"a": "why", "b": "ok"}), found)
    assert ok.ok and str(ok) == ""
    stale = str(check(Config(allow={"x": "r"}), {}))
    assert stale.startswith("remove from") and "Each line" not in stale


def test_the_summary_counts_each_kind_of_finding_and_notice():
    found = {
        "a.py:f -> lib:f": "F",
        "a.py:g -> lib:g": "G",
        "a.py:h -> b.py:h": "H",
        "a.py:N -> lib:N": "N",
        "a.py:b -> lib:b": "B",
        "a.py:v -> numpy:cumsum": "V",
        "a.py:old -> lib:old": "allowed",
    }
    kinds = dict(
        zip(
            found,
            ("library", "library", "local", "constant", "behaviour", "vectorize"),
        )
    )
    cfg = Config(
        allow={"a.py:old -> lib:old": "why", "gone": " "},
        exclude=["x/*"],
        ignore_dists=["py65"],
        redundant=["pytest"],
    )
    res = check(cfg, found, kinds=kinds)
    assert res.counts() == {
        "library": 2,
        "local": 1,
        "constant": 1,
        "behaviour": 1,
        "vectorize": 1,
        "stale": 1,
        "unreasoned": 1,
        "narrowing": 2,
        "redundant": 1,
    }
    assert res.counts(everything=True)["finding"] == 1
    lines = str(res).splitlines()
    assert lines[:6] == sorted(v for v in found.values() if v != "allowed")
    assert lines[lines.index("summary:") - 1 :] == [
        "",
        "summary:",
        "  2 library duplicates",
        "  1 within-project duplicate",
        "  1 redefined constant",
        "  1 behaviour match",
        "  1 vectorizable loop",
        "  1 stale allowlist entry",
        "  1 allowlist entry without a reason",
        "  2 narrowings without a reason",
        "  1 redundant ignore-dists entry",
    ]
    assert res.text() + "\n\n" + gate.summary(res.counts()) == str(res)


def test_the_summary_of_one_kind_is_one_line_and_of_nothing_is_empty():
    res = check(
        Config(), {"a.py:N -> lib:N": "N"}, kinds={"a.py:N -> lib:N": "constant"}
    )
    assert str(res).endswith("\n\nsummary:\n  1 redefined constant")
    assert gate.summary(res.counts(), res.counts()).endswith("2 redefined constants")
    assert gate.summary({}) == "" == gate.summary()


def test_a_summary_names_what_a_run_judged_by_its_key_prefix():
    found = {"repeat:a.py:f -> numpy:fft": "R", "narrow:a.py:f": "W", "odd": "O"}
    res = gate.Result(found, found, [], [], unchecked=["docs (2 files)"])
    assert gate.summary(res.counts()).splitlines() == [
        "summary:",
        "  1 repeat: finding",
        "  1 narrow: finding",
        "  1 finding",
        "  1 unchecked group of files",
    ]


def test_scan_names_the_kind_of_every_key(project):
    copy = UNRELATED.replace("def unrelated(", "def elsewhere(")
    (project / "proj" / "other.py").write_text(copy)
    cfg = load_config(project / "pyproject.toml", progress=False)
    found, _, kinds = gate.scan(cfg)
    assert set(kinds) == set(found)
    assert kinds == {
        "proj/mod.py:mysum -> fakelib:accumulate": "library",
        "proj/mod.py:pipeline -> fakelib:transform": "library",
        "proj/mod.py:TIMEOUT -> fakelib:TIMEOUT": "constant",
        "proj/mod.py:PALETTE -> fakelib:COLORS": "constant",
        "proj/mod.py:unrelated -> proj/other.py:elsewhere": "local",
    }
    assert check(cfg).counts() == {"library": 2, "local": 1, "constant": 2}


def test_cli_check(project, capsys):
    cfg = str(project / "pyproject.toml")
    assert main(["--config", cfg]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[len(KEYS) :] == ["", *SUMMARY]
    out = out[: len(KEYS)]
    assert all(" proj/" not in line for line in out) and out == sorted(out)
    text = (project / "pyproject.toml").read_text() + "[tool.pysayme.allow]\n"
    allowed = text + "".join(f'"{k}" = "deliberate"\n' for k in sorted(KEYS))
    (project / "pyproject.toml").write_text(allowed)
    assert main(["check", "--config", cfg]) == 0
    assert capsys.readouterr().out == ""
    assert main(["--config", cfg, "--all", "--no-cache"]) == 0
    assert capsys.readouterr().out.splitlines()[len(KEYS) :] == ["", *SUMMARY]
    (project / "pyproject.toml").write_text(allowed + '"x.py:f -> y:g" = "old"\n')
    assert main(["--config", cfg, "--jobs", "1"]) == 1
    assert capsys.readouterr().out.strip().splitlines()[-4:] == [
        "  x.py:f -> y:g",
        "",
        "summary:",
        "  1 stale allowlist entry",
    ]
    assert main(["--config", cfg, "--private", "--copy", "0.99"]) == 1
    assert "grid_of duplicates fakelib._hidden:secret" in capsys.readouterr().out


def test_cli_no_dists(tmp_path, capsys):
    cfg = str(tmp_path / "none.toml")
    assert main(["--config", cfg, "--no-self"]) == 2
    assert "no dependencies" in capsys.readouterr().err
    assert main(["rank", "--config", cfg]) == 2
    assert main(["--config", cfg]) == 0
    assert main(["--config", cfg, "--no-self", "--vectorize"]) == 0


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0 and capsys.readouterr().out.strip()


def test_cli_rank(project, capsys):
    assert (
        main(["rank", "--config", str(project / "pyproject.toml"), "--top", "2"]) == 0
    )
    out = capsys.readouterr().out.splitlines()
    ranks = {}
    for line in out:
        if line.startswith("  "):
            ranks[key].append(line.split()[1])
        else:
            key = line
            ranks[key] = []
    assert ranks["proj/mod.py:pipeline"][0] == "fakelib:transform"
    assert ranks["proj/mod.py:grid_of"][0] == "fakelib._hidden:secret"
    assert set(ranks) == {"proj/mod.py:pipeline", "proj/mod.py:grid_of"}
    assert all(len(v) <= 2 for v in ranks.values())


def test_cli_no_introspect(project, capsys, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("introspected")

    monkeypatch.setattr(runtime, "introspect", boom)
    cfg = str(project / "pyproject.toml")
    assert main(["--config", cfg, "--no-introspect"]) == 1
    assert capsys.readouterr().out.splitlines()[len(KEYS) :] == ["", *SUMMARY]
    assert main(["rank", "--config", cfg, "--no-introspect"]) == 0


SCOPED = """
[project]
name = "proj"
dependencies = []
optional-dependencies = {dev = ["fakelib"]}

[tool.pysayme]
roots = ["proj", "tests"]
"""


def test_package_code_matched_only_against_its_scope(project):
    (project / "pyproject.toml").write_text(SCOPED)
    mod = project / "proj" / "mod.py"
    copy = mod.read_text().split("def mysum", 1)[1].split("\n\n\n", 1)[0]
    (project / "tests").mkdir()
    (project / "tests" / "test_dup.py").write_text(f"def mysum{copy}\n")
    cfg = load_config(project / "pyproject.toml", progress=False)
    assert (cfg.runtime, cfg.optional) == ([], ["fakelib"])
    found = set(report(cfg))
    assert "tests/test_dup.py:mysum -> fakelib:accumulate" in found
    assert not {k for k in found if k.startswith("proj/mod.py") and "fakelib" in k}
    mod.write_text("import fakelib\n" + mod.read_text())
    assert KEYS <= set(report(cfg))


def test_scope_for_behaviour(project, monkeypatch):
    (project / "pyproject.toml").write_text(SCOPED)
    seen = []

    def fake(project_, idx, *args):
        scope = args[-2]
        seen.extend((c.path, scope(c)) for c in project_)
        assert idx
        return []

    monkeypatch.setattr(behaviour, "find", fake)
    (project / "tests").mkdir()
    (project / "tests" / "test_b.py").write_text("def f(x: float):\n    return x\n")
    (project / "proj" / "ok.py").write_text("def g(x: float):\n    return x\n")
    cfg = load_config(project / "pyproject.toml", progress=False, behaviour=True)
    report(cfg)
    got = dict(seen)
    assert got["tests/test_b.py"] is None and got["proj/ok.py"] == frozenset()


def test_notices_of_narrowings_and_unchecked_code(project, capsys):
    for rel in ("scripts/a.py", "scripts/b.py", "tools/x/y.py", "setup.py", "gen/z.py"):
        (project / rel).parent.mkdir(parents=True, exist_ok=True)
        (project / rel).write_text("X = 1\n")
    path = project / "pyproject.toml"
    allow = "".join(f'"{k}" = "deliberate"\n' for k in KEYS)
    text = path.read_text().replace(
        'roots = ["proj"]', 'roots = ["proj"]\nexclude = ["gen/*"]'
    )
    path.write_text(text + "[tool.pysayme.allow]\n" + allow)
    res = check(load_config(path, progress=False))
    assert res.narrowing == ['exclude "gen/*"']
    assert res.unchecked == [
        "scripts/ (2 files)",
        "setup.py (1 file)",
        "tools/ (1 file)",
    ]
    assert res.ok and not res.new
    assert "(fails with strict-reasons = true)" in res.notices()
    assert "unchecked: no root covers these" in str(res)
    assert main(["--config", str(path)]) == 0
    out = capsys.readouterr().out
    assert "  scripts/ (2 files)" in out and '  exclude "gen/*"' in out
    for key in ("strict-reasons", "strict-roots"):
        path.write_text(
            text.replace("[tool.pysayme]", f"[tool.pysayme]\n{key} = true")
            + "[tool.pysayme.allow]\n"
            + allow
        )
        assert not check(load_config(path, progress=False)).ok
        assert main(["--config", str(path)]) == 1
    reasoned = text.replace('exclude = ["gen/*"]', 'exclude = {"gen/*" = "generated"}')
    path.write_text(reasoned + "[tool.pysayme.allow]\n" + allow)
    assert not check(load_config(path, progress=False)).narrowing


def test_problems_keep_notices():
    res = check(
        Config(allow={"gone": "old"}, ignore_dists=["py65"], exclude={"a/*": "why"}), {}
    )
    assert res.narrowing == ['ignore-dists "py65"']
    assert 'ignore-dists "py65"' in str(res.problems())


def test_redundant_ignores_are_a_notice_that_strict_reasons_fails():
    cfg = Config(ignore_dists={"pytest": "runner"}, redundant=["pytest"])
    res = check(cfg, {})
    assert res.redundant == ['ignore-dists "pytest"'] and res.ok
    assert "pysayme already leaves these out" in res.notices()
    assert "(fails with strict-reasons = true)" in res.notices()
    strict = check(dataclasses.replace(cfg, strict_reasons=True), {})
    assert not strict.ok and "strict-reasons" not in strict.notices()
    assert not check(Config(strict_reasons=True), {}).redundant


def traced_call(func, scope, inputs, tag="", params=""):
    return {
        "op": "numpy:fft",
        "params": params,
        "inputs": inputs,
        "site": f"{func}:1",
        "func": func,
        "pid": 1,
        "seconds": 0.01,
        "scope": scope,
        "nbytes": 1 << 13,
        "tag": tag,
        "unkeyable": False,
    }


def test_check_trace_judges_repeat_entries_only():
    calls = [
        traced_call("a.py:f", "t1", ["x"], "one"),
        traced_call("a.py:f", "t1", ["x"], "two"),
        traced_call("a.py:g", "t2", ["y"], params="n=8"),
        traced_call("a.py:g", "t2", ["y"], params="n=9"),
    ]
    allow = {"repeat:b.py:h -> numpy:fft": "old", "src/a.py:f -> numpy:f": "static"}
    res = gate.check_trace(Config(allow=allow), calls)
    assert list(res.new) == ["repeat:a.py:f -> numpy:fft"]
    assert res.stale == ["repeat:b.py:h -> numpy:fft"] and not res.ok
    text = str(res)
    assert gate.TRACE_HOW in text and gate.HOW not in text
    assert "== shared" in text and "== siblings" in text
    assert text.endswith("summary:\n  1 repeat: finding\n  1 stale allowlist entry")
    problems = res.problems().text()
    assert "a.py:f repeats" not in problems and "== siblings" in problems
    allow = {"repeat:a.py:f -> numpy:fft": "deliberate"}
    assert gate.check_trace(Config(allow=allow), calls).ok


CALLLIB = {
    "calllib/__init__.py": """
        from .formats import Binding
        from .scan import find_all, search as lookup
    """,
    "calllib/formats.py": """
        class Binding:
            pass
    """,
    "calllib/scan.py": """
        def _window(image, start, end):
            return image, start or 0, end or len(image)


        def search(buf, pattern, lo, hi):
            return buf.find(pattern, lo, hi)


        def find_all(image, pattern, start=None, end=None):
            buf, lo, hi = _window(image, start, end)
            return search(buf, bytes(pattern), lo, hi)
    """,
}
CALLER = """
    from calllib import {name}


    def {name}_of(model, text, first=None, last=None):
        view, lo, hi = unpacked(model, first, last)
        return {name}(view, bytes(text), lo, hi)
"""


def test_a_library_match_is_held_to_what_the_two_call(site, project):
    install(site, "calllib", CALLLIB)
    files = {f"proj/{n}.py": CALLER.format(name=n) for n in ("lookup", "Binding")}
    files["pyproject.toml"] = """
        [tool.pysayme]
        dists = ["calllib"]
        roots = ["proj"]
        self = false
        copy = 0.9
    """
    write_tree(project, files)
    cfg = load_config(project / "pyproject.toml", progress=False)
    found = report(cfg)
    assert list(found) == ["proj/lookup.py:lookup_of -> calllib:find_all"]
    assert found["proj/lookup.py:lookup_of -> calllib:find_all"].endswith("score=1.00")
    cfg.copy = 0.45
    scores = {k: v.rsplit("=", 1)[1] for k, v in report(cfg).items()}
    assert scores["proj/lookup.py:lookup_of -> calllib:find_all"] == "1.00"
    assert float(scores["proj/Binding.py:Binding_of -> calllib:find_all"]) < 0.9
