"""Selected pytest cases scope static reports within a shared module."""

from pysayme.cli import main


def test_selected_function(project, capsys):
    (project / "test_scope.py").write_text(
        "from proj.mod import mysum, pipeline\n"
        "def test_sum(): assert mysum([], 2) == 0\n"
        "def test_pipeline(): pipeline([], 0, False, None)\n"
    )
    config = project / "pyproject.toml"
    with config.open("a") as out:
        out.write('[tool.pysayme.allow]\n"proj/mod.py:gone -> other" = "outside"\n')
    args = ["check", "--config", str(config), "--reached-by"]
    assert main([*args, "test_scope.py::test_sum"]) == 1
    text = capsys.readouterr().out
    assert "mysum duplicates" in text
    assert "pipeline" not in text and "gone" not in text and "PALETTE" not in text
    assert main([*args, "test_scope.py::test_missing"]) == 2
    assert "cannot determine reached code" in capsys.readouterr().err


def test_selected_loop_before_ranking(tmp_path, capsys):
    config = tmp_path / "pyproject.toml"
    config.write_text('[tool.pysayme]\nroots = ["analysis.py"]\n')
    (tmp_path / "analysis.py").write_text(
        "def show(values, run):\n"
        "    text = ''\n"
        "    if run:\n"
        "        for x in values: text += str(x)\n"
        "    for y in values: text += str(y)\n"
        "    return text\n"
    )
    (tmp_path / "test_show.py").write_text(
        "from analysis import show\n"
        "def test_one(): show([1], False)\n"
        "def test_both(): show([1], True)\n"
    )
    args = ["advise", "--config", str(config), "--min-score", "0", "--top", "1"]
    assert main([*args, "--reached-by", "test_show.py::test_one"]) == 0
    text = capsys.readouterr().out
    assert "analysis.py:5" in text and "analysis.py:4" not in text


def test_saved_report_selects_only_executed_sites(tmp_path, capsys):
    from pysayme import churn, copies  # pylint: disable=import-outside-toplevel

    (tmp_path / "test_paths.py").write_text(
        "from calls import go\ndef test_path(): go(False)\n"
    )
    (tmp_path / "calls.py").write_text(
        "def go(flag):\n    if flag:\n        return 1\n    return 0\n"
    )
    cfg = tmp_path / "pyproject.toml"
    cfg.write_text('[tool.pysayme]\nroots = ["calls.py"]\n')
    recorder = copies.Recorder()
    for line in (3, 4):
        recorder.add(
            (f"calls.py:{line}#key", "calls.py:go", "ndarray.astype", "<f8", "<f8"),
            1 << 20,
        )
    path = tmp_path / "facts.jsonl"
    churn.append(path, recorder.records())
    assert (
        main(
            [
                "churn",
                "report",
                "--reached-by",
                "test_paths.py",
                "--config",
                str(cfg),
                str(path),
            ]
        )
        == 0
    )
    text = capsys.readouterr().out
    assert "calls.py:4#key" in text and "calls.py:3#key" not in text


def test_recording_nested_functions_and_matching_saved_records(tmp_path):
    from pysayme import Config, reached  # pylint: disable=import-outside-toplevel

    def outer():
        def inner():
            pass

        return inner

    hits = set()
    callback = reached._recorder(  # pylint: disable=protected-access
        {str(tmp_path / "app.py"): "app.py"}, hits
    )
    code = outer().__code__.replace(co_filename=str(tmp_path / "app.py"))
    callback(code, 9)
    callback(code, 10)
    callback(outer.__code__, 11)
    include = reached.records(Config(reached=hits))
    assert include({"kind": "array", "func": "app.py:" + code.co_qualname})
    assert include({"kind": "site", "line": "app.py:9#key"})
    assert not include({"kind": "site", "line": "app.py:11#key"})
    assert not include({"kind": "probe", "func": "app.py:other"})
    assert include({"kind": "probe_skip", "test": "missing", "why": "died"})
