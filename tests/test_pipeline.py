"""Resident peak selection, attribution and focus scheduling."""

import os

import pytest

from conftest import write_tree
from pysayme import churn, cli, peak, pipeline, policy, runtime


def _call(rec, func, size, given, high=None, **extra):
    rec.later(func, given, size)
    rec.add(
        {"func": func, "test": "tests/test_work.py::test_steps", "excess": size,
         "given": given, "made": 0, "over": size - given, "rss_peak": high,
         "kept": 0, "imported": False, "within": None, **extra}
    )  # fmt: skip


def _survey(path):
    rec = churn.Recorder(1 << 20)
    _call(rec, "m:steep", 28 << 20, 1 << 20, 978 << 20)
    _call(rec, "m:high", 84 << 20, 10 << 20, 1567 << 20)
    _call(rec, "m:second", 62 << 20, 5 << 20, 1222 << 20)
    _call(rec, "m:caller", 93 << 20, 0, 1567 << 20, within="m:high")
    _call(rec, "m:<module>", 90 << 20, 0, 2000 << 20)
    churn.append(path, rec.records())


@pytest.mark.parametrize("order", ["ratio", "bytes"])
def test_peak_and_headroom_ignore_display_order_and_limit(tmp_path, order):
    path = tmp_path / "survey"
    _survey(path)
    rows, target = pipeline.plan(churn.load(path), policy.Policy(by=order, top=1))
    assert rows[0]["func"] == ("m:steep" if order == "ratio" else "m:high")
    assert target["func"] == "m:high"
    assert sum(row.get("process_peak", False) for row in rows) == 1
    report = "\n".join(peak.report(target, None))
    assert "process peak: 1567.0 MiB" in report
    assert "at most 345.0 MiB" in report and "m:second, 1222.0 MiB" in report


def test_peak_selects_its_own_invocation_and_worker(tmp_path):
    path = tmp_path / "survey"
    worker = churn.Recorder(0)
    _call(worker, "m:a", 8 << 20, 0, 12 << 20)
    _call(worker, "m:a", 6 << 20, 1 << 20, 24 << 20, test="t::two")
    other = churn.Recorder(0)
    _call(other, "m:b", 9 << 20, 0, 23 << 20)
    churn.append(path, worker.records() + other.records())
    rows, target = pipeline.plan(churn.load(path), policy.Policy())
    assert target["test"] == "t::two" and target["given"] == 1 << 20
    assert rows[1]["test"] != target["test"] and "next_peak" not in target


def test_fallback_uses_bytes_without_claiming_a_resident_measurement(tmp_path):
    rec = churn.Recorder(0)
    _call(rec, "m:a", 4 << 20, 0)
    _call(rec, "m:b", 20 << 20, 2 << 20)
    churn.append(tmp_path / "survey", rec.records())
    rows, target = pipeline.plan(churn.load(tmp_path / "survey"), policy.Policy())
    assert target is rows[1] and target["func"] == "m:b"
    assert "process peak" not in "\n".join(peak.report(target, None))


@pytest.mark.parametrize(
    "options,expected",
    [
        ([], ["m:high"]),
        (["--focus-all"], ["m:steep", "m:second", "m:high"]),
        (["--no-focus"], []),
    ],
)
def test_default_reruns_only_the_peak(options, expected, monkeypatch, capsys):
    reruns = []

    def survey(_plugin, _args, env):
        assert env[pipeline.ENV]
        _survey(env[peak.ENV])

    def replay(_command, env, *_args):
        reruns.append(env[peak.FOCUS])
        return type("Done", (), {"returncode": 0}), False

    monkeypatch.setattr(cli, "_pytest", survey)
    monkeypatch.setattr(cli, "_focus", replay)
    assert cli.main(["peak", *options]) == 0
    assert reruns == expected
    assert capsys.readouterr().out.count("process peak:") == 1


def test_read_only_or_missing_proc_only_attributes_new_records(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "PROC", str(tmp_path))
    values = iter([200, 200, 200, 300, 0, 400])
    monkeypatch.setattr(runtime, "peak", lambda: next(values))
    resident = pipeline.Resident()
    resident.begin()
    assert resident.end(None) is None
    resident.begin()
    assert resident.end(150) == 300
    resident.begin()
    assert resident.end(None) is None
    resident.close()


def test_survey_replays_saved_peak_without_focusing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([str(tmp_path), os.getenv("PYTHONPATH", "")])
    )
    write_tree(
        tmp_path,
        {
            "pyproject.toml": "[tool.pysayme]\n",
            "project.py": """
            def stage():
                return len(bytearray(32 << 20))

            def outer():
                return stage()
        """,
            "tests/test_project.py": """
            from project import outer

            def test_run():
                assert outer() == 32 << 20
        """,
        },
    )
    path = str(tmp_path / "survey.jsonl")
    assert (
        cli.main(
            [
                "peak",
                "--no-focus",
                "--repeat",
                "2",
                "--facts",
                path,
                "--",
                "-p",
                "no:pysayme",
                "-o",
                "addopts=",
                "tests",
            ]
        )
        == 0
    )
    assert cli.main(["churn", "report", path]) == 0
    report = capsys.readouterr().out
    assert report.count("process peak:") == 2
    assert report.count("0/2 comparable surveys") == 2
    assert (
        "project.py:stage: held" in report
        and "also the peak of: project.py:outer" in report
    )


def test_proc_access_failure_during_survey(monkeypatch, tmp_path):
    def denied(*_args):
        raise PermissionError

    proc = tmp_path / "self"
    proc.mkdir()
    (proc / "status").write_bytes(b"VmHWM:\t42 kB\n")
    (proc / "clear_refs").touch()
    monkeypatch.setattr(runtime, "PROC", str(tmp_path))
    monkeypatch.setattr(runtime, "peak", lambda: 50000)
    resident = pipeline.Resident()
    with monkeypatch.context() as patch:
        patch.setattr(os, "pwrite", denied)
        resident.begin()
        assert resident.reset is None and resident.start == 42 * 1024
        patch.setattr(os, "pread", denied)
        assert resident.end(None) == 50000
        assert resident.status is None
    resident.close()


def test_repeat_surveys_show_range_and_preserve_first_ranking(
    tmp_path, monkeypatch, capsys
):
    highs = iter([1567, 1344, 1100, None])

    def survey(_plugin, _args, env):
        rec = churn.Recorder(0)
        high = next(highs)
        if high:
            _call(rec, "m:high", 84 << 20, 10 << 20, high << 20)
        _call(rec, "m:next", 55 << 20, 10 << 20, 1222 << 20)
        churn.append(env[peak.ENV], rec.records())
        return type("Done", (), {"returncode": 0})

    monkeypatch.setattr(cli, "_pytest", survey)
    path = str(tmp_path / "survey")
    assert cli.main(["peak", "--no-focus", "--repeat", "4", "--facts", path]) == 0
    assert cli.main(["churn", "report", path]) == 0
    report = capsys.readouterr().out
    assert report.count("0 B to 345.0 MiB (3/4 comparable surveys)") == 2
    facts = churn.load(path)
    assert len(facts.calls) == 2
    assert pipeline.plan(facts, policy.Policy())[1]["gaps"] == [345 << 20, 122 << 20, 0]


def test_incomplete_repeats_are_not_estimates(monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "_pytest", lambda *_args: type("Failed", (), {"returncode": 1})
    )
    assert cli.main(["peak", "--repeat", "0"]) == 2
    assert cli.main(["peak", "--repeat", "2"]) == 2
    assert "incomplete peak survey" in capsys.readouterr().err
