"""Terminal feedback and redirected scan diagnostics."""

import sys
import warnings

import pytest

from pysayme import cli, extract


@pytest.fixture(name="config")
def warning_project(tmp_path):
    source = tmp_path / "code.py"
    source.write_text(r'pattern = "\q"' + "\n")
    config = tmp_path / "pyproject.toml"
    config.write_text('[tool.pysayme]\ndists = []\nroots = ["code.py"]\n')
    return str(config)


@pytest.mark.parametrize("command", ["check", "advise", "vectorize"])
def test_redirected_scan_omits_progress_and_syntax_warnings(config, capsys, command):
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", SyntaxWarning)
        assert cli.main([command, "--config", config]) == 0
    assert not any(w.category is SyntaxWarning for w in recorded)
    assert "project:" not in capsys.readouterr().err


def test_terminal_scan_progress_and_warning(config, capsys, monkeypatch):
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    with pytest.warns(SyntaxWarning):
        assert cli.main(["check", "--config", config]) == 0
    assert "project:" in capsys.readouterr().err


def test_parse_restores_caller_filters():
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        assert extract.parse_source(r'pattern = "\q"').body
        with pytest.raises(SyntaxWarning):
            warnings.warn("outside parser", SyntaxWarning)
