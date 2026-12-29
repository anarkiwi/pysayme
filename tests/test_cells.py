"""Memory observations at IPython cell boundaries."""

from types import SimpleNamespace
from unittest.mock import Mock

from pysayme import cells


def test_cell_growth_and_release(monkeypatch, capsys):
    process = Mock()
    process.memory_info.side_effect = [
        SimpleNamespace(rss=size) for size in (100, 140, 180, 110)
    ]
    monkeypatch.setattr(cells.psutil, "Process", lambda: process)
    shell = SimpleNamespace(events=Mock())
    cells.load_ipython_extension(shell)
    cells.load_ipython_extension(shell)
    shell.events.register.assert_called_once()
    event, report = shell.events.register.call_args.args
    assert event == "post_run_cell"
    for number in (1, 2, 3):
        report(SimpleNamespace(execution_count=number))
    lines = capsys.readouterr().out.splitlines()
    assert "[2] RSS 180 bytes (+40 since previous cell, +80 since load)" in lines[1]
    assert "[3] RSS 110 bytes (-70 since previous cell, +10 since load)" in lines[2]
    cells.unload_ipython_extension(shell)
    cells.unload_ipython_extension(shell)
    shell.events.unregister.assert_called_once_with(event, report)
