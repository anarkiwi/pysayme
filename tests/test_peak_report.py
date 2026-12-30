"""Peak accounting uses the focus run and the live rows actually printed."""

# pylint: disable=protected-access

import pytest

from pysayme import peak


def test_live_remainder_excludes_transient_and_resident_peaks():
    survey = {
        "func": "work.py:run",
        "excess": 190 << 20,
        "over": 189 << 20,
        "given": 1 << 20,
        "made": 512,
        "ratio": 190,
        "calls": 1,
        "test": "test_run",
    }
    focus = {
        "excess": 183 << 20,
        "live": [("work.py:4", "", 100 << 20), ("work.py:5", "", 11 << 20)],
        "c_peaks": [("work.py:6", "copy", 72 << 20)],
        "rss_peak": 250 << 20,
    }
    report = "\n".join(peak.report(survey, focus))
    assert "held 190.0 MiB" in report and "result (512 B)" in report
    assert "focus peak above entry: 183.0 MiB" in report
    assert "itemised: 111.0 MiB" in report and "not itemised: 72.0 MiB" in report
    assert "resident memory: 250.0 MiB" in report


@pytest.mark.parametrize("listed", [0, 1024, 2048])
def test_live_rows_can_exceed_net_growth(listed):
    live = [("work.py:4", "", listed)] if listed else []
    report = "\n".join(peak._focus_lines({"excess": 1024, "live": live, "c_peaks": []}))
    assert ("not itemised: 1.0 KiB" in report) == (listed == 0)
    assert ("exceed net growth" in report) == (listed > 1024)
    assert "not itemised: -" not in report


def test_checkpoint_without_snapshot_is_not_a_completed_peak():
    sample = {
        "partial": True,
        "excess": 1_000_000,
        "sample": "work.py:5",
        "live": [],
        "c_peaks": [],
    }
    report = "\n".join(peak._focus_lines(sample))
    assert "976.6 KiB above entry" in report and "no live allocation snapshot" in report
    assert "focus peak above entry" not in report
