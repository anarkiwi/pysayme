"""Resident peaks in survey facts."""

from pysayme import churn


def _record(rec, func, over, **extra):
    rec.later(func, 0, over)
    rec.add(
        {"func": func, "test": "t", "excess": over, "over": over, "given": 0,
         "made": 0, "kept": 0, "within": None, "imported": False, **extra}
    )  # fmt: skip


def test_peak_survives_ordinary_caps_and_checkpoint(tmp_path):
    rec = churn.Recorder(10)
    _record(rec, "f", 100, rss_peak=None)
    _record(rec, "f", 120, rss_peak=1000)
    _record(rec, "f", 110, rss_peak=2000)
    _record(rec, "f", 109, rss_peak=3000)
    _record(rec, "f", 108, rss_peak=3000)
    _record(rec, "g", 100, rss_peak=5000)
    path = tmp_path / "survey.jsonl"
    churn.append(path, rec.checkpoint([]))
    assert rec.checkpoint([])[0]["exactness"]["rss_peak"] == "sampled"
    facts = churn.load(path)
    assert facts.headers[0]["exactness"]["rss_peak"] == "sampled"
    assert "rss_peak" in facts.headers[0]["metrics"]
    assert [
        (c["seq"], c.get("rss_peak"))
        for c in sorted(facts.events(), key=lambda c: c["seq"])
    ] == [
        (1, None),
        (2, 1000),
        (4, 3000),
        (6, 5000),
    ]
    assert "rss_peak" not in facts.events("f")[0]
    assert facts.histogram("f", "over").count == 5


def test_older_worker_without_resident_peaks(tmp_path):
    path = tmp_path / "survey.jsonl"
    older = churn.Recorder(10)
    _record(older, "f", 120)
    churn.append(path, older.records())
    rec = churn.Recorder(10)
    _record(rec, "f", 100, rss_peak=2000)
    churn.append(path, rec.records())
    facts = churn.load(path)
    assert facts.headers[0]["exactness"]["rss_peak"] == "absent"
    assert "rss_peak" not in facts.headers[0]["metrics"]
    assert [(c["worker"], c["seq"], c.get("rss_peak")) for c in facts.events("f")] == [
        (0, 1, None),
        (1, 1, 2000),
    ]
