"""Comparison of line-keyed measurements across edits and repeated runs."""

import pytest

from pysayme import churn


def _sites(*items):
    facts = churn.Facts()
    for line, volume, within in items:
        facts.add(
            {
                "kind": "site",
                "line": line,
                "within": within,
                "func": "pkg/mod.py:run",
                **dict.fromkeys(churn.SITE_SUMS, 0),
                "volume": volume,
                "size": churn.Histogram().to_json(),
                "lifetime": churn.Histogram().to_json(),
                "tests": {},
            },
            0,
        )
    return facts


def test_repeated_identical_lines_match_by_numeric_order_and_dependency():
    before = _sites(
        ("pkg/mod.py:10#ab", 100, "lib.py:1"),
        ("pkg/mod.py:2#ab", 20, "lib.py:1"),
        ("pkg/mod.py:2#ab", 7, "lib.py:5"),
    )
    after = _sites(
        ("pkg/mod.py:12#ab", 20, "lib.py:1"),
        ("pkg/mod.py:20#ab", 7, "lib.py:5"),
        ("pkg/mod.py:20#ab", 110, "lib.py:1"),
    )
    rows = churn.diff(before, after)
    assert len(rows) == 1
    row = rows[0]
    assert row["key"] == "site pkg/mod.py:20#ab -> lib.py:1"
    assert (row["a"], row["b"], row["delta"]) == (100, 110, 10)
    assert len(churn.diff(before, after, everything=True)) == 12


@pytest.mark.parametrize("other", ["mod.py:9#cd", "new.py:9#ab", "mod.py:9"])
def test_different_source_path_or_unhashed_site_stays_distinct(other):
    before = _sites(("mod.py:3#ab", 10, ""))
    after = _sites((other, 10, ""))
    assert {(r["a"], r["b"]) for r in churn.diff(before, after)} == {
        (10, None),
        (None, 10),
    }


def test_noise_follows_moved_sites_and_stays_with_the_right_occurrence():
    before = _sites(("m.py:2#ac", 20, ""), ("m.py:10#ac", 30, ""))
    repeat = _sites(("m.py:11#ac", 24, ""), ("m.py:19#ac", 30, ""))
    after = _sites(("m.py:90#ac", 22, ""), ("m.py:98#ac", 32, ""))
    records = churn.noise([before, repeat])
    assert len(records) == 2
    header, spread = records[0], records[1]
    assert header["measures"] == 8
    assert spread["key"] == "site m.py:2#ac"
    assert (spread["min"], spread["max"]) == (20, 24)
    for record in (header, spread):
        before.add(record, 0)
    rows = churn.diff(before, after)
    assert len(rows) == 2
    first, second = rows[0], rows[1]
    assert first["noise"] == 4 and first["within_noise"]
    assert first["baseline_max"] == 24 and "baseline_max" not in second
    assert second["noise"] == 0 and not second["within_noise"]
    for row in churn.diff(after, before):
        assert row["within_noise"] == (row["key"] == spread["key"])


def test_noise_only_site_can_move_between_collections():
    baseline = churn.Facts()
    for record in churn.noise([baseline, _sites(("m.py:2#ac", 20, ""))]):
        baseline.add(record, 0)
    rows = churn.diff(baseline, _sites(("m.py:13#ac", 10, "")))
    assert len(rows) == 1
    row = rows[0]
    assert row["noise"] == 20 and row["within_noise"]
    assert row["a"] is None and row["b"] == 10


def _other_sites(line):
    facts = churn.Facts()
    facts.add(
        {
            "kind": "copy",
            "line": line,
            "func": "pkg.py:f",
            "callable": "numpy.copy",
            "from": "<f8",
            "to": "<f8",
            "calls": 1,
            "copied": 12,
            "none": 0,
            "bytes": churn.Histogram().to_json(),
            "tests": {},
        },
        0,
    )
    for kind, counts in (
        ("gil_site", churn.GIL_SITE_COUNTS),
        ("gil_wait_site", churn.GIL_WAIT_COUNTS),
    ):
        facts.add(
            {
                "kind": kind,
                "line": line,
                "test": "t",
                "project": True,
                "source": "f()",
                **dict.fromkeys(counts, 1),
            },
            0,
        )
    return facts


def test_copy_and_gil_measures_use_the_same_moved_line_identity():
    before = _other_sites("src dir/pkg.py:1#deadbeef")
    after = _other_sites("src dir/pkg.py:101#deadbeef")
    assert not churn.diff(before, after)
    assert churn.noise([before, after]) == [
        {"kind": "noise_run", "runs": 2, "measures": 7}
    ]
