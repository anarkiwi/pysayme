"""Compare only baseline loop and root pairs, even when eligibility changes."""

import json

import pytest

from tools.lab.cohort import compare

_DISPATCH = ["dispatch BinOp"]


def _row(*barriers, eligible=False):
    cases = [
        {"root": i, "barriers": tags}
        for i, tags in enumerate(barriers)
        if tags is not None
    ]
    return {
        "eligible": eligible,
        "location": "pkg/file.py:7",
        "partial": {"candidates": cases},
    }


def test_fixed_roots():
    before = {
        "loops": {
            "target": _row(_DISPATCH, _DISPATCH, ["other"]),
            "eligible": _row(_DISPATCH, eligible=True),
            "resolved": _row(_DISPATCH, []),
            "mixed": _row(_DISPATCH + ["other"]),
        }
    }
    after = {
        "loops": dict.fromkeys(before["loops"], _row(_DISPATCH, [], [], eligible=True))
    }
    report = json.loads(json.dumps(compare(before, after)))
    assert report["counts"]["partial"] == 1
    assert report["counts"]["roots"] == 2
    assert report["loops"] == {
        "target": {
            "location": "pkg/file.py:7",
            "status": "partial",
            "roots": [
                {"root": 0, "status": "unchanged", "barriers": _DISPATCH},
                {"root": 1, "status": "cleared", "barriers": []},
            ],
        }
    }


@pytest.mark.parametrize(
    "barriers,status",
    [
        (([], []), "cleared"),
        ((_DISPATCH, _DISPATCH), "unchanged"),
        ((None, [], []), "missing"),
        ((["other"], []), "regressed"),
    ],
)
def test_status(barriers, status):
    before = {"loops": {"x": _row(_DISPATCH, _DISPATCH)}}
    result = compare(before, {"loops": {"x": _row(*barriers)}})
    assert result["counts"][status] == result["counts"]["loops"] == 1
    assert result["loops"]["x"]["roots"][0]["barriers"] == barriers[0]


def test_inventory():
    with pytest.raises(ValueError, match="inventories"):
        compare({"loops": {"a": _row()}}, {"loops": {"b": _row()}})


def test_cli(tmp_path, monkeypatch):
    from tools.lab.__main__ import main  # pylint: disable=import-outside-toplevel

    old = tmp_path / "before.json"
    old.write_text(json.dumps({"loops": {"a": _row(_DISPATCH)}}))
    current = _row(_DISPATCH)
    current["partial"]["candidates"][0]["checks"] = [[10, "float"]]
    (tmp_path / "representation.json").write_text(json.dumps({"loops": {"a": current}}))
    monkeypatch.setattr(
        "sys.argv", ["lab", "--work", str(tmp_path), "cohort", "--baseline", str(old)]
    )
    main()
    report = json.loads((tmp_path / "cohort.json").read_text())
    assert report["loops"]["a"]["roots"][0]["checks"] == [[10, "float"]]
