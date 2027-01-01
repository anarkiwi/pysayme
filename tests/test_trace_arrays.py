"""Value-sensitive repeat keys for masked and labeled arrays."""

import os
import sys
import types

import numpy as np
import pytest

from pysayme import trace as tr


@pytest.fixture(name="record")
def fixture_record(monkeypatch, tmp_path):
    def inspect_array(array):
        return len(array)

    module = types.ModuleType("array_project")
    module.inspect_array = inspect_array
    monkeypatch.setitem(sys.modules, "array_project", module)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    for key in tuple(os.environ):
        if key.startswith("PYSAYME_TRACE_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("PYSAYME_TRACE_PURE", "array_project:inspect_array")
    tr.use("pyproject.toml")

    def record(*values):
        with tr.Trace() as trace:
            for value in values:
                assert vars(module)["inspect_array"](value) == len(value)
        path = str(tmp_path / "arrays.jsonl")
        trace.dump(path)
        return tr.read(path)

    yield record
    tr.use("pyproject.toml")


def test_mask_fill_and_hardness_distinguish_repeats(record):
    data = np.arange(3, dtype=np.int32)
    masked = np.ma.array(data, mask=[True, False, False], fill_value=7)
    calls = record(
        masked,
        masked.copy(),
        np.ma.array(data, mask=[False, True, False], fill_value=7),
        np.ma.array(data, mask=masked.mask, fill_value=8),
        np.ma.array(data, mask=masked.mask, fill_value=7, hard_mask=True),
        np.ma.array(data),
        data,
    )
    assert not any(one["unkeyable"] for one in calls)
    assert len({tuple(one["inputs"]) for one in calls}) == 6
    assert [row["calls"] for row in tr.analyse(calls)[0]] == [2]


def test_pandas_labels_values_and_dtypes(record):
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"private_label": [1, 2], "name": ["private_value", "b"]})
    series = frame["private_label"]
    calls = record(
        frame,
        frame.copy(),
        frame.rename(columns={"name": "other"}),
        frame.rename_axis("axis"),
        frame.rename(index={1: 3}),
        frame.astype({"private_label": "int32"}),
        series,
        series.copy(),
        series.rename("series"),
        series.rename(index={0: "private_index"}),
        series.rename_axis("axis"),
        series.index,
        series.index.rename("axis"),
    )
    assert not any(one["unkeyable"] for one in calls)
    assert "private_" not in repr(calls)
    assert len({tuple(one["inputs"]) for one in calls}) == len(calls) - 2
    assert [row["calls"] for row in tr.analyse(calls)[0]] == [2, 2]


def test_opaque_pandas_storage_skips_repeats(record):
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"data": [1, 2]})
    frame.attrs["extra"] = "state"
    values = [pd.Series([object()]), pd.Series(["a", "b"], dtype="category"), frame]
    calls = record(*values, *values)
    assert all(one["unkeyable"] for one in calls)
    assert not tr.analyse(calls)[0]
