"""Pass actual cProfile records through measured advice, without speed assertions."""

import cProfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from pysayme import Config, advise, load_config


def _report(tmp_path, fn, *args):
    profiler = cProfile.Profile()
    profiler.runcall(fn, *args)
    profile = tmp_path / "case.prof"
    profiler.dump_stats(str(profile))
    module = Path(__file__)
    cfg = load_config(module.parent / "pyproject.toml", roots=[module.name])
    cfg.vectorize_exclude = []
    findings = advise.advise(
        [(module, module.name, "")],
        cfg,
        top=0,
        min_score=0,
        profile=advise.Profile(profile),
    )
    return [item for item in findings if item.qualname == fn.__name__]


def _worker(row):
    return row.sum()


def _pool(rows):
    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(_worker, rows))


def test_pool_names_submitted_callable(tmp_path):
    findings = _report(tmp_path, _pool, np.ones((16, 32), dtype=np.float32))
    assert any(f.kind == "THREAD_POOL" and "_worker" in f.action for f in findings)
    assert all("concurrent/futures" not in f.action for f in findings)


def _rescan(x, y):
    total = 0
    for _ in range(100):
        total += np.sum(x)
        total -= np.sum(y)
    return total


def test_multiple_calls_share_one_edge(tmp_path):
    image = np.ones((128, 128), dtype=np.int32)
    findings = _report(tmp_path, _rescan, image, image)
    (scan,) = [f for f in findings if f.kind == "ARRAY_RESCAN"]
    assert "200 calls" in scan.why and "shared" in scan.why


def _bounds(image, size):
    # pylint: disable=no-member
    import cv2  # pylint: disable=import-outside-toplevel,import-error

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, size)
    return cv2.boundingRect(cv2.dilate(src=image, kernel=kernel))


def test_real_opencv_labels(tmp_path):
    pytest.importorskip("cv2")
    image = np.ones((1024, 1024), dtype=np.uint8)
    findings = _report(tmp_path, _bounds, image, (81, 81))
    assert {"MORPHOLOGY", "REDUCED_RESULT"} <= {f.kind for f in findings}


def _grow(rows):
    import pandas as pd  # pylint: disable=import-outside-toplevel,import-error

    result = pd.DataFrame()
    for row in rows:
        result = pd.concat([result, row])
    return result


def test_real_pandas_concat(tmp_path):
    pd = pytest.importorskip("pandas")
    findings = _report(
        tmp_path, _grow, [pd.DataFrame({"a": [1]})] * Config().vectorize_min_trip
    )
    assert any("GROW" in f.why for f in findings)
