"""Counterfactual sensitivity: arrays, halves and precision nothing downstream depends on."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from pysayme import sensitivity

PROJECT = """
import numpy as np

def spectrum(x):
    return np.fft.fft(x)

def unused(x):
    return np.outer(x, x)

def smooth(x):
    return np.convolve(x, np.ones(9) / 9, mode="same")

def dither(x):
    return x + np.random.default_rng().standard_normal(x.size) * 1e-30

def peak(x):
    s = spectrum(x)
    unused(x[:256])
    half = np.abs(s[: x.size // 2])
    return int(np.argmax(half))

def level(x):
    y = smooth(x)
    return int(np.argmax(y)), bool(y.max() > 0.5)
"""

TESTS = """
import numpy as np
from proj import peak, level

def signal(n):
    t = np.arange(4096)
    return np.sin(2 * np.pi * n * t / 4096) + 0.01 * np.cos(t)

def test_peak():
    assert peak(signal(40)) == 40

def test_peak_again():
    assert peak(signal(70)) == 70

def test_level():
    assert level(signal(3)) == level(signal(3))

def test_level_again():
    assert level(signal(5))[1]
"""


@pytest.fixture(name="probed")
def fixture_probed(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.pysayme]\n")
    (tmp_path / "proj.py").write_text(PROJECT)
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_proj.py").write_text(TESTS)
    out = tmp_path / "records.jsonl"
    env = {
        **os.environ,
        sensitivity.ENV: str(out),
        sensitivity.ENV + "_MIN_BYTES": "4096",
        "PYTHONPATH": str(tmp_path),
    }
    for name in [k for k in env if k.startswith("REDUNDANCY_")]:
        del env[name]
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "pysayme.sensitivity", "-p", "no:pysayme",
         "-p", "no:cacheprovider", "-q", "-o", "addopts=", "tests"],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    return sensitivity.read(out)


def test_probes_find_void_partial_and_precision(probed):
    found, notes = sensitivity.judge(probed, 4096)
    assert "void:proj.py:unused" in found
    assert "partial:proj.py:spectrum -> axis 0 second half" in found
    assert "precision:proj.py:smooth -> float64:float32" in notes
    assert not any(k.startswith("precision:") for k in found)
    assert not any(k.startswith("void:proj.py:spectrum") for k in found)
    assert not any("dither" in k for k in found)
    assert "partial:proj.py:spectrum -> axis 0 first half" not in found


def test_records_name_what_was_probed(probed):
    spectra = [r for r in probed if r.get("func") == "proj.py:spectrum"]
    assert len(spectra) == 2  # at most two tests per array
    assert all(r["dtype"] == "<c16" and r["downstream"] for r in spectra)
    json.dumps(probed)


def test_perturb_changes_only_what_it_may():
    a = np.arange(8.0).reshape(2, 4)
    assert sensitivity.perturb(a, "half:1:hi@nan")
    assert np.isnan(a[:, 2:]).all() and not np.isnan(a[:, :2]).any()
    b = np.arange(8.0)
    b.flags.writeable = False
    assert not sensitivity.perturb(b, "void@nan")
    m = np.zeros(8, bool)
    assert sensitivity.perturb(m, "void@zero") and m.all()
    r = np.array([1 / 3] * 8)
    assert sensitivity.perturb(r, "round") and r[0] == np.float32(1 / 3)
    assert not sensitivity.perturb(np.arange(8), "round")


def test_digest_separates_decisions_from_floats():
    one = sensitivity.digest((3, np.array([1.0, 2.0]), {"k": [True]}))
    two = sensitivity.digest((3, np.array([1.0, 2.5]), {"k": [True]}))
    three = sensitivity.digest((4, np.array([1.0, 2.0]), {"k": [True]}))
    assert one[0] != two[0] and one[1] == two[1]
    assert one[1] != three[1]


def test_fills_push_a_threshold_both_ways():
    for fill, peak in (("nan", None), ("zero", 0.0), ("big", 1e6 * 4)):
        a = np.array([1.0, -3.0, 2.0])
        assert sensitivity.perturb(a, f"void@{fill}")
        assert np.isnan(a).all() if peak is None else (a == peak).all()
    i = np.arange(4, dtype=np.int16)
    assert (
        sensitivity.perturb(i, "half:0:hi@big") and (i[2:] == 16383).all() and i[1] == 1
    )


def test_a_comb_stands_over_its_median():
    a = np.ones((3, 10))
    assert sensitivity.perturb(a, "half:1:hi@comb")
    tail = a[:, 5:].reshape(-1)
    assert np.median(tail) == 0 and tail.max() == 1e30 and (a[:, :5] == 1).all()
