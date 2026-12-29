"""Evidence at the vectorizer's loop decisions, including silent rejections."""

import ast
from textwrap import indent

import pytest

from pysayme import Config, vectorize


def _trace(body):
    source = "import numpy as np\ndef f(x: np.ndarray, y: np.ndarray, n):\n" + indent(
        body, "    "
    )
    cfg = Config()
    trace = {}
    found = []
    for qual, _, scope in vectorize.scopes(ast.parse(source), cfg):
        found.extend(vectorize.trace_loops(scope, "m.py", qual, trace))
    assert found == vectorize.scan(source, "m.py", cfg)
    return {node.lineno: row for node, row in trace.items()}


@pytest.mark.parametrize(
    "body, reason",
    [
        ("for v in x: pass\nelse: pass", "loop else"),
        ("for v in range(2): pass", "below minimum trip count"),
        ("for i in range(n, 2*n): pass", "nonconstant range start"),
        ("for a,b in x: pass", "unpacked array target"),
        ("for a in enumerate(x): pass", "enumerate target"),
        ("for a in enumerate(x,start=2): pass", "iterator keywords"),
        ("for a in zip(x,y): pass", "unsupported zip"),
        ("for a in n: pass", "no inferred array input"),
        ("for v in range(n): pass", "no outer idiom"),
        ("while n: n -= 1", "while without growth"),
        ("for v in x: print(v)", "no body idiom"),
        ("for v in x: out.append(unknown(v))", "opaque expression"),
        ("for v in x: out.append(v + 1)\nreturn v", "live loop target"),
        ("z = x[1:]\nfor i in range(len(z)): z[i] = x[i] + 1", "possible alias"),
    ],
)
def test_rejected(body, reason):
    (decision,) = _trace(body).values()
    assert decision == {"reason": reason, "findings": []}


def test_growth_and_nested_ownership():
    body = """a = np.zeros(0)
for i in range(n):
    a = np.append(a, i)
out = np.zeros((n, n))
for i in range(1, n):
    for j in range(2, n):
        out[i, j] = i * j
return a, out"""
    rows = _trace(body)
    assert set(rows) == {4, 7, 8}
    assert rows[4]["reason"] == "matched"
    assert rows[4]["findings"] == [
        {"idiom": "GROW", "target": "concatenate", "line": 5, "tier": vectorize.PROVED}
    ]
    assert rows[7]["findings"][0]["idiom"] == "OUTER"
    assert rows[8] == {"reason": "covered by outer loop", "findings": []}


def test_file_filters():
    cfg = Config()
    assert vectorize.array_imported({"np": "numpy.random"}, cfg)
    assert not vectorize.array_imported({"other": "mynumpy"}, cfg)
    assert vectorize.excluded("tests/a.py", cfg)
    assert not vectorize.excluded("m.py", cfg)
