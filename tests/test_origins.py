"""Literal allocation sites through copies, joins and repeated assignments."""

import ast

import pytest
from test_advise import HEAVY, run

from pysayme.controlflow import FlowScope
from pysayme.origins import infer


def _sites(source):
    body = ast.parse(source).body
    return body, infer(FlowScope({}, [], body))


def test_direct_and_copy_origins():
    source = """
a = b = []
c: object = a
a = {}
if (d := {1}):
    emit(a, b, c, d)
"""
    body, sites = _sites(source)
    a, b, c, d = body[-1].body[0].value.args
    assert sites[b] is sites[c] is body[0].value
    assert sites[a] is body[2].value
    assert sites[d] is body[-1].test.value
    with pytest.raises(TypeError):
        sites[a] = sites[b]


def test_distinct_literals_and_unknown_paths():
    source = """
data = []
if flag:
    a = b = c = d = data
else:
    a = data
    b = []
    c = other
report(a, b, c, d)
"""
    body, sites = _sites(source)
    a, b, c, d = body[-1].value.args
    assert sites[a] is body[0].value
    assert sites.keys().isdisjoint((b, c, d))


def test_rebinding_and_loop_copies():
    source = """
x = []
y = x
for z in values:
    tmp = y
    y = tmp
    x = []
report(x, y, tmp)
"""
    body, sites = _sites(source)
    observed = {node.id: sites[node] for node in body[-1].value.args if node in sites}
    assert observed == {"y": body[0].value}
    assert sites[body[2].body[0].value] is body[0].value


def test_hidden_names_and_unsupported_scopes():
    source = """
x = {}
values = [x for x in x]
"""
    body, sites = _sites(source)
    assert sites == {body[-1].value.generators[0].iter: body[0].value}
    assert not _sites("x = []\nyield x")[1]
    assert not _sites("a = b\nread(a)")[1]


def test_membership_through_aliases():
    source = """
    def f(items):
        values = []
        alias = values
        for item in items:
            if item in alias:
                alias.index(item)
    """
    assert [a.kind for a in run(source)].count("MEMBERSHIP") == 2
    assert not run(source.replace("values = []", "values = {}"))


def test_observing_collector_through_alias_prevents_parallel_advice():
    body = """
    def f(paths):
        out = []
        alias = out
        for p in paths:
            out.append(analyze(p) + len(alias))
        return out
    """
    source = HEAVY + body
    separate = source.replace("alias = out", "alias = []")
    assert "PARALLEL" not in {a.kind for a in run(source) if a.qualname == "f"}
    assert "PARALLEL" in {a.kind for a in run(separate) if a.qualname == "f"}
