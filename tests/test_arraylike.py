"""Looking at a value runs none of the project's attribute hooks."""

# pylint: disable=protected-access
import sys
import types
from dataclasses import dataclass

import numpy as np
import pytest

from conftest import collect, write_tree
from pysayme import arraylike, arrays, copies, peak, probes

ASKED: list = []


class Hostile:  # pylint: disable=too-few-public-methods
    """Every attribute read through the instance raises, as a half-built object can."""

    def __init__(self, held=None):
        object.__setattr__(self, "held", held)

    def __getattribute__(self, key):
        ASKED.append(key)
        raise KeyError(key)


class Lazy:  # pylint: disable=too-few-public-methods
    """Attributes computed on demand: a property and ``__getattr__``."""

    @property
    def nbytes(self):
        ASKED.append("nbytes")
        return 1

    def __getattr__(self, key):
        ASKED.append(key)
        return 1


@pytest.fixture(name="asked")
def fixture_asked():
    ASKED.clear()
    yield ASKED
    ASKED.clear()


def test_type_level_checks_never_ask_the_instance(asked):
    a = np.ones(8)
    one, lazy = Hostile(a), Lazy()
    assert not arraylike.isa(one, np.ndarray) and arraylike.isa(a, np.ndarray)
    assert arraylike.fields(one) == {"held": a}
    assert arraylike.fields(Hostile) is None and arraylike.fields(types) is None
    assert arraylike.fields(3) is None  # no instance dictionary
    assert arraylike.static(one, "held") is a
    assert arraylike.static(one, "missing", "no") == "no"
    assert arraylike.static(lazy, "nbytes") is None  # a property is not run
    assert arraylike.static(lazy, "anything") is None  # nor __getattr__
    assert arraylike.static(len, "__qualname__") == "len"  # a C getset is read
    assert arraylike.static(Lazy, "__getattr__", None) is None
    assert arraylike.nbytes(one) is None and arraylike.nbytes(lazy) is None
    assert arraylike.nbytes(a) == 64
    assert not asked


def test_no_backend_reads_an_attribute_through_a_project_hook(asked):
    a = np.ones(1024)
    one = Hostile(a)
    assert peak._arrays(one) == a.nbytes  # its field, read from its dictionary
    assert peak._arrays([one, {"k": Lazy()}]) == a.nbytes
    assert not peak._python(one)
    assert arrays.views(one) == [] and arrays.returned(one) == []
    assert arrays.views(Hostile(a[2:]))[0][0] == ".held"
    assert probes.digest(one)[0] != "?"
    assert copies._source(one) == "Hostile"
    assert not asked


def test_dataclass_fields_bypass_attribute_hooks_and_properties(asked):
    @dataclass
    class Record(Hostile):
        """A record with a stored field and a descriptor."""

        data: np.ndarray

        @property
        def derived(self):
            asked.append("derived")
            raise RuntimeError

    data = np.arange(8)
    record = Record(data)
    assert arrays.returned({"row": record}) == [("['row'].data", data)]
    assert probes.digest(record)[0] != "?"
    assert not asked


PROJECT = {
    "proj.py": """
        import numpy as np


        class Meta:
            def __init__(self, n):
                self.data = np.ones(n)
                self.ready = True

            def __getattribute__(self, key):
                if key != "ready" and not object.__getattribute__(self, "__dict__").get(
                    "ready"
                ):
                    raise KeyError(key)
                return super().__getattribute__(key)

            def scaled(self, k):
                return self.data * k


        def build(n):
            return Meta(n).scaled(2.0).astype(np.float32)
    """,
    "tests/test_proj.py": """
        from proj import build


        def test_build():
            assert build(1 << 12).sum() == 2 << 12
    """,
}


@pytest.mark.parametrize(
    "backend", ["tracemalloc", "arrays", "copies", "probes", "process"]
)
def test_a_class_whose_getattribute_raises_runs_under_every_backend(tmp_path, backend):
    write_tree(tmp_path, PROJECT)
    out = tmp_path / "f.jsonl"
    facts = collect(
        tmp_path, out, "--backend", backend, "--min-bytes", "1", passed=True
    )
    assert facts.backends() == {backend}
    text = out.read_text()
    assert "KeyError" not in text
    if backend == "probes":
        assert not facts.skipped, facts.skipped
    if backend == "copies":
        assert any(c["func"] == "proj.py:build" for c in facts.copies.values())


ACCESSED = {
    "proj.py": """
        import numpy as np


        class Field:
            def __set_name__(self, owner, name):
                self.name = "_" + name

            def __get__(self, obj, owner=None):
                return obj.__dict__[self.name]

            def __set__(self, obj, value):
                obj.__dict__[self.name] = value


        class Record:
            data = Field()

            def __init__(self, n):
                self.data = np.arange(float(n))
                self.extra = {"wide": np.ones(n)}

            def __getattribute__(self, key):
                return super().__getattribute__(key)

            def __getattr__(self, key):
                return self.extra[key]

            def __setattr__(self, key, value):
                super().__setattr__(key, value)


        def total(n):
            record = Record(n)
            return sum(float(record.data[0] + record.wide[0]) for _ in range(50))
    """,
    "tests/test_proj.py": """
        from proj import total


        def test_total():
            assert total(1 << 12) == 50.0
    """,
}


@pytest.mark.parametrize("backend", ["tracemalloc", "arrays", "probes"])
def test_attribute_accessors_are_not_watched_as_calls(tmp_path, backend):
    write_tree(tmp_path, ACCESSED)
    facts = collect(
        tmp_path,
        tmp_path / "f.jsonl",
        "--backend",
        backend,
        "--min-bytes",
        "1",
        passed=True,
    )
    named = set(facts.totals) | {f for f, _, _ in facts.arrays}
    named |= {r["func"] for r in facts.probes} | {h for _, _, h in facts.replicas}
    assert not [f for f in named if f.rsplit(".", 1)[-1] in ACCESSORS], named
    if backend == "tracemalloc":
        assert "proj.py:total" in facts.totals


ACCESSORS = {"__getattribute__", "__getattr__", "__setattr__", "__get__", "__set__"}


class _Namespaced:  # pylint: disable=too-few-public-methods
    def __array_namespace__(self, api_version=None):  # pylint: disable=unused-argument
        return np


def test_what_kind_of_array_a_type_holds_is_worked_out_once(monkeypatch):
    monkeypatch.setattr(arraylike, "_KINDS", {})
    monkeypatch.setattr(arraylike, "_DECLARES", {})
    assert arraylike.kind(np.ndarray) == arraylike.NDARRAY
    assert arraylike.kind(_Namespaced) == arraylike.OTHER
    assert arraylike.kind(dict) == ""
    asked = []
    monkeypatch.setattr(arraylike, "on_type", lambda *a: asked.append(a))
    assert arraylike.nbytes({}) is None and arraylike.is_array(_Namespaced())
    assert not asked  # remembered, by type


def test_a_type_is_not_remembered_while_torch_is_half_imported(monkeypatch):
    monkeypatch.setattr(arraylike, "_KINDS", {})
    monkeypatch.setattr(arraylike, "_TENSOR", {})
    monkeypatch.setitem(
        sys.modules, "torch", types.ModuleType("torch")
    )  # no Tensor yet
    assert arraylike.kind(dict) == "" and dict not in arraylike._KINDS
    monkeypatch.delitem(sys.modules, "torch")
    assert arraylike.kind(dict) == "" and dict in arraylike._KINDS


def test_the_caches_are_bounded(monkeypatch):
    monkeypatch.setattr(arraylike, "_CACHE_SIZE", 2)
    monkeypatch.setattr(arraylike, "_KINDS", {})
    monkeypatch.setattr(arraylike, "_DECLARES", {})
    for tp in (int, float, str):
        arraylike.kind(tp)
    assert len(arraylike._KINDS) <= 2 and len(arraylike._DECLARES) <= 2
