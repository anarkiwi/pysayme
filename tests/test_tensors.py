"""Arrays of other libraries: a fake array-API/DLPack class everywhere, torch and numba
where they are installed."""

# pylint: disable=protected-access,unused-argument,use-implicit-booleaness-not-comparison
# pylint: disable=unbalanced-tuple-unpacking,unbalanced-dict-unpacking
import sys

import numpy as np
import pytest

from conftest import collect, write_tree
from pysayme import arraylike, arrays, churn, copies, probes, tensorcopies


class Fake:
    """Another library's array on the CPU: the array API and DLPack over an ndarray."""

    def __init__(self, data):
        self._data = np.asarray(data)

    def __array_namespace__(self, api_version=None):
        return np

    def __dlpack__(self, **kw):
        return self._data.__dlpack__(**kw)

    def __dlpack_device__(self):
        return self._data.__dlpack_device__()

    @property
    def shape(self):
        return self._data.shape

    @property
    def dtype(self):
        return self._data.dtype

    @property
    def size(self):
        return self._data.size


class OnDevice(Fake):
    """The same, on the first CUDA device: its values must never be read."""

    def __dlpack__(self, **kw):
        raise AssertionError("a device array was copied to the host")

    def __dlpack_device__(self):
        return (2, 0)


def test_an_array_of_another_library_is_read_through_its_host_view():
    data = np.arange(8.0)
    fake = Fake(data)
    assert arraylike.is_array(fake) and not arraylike.is_tensor(fake)
    assert arraylike.device(fake) == "cpu" and arraylike.nbytes(fake) == 64
    assert np.shares_memory(arraylike.host(fake), data)
    assert arraylike.dtype(fake) == "<f8" and arraylike.shape(fake) == (8,)
    gpu = OnDevice(data)
    assert arraylike.device(gpu) == "cuda:0" and arraylike.host(gpu) is None
    assert arraylike.nbytes(gpu) == 64
    assert arraylike.host(3) is None and arraylike.device(3) == "?"
    assert arraylike.dtype(object()) == "?" and arraylike.shape(3) == ()

    class Odd:  # pylint: disable=too-few-public-methods
        """Declares DLPack, answers nothing."""

        def __dlpack__(self):
            raise RuntimeError

        def __dlpack_device__(self):
            raise RuntimeError

    assert arraylike.device(Odd()) == "?" and arraylike.host(Odd()) is None
    assert arraylike.nbytes(Odd()) == 0


def test_returned_arrays_of_other_libraries_are_facts_with_a_device(tmp_path):
    facts = arrays.Recorder(floor=64)
    values = np.repeat(np.arange(4.0), 64)
    facts.add("m.py:f", Fake(values))
    facts.add("m.py:g", Fake(values.copy()))
    kept = Fake(values)
    facts.add("m.py:h", (kept, OnDevice(values)))
    path = tmp_path / "f.jsonl"
    churn.append(path, facts.lines("t"))
    got = {(r["func"], r["index"]): r for r in churn.load(path).returned()}
    assert (
        got[("m.py:f", -1)]["fits"] == "<f4" and got[("m.py:f", -1)]["device"] == "cpu"
    )
    device = got[("m.py:h", 1)]
    assert device["device"] == "cuda:0" and device["values"] == "skipped: device"
    assert device["fits"] == "<f8" and not device["narrower"] and device["min"] is None
    assert got[("m.py:h", 0)]["min"] == 0.0


def test_probes_digest_and_change_another_library_s_array():
    data = np.arange(4096.0)
    one, two = probes.digest(Fake(data)), probes.digest(Fake(data + 1))
    assert one[0] != two[0] and one[1] == two[1]
    gpu = probes.digest(OnDevice(data))
    assert gpu[0] != "?" and gpu == probes.digest(OnDevice(data + 1))
    (at, held), = probes._hosted(Fake(data))  # fmt: skip
    assert at == -1 and np.shares_memory(held, data)
    assert probes._hosted(OnDevice(data)) == []


def test_churn_reads_facts_without_device_fields():
    facts = churn.Facts()
    record = {
        "kind": "array", "func": "m.py:f", "index": -1, "dtype": "<f8",
        "fits": "<f8", "calls": 1, "nonfinite": 0, "inherited": 0, "constant": 0,
        "views": 0, "distinct": 1, "view_ratio": None, "min": 0, "max": 1,
        "bytes": churn.Histogram().to_json(), "tests": {}, "axes": {},
    }  # fmt: skip
    facts.add(record, 0)
    facts.add({**record, "dtype": "torch.bfloat16", "fits": "torch.bfloat16"}, 0)
    rows = {r["dtype"]: r for r in facts.returned()}
    assert rows["<f8"]["device"] == "cpu" and rows["<f8"]["kernel"] == []
    assert not rows["torch.bfloat16"]["narrower"]


def test_torch_is_found_only_once_imported(monkeypatch):
    monkeypatch.setattr(arraylike, "_TENSOR", {})
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert arraylike.tensor_type() is None and tensorcopies.callables() == {}
    monkeypatch.setitem(sys.modules, "torch", type(sys)("torch"))  # still importing
    assert arraylike.tensor_type() is None
    monkeypatch.delitem(sys.modules, "numba.core.dispatcher", raising=False)
    assert arraylike.numba_dispatcher() is None


def test_directions_between_devices():
    assert tensorcopies.direction("cpu", "cpu") == "same"
    assert tensorcopies.direction("cpu", "cuda:0") == "h2d"
    assert tensorcopies.direction("cuda:0", "cpu") == "d2h"
    assert tensorcopies.direction("cuda:0", "cuda:1") == "same"
    assert tensorcopies.direction("cuda:0", "mps") == "d2d"


def test_call_arguments_are_read_again_only_when_plain():
    assert copies.arguments("x.to(torch.float32, copy=True)")[1]["copy"] is not None
    args, keywords = copies.arguments("x.to(pick(), **more)")
    assert args == [copies.UNREAD] and keywords["**"] is copies.UNREAD
    assert copies.arguments("not a call") is copies.UNREAD
    assert copies.arguments("x.to(") is copies.UNREAD
    frame = sys._getframe()
    assert copies._evaluated(copies.UNREAD, frame)[0] == [tensorcopies.UNREAD]
    found = copies.arguments("f(np, missing, k=missing)")
    got = copies._evaluated(found, frame)
    assert got[0] == [np, tensorcopies.UNREAD, tensorcopies.UNREAD]


# -- torch, where installed ------------------------------------------------------------------


def test_torch_tensors_are_arrays_on_their_device():
    torch = pytest.importorskip("torch")
    t = torch.arange(6.0, dtype=torch.float64).reshape(2, 3)
    assert arraylike.is_tensor(t) and arraylike.device(t) == "cpu"
    assert arraylike.nbytes(t) == 48 and arraylike.dtype(t) == "<f8"
    assert np.shares_memory(arraylike.host(t), t.numpy())
    assert arraylike.host(torch.ones(2, requires_grad=True)) is not None
    half = torch.ones(3, dtype=torch.bfloat16)
    assert arraylike.dtype(half) == "torch.bfloat16" and arraylike.host(half) is None
    lazy = torch.ones(2, dtype=torch.complex64).conj()
    assert arraylike.host(lazy) is None


def test_torch_views_that_alone_keep_their_storage_are_retained(tmp_path):
    torch = pytest.importorskip("torch")
    facts = arrays.Recorder(floor=64)
    kept = []

    def head():
        big = torch.ones(1 << 14, dtype=torch.float64)
        return big[:16]

    def shared():
        big = torch.ones(1 << 14, dtype=torch.float64)
        kept.append(big)
        return big[:16]

    alone, held = head(), shared()
    facts.add("m.py:head", alone)
    facts.add("m.py:shared", held)
    facts.check()
    path = tmp_path / "f.jsonl"
    churn.append(path, facts.lines("t"))
    got = churn.load(path).retained
    assert got[("m.py:head", "")]["held"] >= 1
    assert got[("m.py:head", "")]["root"] == 8 << 14
    assert got[("m.py:shared", "")]["held"] == 0
    assert arrays.root_bytes(alone) == 8 << 14


def test_torch_copies_are_worked_out_from_what_they_ask(tmp_path):
    torch = pytest.importorskip("torch")
    x = torch.ones(1024, dtype=torch.float64)
    event = tensorcopies.event
    assert event("Tensor.to", x, [torch.float32], {}) == {
        "from": "<f8", "to": "<f4", "direction": "same", "bytes": 4096
    }  # fmt: skip
    assert event("Tensor.to", x, [torch.float64], {})["bytes"] == 0
    assert event("Tensor.to", x, ["cpu"], {})["bytes"] == 0
    assert event("Tensor.to", x, [], {"device": "cuda"})["direction"] == "h2d"
    assert event("Tensor.to", x, [x], {"copy": True})["bytes"] == 8192
    assert event("Tensor.to", x, [tensorcopies.UNREAD], {})["to"] == "?"
    assert event("Tensor.clone", x, [], {})["bytes"] == 8192
    assert event("Tensor.contiguous", x, [], {})["bytes"] == 0
    assert event("Tensor.contiguous", x.reshape(32, 32).T, [], {})["bytes"] == 8192
    assert event("Tensor.cpu", x, [], {})["bytes"] == 0
    assert event("Tensor.half", x, [], {})["to"] == "<f2"
    assert event("Tensor.numpy", x, [], {})["bytes"] == 0
    assert event("torch.from_numpy", np.ones(4), [], {})["bytes"] == 0
    assert event("torch.tensor", np.ones(4), [], {})["bytes"] == 32
    assert event("torch.tensor", [1.0, 2.0], [], {})["to"] == "?"
    assert event("torch.as_tensor", np.ones(4), [torch.float32], {})["bytes"] == 16
    assert set(tensorcopies.callables().values()) >= {("Tensor.to", torch.Tensor.to)}
    del tmp_path


TORCH = {
    "proj.py": """
        import torch


        def wide(n):
            return torch.arange(n, dtype=torch.float64) % 4


        def total(n):
            return float(wide(n).sum())


        def head(n):
            big = torch.ones(n, dtype=torch.float64)
            return big[:16]


        def convert(x):
            y = x.to(torch.float32)
            z = y.clone()
            same = z.contiguous()
            return same
    """,
    "tests/test_proj.py": """
        import torch

        from proj import convert, head, total

        KEPT = []


        def test_wide():
            assert total(1 << 12) > 0


        def test_head():
            KEPT.append(head(1 << 14))


        def test_after():
            assert KEPT


        def test_convert():
            assert convert(torch.ones(1 << 12, dtype=torch.float64)).dtype == torch.float32
    """,
}


@pytest.mark.parametrize("backend", ["arrays", "copies", "probes"])
def test_torch_tensors_under_the_backends(tmp_path, backend):
    pytest.importorskip("torch")
    write_tree(tmp_path, TORCH)
    facts = collect(
        tmp_path, tmp_path / "f.jsonl", "--backend", backend, "--min-bytes", "1024",
        passed=True,
    )  # fmt: skip
    if backend == "arrays":
        rows = {r["func"]: r for r in facts.returned()}
        assert rows["proj.py:wide"]["fits"] == "<f4"
        assert rows["proj.py:wide"]["device"] == "cpu"
        assert facts.retained[("proj.py:head", "")]["held"] >= 1
    elif backend == "copies":
        by = {c["callable"]: c for c in facts.copies.values()}
        assert by["Tensor.to"]["to"] == "<f4" and by["Tensor.to"]["copied"] == 16384
        assert by["Tensor.clone"]["copied"] == 16384
        assert by["Tensor.contiguous"]["copied"] == 0
        assert by["Tensor.to"]["bytes_from"] == "shape"
    else:
        assert {r["func"] for r in facts.probes} >= {"proj.py:wide"}, facts.skipped


POOLED = {
    "proj.py": """
        import torch

        # torch's OpenMP team starts here, at collection, before any test is forked.
        torch.fft.fft(torch.ones(1 << 16, dtype=torch.complex128))


        def spectrum(n):
            return torch.fft.fft(torch.ones(n, dtype=torch.complex128)).abs()


        def dc(n):
            return float(spectrum(n)[0])
    """,
    "tests/test_proj.py": """
        from proj import dc


        def test_dc():
            assert dc(1 << 16) == float(1 << 16)
    """,
}


def test_a_forked_test_runs_torch_whose_thread_team_the_parent_started(tmp_path):
    torch = pytest.importorskip("torch")
    if torch.get_num_threads() < 2:
        pytest.skip("torch runs on one thread here: no team to lose in a fork")
    write_tree(tmp_path, POOLED)
    facts = collect(
        tmp_path, tmp_path / "f.jsonl", "--backend", "probes", "--min-bytes", "1024",
        passed=True,
    )  # fmt: skip
    assert not facts.skipped, facts.skipped  # no child waited on a team it lacks
    assert {r["func"] for r in facts.probes} == {"proj.py:spectrum"}


NUMBA = {
    "proj.py": """
        import numpy as np
        from numba import njit


        @njit(cache=False)
        def kernel(n):
            out = np.empty(n)
            for i in range(n):
                out[i] = i % 4
            return out


        def caller(n):
            return kernel(n)
    """,
    "tests/test_proj.py": """
        from proj import caller


        def test_caller():
            assert caller(1 << 12).sum() > 0
    """,
}


def test_a_numba_kernel_s_return_is_charged_to_the_calling_line(tmp_path):
    pytest.importorskip("numba")
    write_tree(tmp_path, NUMBA)
    facts = collect(tmp_path, tmp_path / "f.jsonl", "--backend", "arrays", passed=True)
    (kernel,) = facts.kernels.values()
    assert kernel["kernel"] == "proj.py:kernel" and kernel["func"] == "proj.py:caller"
    assert kernel["line"].startswith("proj.py:14#") and kernel["calls"] == 1
    rows = {r["func"]: r for r in facts.returned()}
    assert rows["proj.py:caller"]["kernel"] == ["proj.py:kernel"]
    assert "proj.py:kernel" not in rows  # the kernel itself is not monitored
