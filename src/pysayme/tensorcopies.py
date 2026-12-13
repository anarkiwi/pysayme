"""torch's copying and converting calls, for the copies backend (`pysayme.copies`).

``tracemalloc`` cannot see torch's allocator, so what such a call copies is worked out at
its ``CALL`` from what it was handed and asked for, never from memory measured: whether it
copies at all (``.to`` to the dtype and device a tensor has returns the tensor itself;
``.contiguous()`` of a contiguous one too), into which dtype and onto which device, and so
its bytes, ``numel`` times the target dtype's element size.

`CALLABLES` names what is watched; `event` reads one call. The direction is ``h2d``
(host to device), ``d2h``, ``d2d`` (one device kind to another) or ``same``.
"""

from __future__ import annotations

import sys

import numpy as np

from . import arraylike
from .arraylike import isa

#: ``torch.Tensor`` methods, and ``torch`` functions, that copy or convert.
METHODS = (
    "to",
    "clone",
    "contiguous",
    "cpu",
    "cuda",
    "numpy",
    "double",
    "float",
    "half",
)
FUNCTIONS = ("from_numpy", "as_tensor", "tensor")
#: The dtype each conversion method asks for (``torch.<name>``).
_CASTS = {"double": "float64", "float": "float32", "half": "float16"}
#: What `event` makes of an argument that cannot be evaluated again.
UNREAD = object()


def callables() -> dict:
    """``id(callable) -> (name, callable)`` of `METHODS` and `FUNCTIONS`, once torch is
    imported; empty before. A method is seen as the descriptor its type holds, as a
    method call passes it."""
    tensor = arraylike.tensor_type()
    if tensor is None:
        return {}
    torch = object.__getattribute__(sys.modules["torch"], "__dict__")
    out = {}
    for name in METHODS:
        found = arraylike.on_type(tensor, name)
        if found is not None:
            out[id(found)] = (f"Tensor.{name}", found)
    for name in FUNCTIONS:
        found = torch.get(name)
        if found is not None:
            out[id(found)] = (f"torch.{name}", found)
    return out


def _kind(device: str) -> str:
    return device.partition(":")[0]


def direction(source: str, target: str) -> str:
    """``same``, ``h2d``, ``d2h`` or ``d2d`` between two devices (`arraylike.device`)."""
    one, two = _kind(source), _kind(target)
    if one == two:
        return "same"
    if one == "cpu":
        return "h2d"
    return "d2h" if two == "cpu" else "d2d"


def _asked(values) -> tuple:
    """``(dtype, device)`` the arguments `values` ask for (None: not asked; `UNREAD`:
    an argument could not be read, so either could be anything)."""
    torch = sys.modules["torch"]
    dtype = device = None
    for value in values:
        if value is UNREAD:
            return UNREAD, UNREAD
        if isa(value, torch.dtype):
            dtype = value
        elif isa(value, (str, torch.device)):
            device = str(torch.device(value))
        elif arraylike.is_tensor(value):
            dtype, device = value.dtype, str(value.device)
    return dtype, device


def _torch_dtype(dtype) -> str:
    """A torch dtype as `arraylike.dtype` names a tensor's."""
    return arraylike.dtype(sys.modules["torch"].empty(0, dtype=dtype))


def _itemsize(dtype: str, value) -> int:
    try:
        return np.dtype(dtype).itemsize
    except TypeError:
        return int(value.element_size()) if arraylike.is_tensor(value) else 0


def event(name: str, arg0, args: list, keywords: dict) -> dict:
    """What one call of `name` (a `callables` name) on `arg0` (the tensor of a method,
    the data of a function) with the other arguments `args` and `keywords`, evaluated
    again (`UNREAD` where one could not be), copies: ``from`` and ``to`` (dtypes),
    ``direction`` and ``bytes``."""
    torch = sys.modules["torch"]
    array = arraylike.is_array(arg0)
    source = arraylike.dtype(arg0) if array else type(arg0).__name__
    where = arraylike.device(arg0) if array else "cpu"
    method = name.partition(".")[2]
    copy = method in ("clone", "tensor") or keywords.get("copy") is True
    dtype = device = None
    if method in ("to", "as_tensor", "tensor"):
        dtype, device = _asked([*args, keywords.get("dtype"), keywords.get("device")])
    elif method in ("cpu", "numpy"):
        device = "cpu"
    elif method == "cuda":
        device = "cuda"
    elif method in _CASTS:
        dtype = getattr(torch, _CASTS[method])
    elif method == "contiguous":
        copy = arraylike.is_tensor(arg0) and not arg0.is_contiguous()
    if dtype is UNREAD:
        return {"from": source, "to": "?", "direction": "?", "bytes": 0}
    target = source if dtype is None else _torch_dtype(dtype)
    if not array and dtype is None:
        target = "?"  # a list's dtype is torch's to infer
    went = direction(where, device or where)
    copy = copy or target != source or went != "same"
    size = 0
    if copy and array:
        count = (arraylike.nbytes(arg0) or 0) // max(_itemsize(source, arg0), 1)
        size = count * _itemsize(target, arg0)
    return {"from": source, "to": target, "direction": went, "bytes": size}
