"""What a value is, read from its type, so that looking runs none of the project's code.

The facts backends look at every argument and return of project code. A project class can
define ``__getattribute__`` or ``__getattr__``, and either may raise anything, or do work, on
any name: ``hasattr(value, "nbytes")`` runs it, and so does ``isinstance(value, cls)`` when
`value` is not a `cls` (it falls back to ``value.__class__``). These helpers read only
``type(value)``, the dictionaries of the classes in its MRO, and the instance dictionary
through ``object.__getattribute__`` when the type keeps it in the plain C slot. A Python
``property``, a ``__get__`` written in Python, and an instance attribute served by a
project accessor are never run: they read as absent.
"""

from __future__ import annotations

# A descriptor's ``__get__`` is called directly: that is how a type's own slot is read
# without the attribute lookup a project class can hook.
# pylint: disable=unnecessary-dunder-call,unidiomatic-typecheck,too-many-return-statements

import sys
import types

import numpy as np

#: The type of the descriptors CPython's C types expose attributes through. Calling their
#: ``__get__`` runs C code, never the project's.
_C_DESCRIPTORS = (
    types.GetSetDescriptorType,
    types.MemberDescriptorType,
    types.WrapperDescriptorType,
    types.MethodDescriptorType,
)
#: ``type.__dict__`` and ``type.__mro__`` as type itself serves them: a metaclass's own
#: ``__getattribute__`` is not asked.
_TYPE_DICT = type.__dict__["__dict__"]
_TYPE_MRO = type.__dict__["__mro__"]
_MISSING = object()
#: Types classified; cleared when it holds this many.
_CACHE_SIZE = 4096
_PLAIN_DICT: dict = {}
#: (type, name) -> whether the type declares the protocol method `name` (`declares`).
_DECLARES: dict = {}


def isa(value, cls) -> bool:
    """``isinstance(value, cls)`` by `value`'s type alone: never ``value.__class__``."""
    return issubclass(type(value), cls)


def on_type(tp: type, name: str, default=None):
    """`name` as the first class in `tp`'s MRO that defines it holds it, unbound; `default`
    where none does. Nothing is called."""
    for klass in _TYPE_MRO.__get__(tp):
        found = _TYPE_DICT.__get__(klass).get(name, _MISSING)
        if found is not _MISSING:
            return found
    return default


def _remembered(store: dict, key, make):
    """``store[key]``, made by ``make()`` the first time; `store` is emptied when it holds
    `_CACHE_SIZE` entries."""
    got = store.get(key)
    if got is None:
        if len(store) >= _CACHE_SIZE:
            store.clear()
        got = store[key] = make()
    return got


def declares(tp: type, name: str) -> bool:
    """Whether `tp` (or a class in its MRO) defines `name`, which is not None: whether it
    takes part in a protocol (``__array_namespace__``, ``__dlpack__``). Remembered per
    type, as the backends ask it of every value they walk."""
    return _remembered(_DECLARES, (tp, name), lambda: on_type(tp, name) is not None)


def _plain_dict(tp: type) -> bool:
    """Whether instances of `tp` keep their attributes in CPython's own ``__dict__`` slot."""
    return _remembered(
        _PLAIN_DICT,
        tp,
        lambda: type(on_type(tp, "__dict__")) is types.GetSetDescriptorType,
    )


def fields(value) -> dict | None:
    """`value`'s instance dictionary, read without its type's attribute hooks; None for a
    class, a module, or an object with no plain ``__dict__``."""
    tp = type(value)
    if issubclass(tp, (type, types.ModuleType)) or not _plain_dict(tp):
        return None
    try:
        got = object.__getattribute__(value, "__dict__")
    except Exception:  # pylint: disable=broad-exception-caught
        return None
    return got if type(got) is dict else None


def static(value, name: str, default=None):
    """Attribute `name` of `value` where it is data: an instance field, a class attribute
    that is no descriptor, or one CPython's C types serve. `default` for anything a
    project accessor, a property or a Python ``__get__`` would have to compute."""
    found = on_type(type(value), name, _MISSING)
    if isa(found, _C_DESCRIPTORS):
        try:
            return found.__get__(value, type(value))
        except Exception:  # pylint: disable=broad-exception-caught
            return default
    held = fields(value)
    if held is not None and name in held:
        return held[name]
    if found is _MISSING or on_type(type(found), "__get__") is not None:
        return default
    return found


def record_fields(value) -> dict | None:
    """Stored fields of a dataclass, including slots, without calling its accessors."""
    tp = type(value)
    declared = on_type(tp, "__dataclass_fields__")
    if type(declared) is not dict or issubclass(tp, type):
        return None
    held = fields(value) or {}
    result = {}
    for name in declared:
        if type(name) is not str:
            continue
        if name in held:
            result[name] = held[name]
        elif type(on_type(tp, name)) is types.MemberDescriptorType:
            item = static(value, name, _MISSING)
            if item is not _MISSING:
                result[name] = item
    return result


#: DLPack's device types (``DLDeviceType``), as `device` names them.
DLPACK_DEVICES = {
    1: "cpu", 2: "cuda", 3: "cuda_host", 4: "opencl", 7: "vulkan", 8: "metal", 9: "vpi",
    10: "rocm", 11: "rocm_host", 13: "cuda_managed", 14: "oneapi", 15: "webgpu",
    16: "hexagon", 17: "maia",
}  # fmt: skip
#: ``torch.Tensor``, once torch has been imported.
_TENSOR: dict = {}
#: torch dtypes (as ``str(dtype)``) -> numpy's ``dtype.str``, or the torch name.
_TORCH_DTYPES: dict = {}


def tensor_type():
    """``torch.Tensor`` when torch is already imported, else None."""
    held = _TENSOR.get("type")
    if held is None:
        torch = sys.modules.get("torch")
        if torch is None:
            return None
        try:
            held = object.__getattribute__(torch, "__dict__").get("Tensor")
        except Exception:  # pylint: disable=broad-exception-caught
            return None
        if not isa(held, type):
            return None  # torch is still being imported
        _TENSOR["type"] = held
    return held


def numba_dispatcher():
    """numba's ``Dispatcher`` (what ``@njit`` makes) when numba is already imported, else
    None."""
    module = sys.modules.get("numba.core.dispatcher")
    if module is None:
        return None
    held = object.__getattribute__(module, "__dict__").get("Dispatcher")
    return held if isa(held, type) else None


#: type -> what kind of array its instances are (`kind`).
_KINDS: dict = {}
NDARRAY, TENSOR, OTHER = "ndarray", "tensor", "other"


def kind(tp: type) -> str:
    """What kind of array instances of `tp` are: `NDARRAY`, `TENSOR` (torch's),
    `OTHER` (a type that declares the array API or DLPack), or ``""``: none. Remembered
    per type, as the backends ask it of every value they walk; not while torch is half
    imported, when its ``Tensor`` cannot yet be told."""
    got = _KINDS.get(tp)
    if got is not None:
        return got
    tensor = tensor_type()
    if issubclass(tp, np.ndarray):
        got = NDARRAY
    elif tensor is not None and issubclass(tp, tensor):
        got = TENSOR
    elif declares(tp, "__array_namespace__") or declares(tp, "__dlpack__"):
        got = OTHER
    else:
        got = ""
    if tensor is not None or "torch" not in sys.modules:
        if len(_KINDS) >= _CACHE_SIZE:
            _KINDS.clear()
        _KINDS[tp] = got
    return got


def is_tensor(value) -> bool:
    """Whether `value` is a torch ``Tensor``."""
    return kind(type(value)) == TENSOR


def is_array(value) -> bool:
    """Whether `value` is an array: numpy's, a torch tensor, or one whose type declares
    the array API or DLPack."""
    return kind(type(value)) != ""


def device(value) -> str:
    """Where an array's memory is: ``"cpu"``, or the device and its index
    (``"cuda:0"``), as torch names it or from ``__dlpack_device__``; ``"?"`` if neither
    says."""
    if isa(value, np.ndarray):
        return "cpu"
    try:
        if is_tensor(value):
            return str(value.device)
        if declares(type(value), "__dlpack_device__"):
            code, at = value.__dlpack_device__()
            name = DLPACK_DEVICES.get(int(code), str(code))
            return name if name == "cpu" else f"{name}:{int(at)}"
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    inner = static(value, "_array")  # a wrapper of numpy's, as array_api_strict's
    return "cpu" if isa(inner, np.ndarray) else "?"


def host(value) -> np.ndarray | None:
    """An ``ndarray`` over the memory of an array on the CPU, made without copying: the
    array itself, a CPU tensor's ``numpy()``, a DLPack array's ``from_dlpack``. None for
    an array on a device, for a dtype numpy has not (``bfloat16``), and for anything
    else."""
    if isa(value, np.ndarray):
        return value
    if not is_array(value) or device(value) != "cpu":
        return None
    try:
        if is_tensor(value):
            got = value.detach()
            if got.is_conj() or got.is_neg():
                return None  # a lazy conjugate or negation: its memory is not its value
            return got.numpy()
        inner = static(value, "_array")
        if isa(inner, np.ndarray):
            return inner
        return np.from_dlpack(value)
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def dtype(value, held: np.ndarray | None = None) -> str:
    """An array's dtype as numpy's ``dtype.str`` (``"<f4"``), from `held` (its `host`)
    when given; a torch dtype numpy has not keeps its torch name (``"torch.bfloat16"``).
    """
    if held is not None:
        return held.dtype.str
    try:
        if is_tensor(value):
            name = str(value.dtype)
            got = _TORCH_DTYPES.get(name)
            if got is None:
                try:
                    probe = sys.modules["torch"].empty(0, dtype=value.dtype)
                    got = probe.numpy().dtype.str
                except Exception:  # pylint: disable=broad-exception-caught
                    got = name
                _TORCH_DTYPES[name] = got
            return got
        return np.dtype(str(value.dtype)).str
    except Exception:  # pylint: disable=broad-exception-caught
        return "?"


def shape(value) -> tuple:
    """An array's shape, as a tuple of ints; ``()`` if it cannot say."""
    try:
        return tuple(int(n) for n in value.shape)
    except Exception:  # pylint: disable=broad-exception-caught
        return ()


def nbytes(value) -> int | None:
    """The bytes of an array (`is_array`): a tensor's ``numel * element_size``, wherever
    its memory is; None for anything else."""
    of = kind(type(value))
    if not of:
        return None
    if of == NDARRAY:
        return value.nbytes
    if of == TENSOR:
        try:
            return int(value.numel()) * int(value.element_size())
        except Exception:  # pylint: disable=broad-exception-caught
            return 0
    size = static(value, "nbytes")
    if isa(size, int):
        return size
    inner = static(value, "_array")
    if isa(inner, np.ndarray):
        return inner.nbytes
    try:
        return int(value.size) * int(np.dtype(str(value.dtype)).itemsize)
    except Exception:  # pylint: disable=broad-exception-caught
        return 0
