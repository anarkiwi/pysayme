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
# pylint: disable=unnecessary-dunder-call,unidiomatic-typecheck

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


def _plain_dict(tp: type) -> bool:
    """Whether instances of `tp` keep their attributes in CPython's own ``__dict__`` slot."""
    got = _PLAIN_DICT.get(tp)
    if got is None:
        if len(_PLAIN_DICT) >= _CACHE_SIZE:
            _PLAIN_DICT.clear()
        slot = on_type(tp, "__dict__")
        got = _PLAIN_DICT[tp] = type(slot) is types.GetSetDescriptorType
    return got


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


def is_array_api(value) -> bool:
    """Whether `value`'s type declares the array API (``__array_namespace__``)."""
    return on_type(type(value), "__array_namespace__") is not None


def nbytes(value) -> int | None:
    """The bytes of an array of any array-API library (numpy's, or a wrapper such as
    ``array_api_strict``'s), or None for anything else."""
    if isa(value, np.ndarray):
        return value.nbytes
    if not is_array_api(value):
        return None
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
