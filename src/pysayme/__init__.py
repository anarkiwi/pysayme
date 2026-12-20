"""Find project code that duplicates functions or constants its dependencies export.

The public names are imported when first asked for, so that importing a submodule (the
pytest plugin, on every pytest run) loads only what that submodule needs."""

from importlib import import_module
from typing import TYPE_CHECKING

from .about import __version__

if TYPE_CHECKING:
    from .config import Config, load_config
    from .extract import Const, Func
    from .fingerprint import fingerprint_value
    from .gate import Result, check, report
    from .match import Match, find, find_constants

__all__ = [
    "Config",
    "Const",
    "Func",
    "Match",
    "Result",
    "check",
    "find",
    "fingerprint_value",
    "find_constants",
    "load_config",
    "report",
]

#: The submodule each public name is defined in.
_HOME = {
    "Config": "config",
    "Const": "extract",
    "Func": "extract",
    "Match": "match",
    "Result": "gate",
    "check": "gate",
    "find": "match",
    "fingerprint_value": "fingerprint",
    "find_constants": "match",
    "load_config": "config",
    "report": "gate",
}


def __getattr__(name):
    home = _HOME.get(name)
    if home is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{home}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted({*globals(), *__all__})
