"""Find project code that duplicates functions or constants its dependencies export."""

from .about import __version__
from .config import Config, load_config
from .extract import Const, Func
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
    "find_constants",
    "load_config",
    "report",
]
