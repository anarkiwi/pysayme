"""pysayme's version, for the modules the package's own ``__init__`` imports."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("pysayme")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0+unknown"
