"""What a pytest run needs to know of a pyproject.toml before it loads the gate."""

import tomllib
from pathlib import Path


def has_section(pyproject):
    """Whether the file at `pyproject` has a ``[tool.pysayme]`` table."""
    path = Path(pyproject)
    if not path.is_file():
        return False
    with open(path, "rb") as f:
        return "pysayme" in tomllib.load(f).get("tool", {})
