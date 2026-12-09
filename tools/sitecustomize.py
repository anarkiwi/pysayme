"""Trace an interpreter that a traced process spawned (see ``trace_redundancy``).

Python imports ``sitecustomize`` at startup from anywhere on ``sys.path``. A `Trace` entered
with ``children=True`` puts this directory on ``PYTHONPATH`` and sets
``REDUNDANCY_CHILD_OUTPUT``, so a spawned worker (a ``ProcessPoolExecutor`` under the
``spawn`` start method, a ``subprocess``) starts tracing before it imports the project.
Nothing happens where that variable is unset.
"""

import importlib.machinery
import importlib.util
import os
import sys

if os.environ.get("REDUNDANCY_CHILD_OUTPUT"):
    # Tracing is the parent's wish and never the reason another program fails or prints
    # to stderr: an interpreter without numpy, or any other fault, runs untraced.
    try:
        import trace_redundancy

        trace_redundancy.start_child()
    except Exception as bad:  # pylint: disable=broad-exception-caught
        if os.environ.get("REDUNDANCY_DEBUG"):
            print(
                f"trace_redundancy: not tracing this interpreter: {bad!r}",
                file=sys.stderr,
            )

# Another `sitecustomize` on the path, one this file shadows, still runs.
_HERE = os.path.dirname(os.path.abspath(__file__))
_OTHER = importlib.machinery.PathFinder.find_spec(
    "sitecustomize", [p for p in sys.path if os.path.abspath(p or ".") != _HERE]
)
if _OTHER is not None and _OTHER.loader is not None:
    _OTHER.loader.exec_module(importlib.util.module_from_spec(_OTHER))
