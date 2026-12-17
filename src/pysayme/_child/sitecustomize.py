"""Trace an interpreter that a traced process spawned (see ``pysayme.trace``).

Python imports ``sitecustomize`` at startup from anywhere on ``sys.path``. A `Trace` entered
with ``children=True`` puts this directory, which holds nothing else, on ``PYTHONPATH`` and
sets ``PYSAYME_TRACE_CHILD_OUTPUT``, so a spawned worker (a ``ProcessPoolExecutor`` under the
``spawn`` start method, a ``subprocess``) starts tracing before it imports the project.
Nothing happens where that variable is unset.

A churn backend (``pysayme.workers``) sets ``PYSAYME_CHILD`` while a test runs instead: then
this calls ``pysayme.workers.start_child``, and the child collects that backend's facts.

``pysayme.trace`` is loaded from its file, without the ``pysayme`` package's own imports,
so a traced child imports numpy and the tracer and nothing else of pysayme.
"""

import importlib.machinery
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def _tracer():
    """``pysayme.trace``, as imported already or loaded from beside this directory."""
    held = sys.modules.get("pysayme.trace")
    if held is not None:
        return held
    path = os.path.join(os.path.dirname(_HERE), "trace.py")
    spec = importlib.util.spec_from_file_location("pysayme.trace", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["pysayme.trace"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules["pysayme.trace"]
        raise
    return module


if os.environ.get("PYSAYME_TRACE_CHILD_OUTPUT"):
    # Tracing is the parent's wish and never the reason another program fails or prints
    # to stderr: an interpreter without numpy, or any other fault, runs untraced.
    try:
        _tracer().start_child()
    except Exception as bad:  # pylint: disable=broad-exception-caught
        if os.environ.get("PYSAYME_TRACE_DEBUG"):
            print(
                f"pysayme.trace: not tracing this interpreter: {bad!r}",
                file=sys.stderr,
            )

if os.environ.get("PYSAYME_CHILD"):
    # As above: following a worker is never the reason it fails.
    try:
        if importlib.util.find_spec("pysayme") is None:
            sys.path.append(os.path.dirname(os.path.dirname(_HERE)))
        importlib.import_module("pysayme.workers").start_child()
    except Exception as bad:  # pylint: disable=broad-exception-caught
        if os.environ.get("PYSAYME_TRACE_DEBUG"):
            print(f"pysayme.workers: not following: {bad!r}", file=sys.stderr)

# Another `sitecustomize` on the path, one this file shadows, still runs.
_OTHER = importlib.machinery.PathFinder.find_spec(
    "sitecustomize", [p for p in sys.path if os.path.abspath(p or ".") != _HERE]
)
if _OTHER is not None and _OTHER.loader is not None:
    _OTHER.loader.exec_module(importlib.util.module_from_spec(_OTHER))
