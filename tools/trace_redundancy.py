"""The tracer under its old name: ``pysayme.trace``.

    PYTHONPATH=tools python -m pytest -p trace_redundancy
    python tools/trace_redundancy.py report .pysayme/trace.jsonl [--top 25] [--json]

Importing this module gives ``pysayme.trace`` itself, so its pytest hooks, its settings
and its state are that module's.
"""

import sys

from pysayme import trace

if __name__ == "__main__":
    raise SystemExit(trace.main())
sys.modules[__name__] = trace
