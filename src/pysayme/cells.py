"""IPython extension reporting kernel memory growth between cell boundaries."""

from __future__ import annotations

import psutil


class CellMemory:  # pylint: disable=too-few-public-methods
    """Keep a baseline and the previous sample without retaining cell results."""

    def __init__(self):
        self.process = psutil.Process()
        self.baseline = self.previous = self.process.memory_info().rss

    def report(self, result):
        """Report signed RSS changes, including releases and failed cells."""
        current = self.process.memory_info().rss
        delta = current - self.previous
        self.previous = current
        print(
            f"pysayme [{result.execution_count}] RSS {current:,} bytes "
            f"({delta:+,} since previous cell, {current - self.baseline:+,} since load)"
        )


def load_ipython_extension(ipython):
    """Start reporting after each executed cell in this shell."""
    if not hasattr(ipython, "_pysayme_memory"):
        report = CellMemory().report
        ipython.events.register("post_run_cell", report)
        setattr(ipython, "_pysayme_memory", report)


def unload_ipython_extension(ipython):
    """Stop reporting and discard the baseline."""
    report = getattr(ipython, "_pysayme_memory", None)
    if report is not None:
        ipython.events.unregister("post_run_cell", report)
        delattr(ipython, "_pysayme_memory")
