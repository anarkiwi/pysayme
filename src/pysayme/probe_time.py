"""Bound isolated probe runs and estimate remaining work as arrays finish."""

import os
import select
import signal
import sys
import time
from math import ceil

BUDGET = "PYSAYME_PROBES_BUDGET"
TIMEOUT = 120


class Budget:
    """Elapsed time shared by one pytest worker's probes, excluding ordinary tests."""

    def __init__(self, seconds=None):
        self.remaining = seconds
        self.deadline = None
        self.started = None

    def begin(self):
        self.started = time.monotonic()
        if self.remaining is not None:
            self.deadline = self.started + self.remaining

    def finish(self):
        if self.deadline is not None:
            self.remaining = max(0, self.deadline - time.monotonic())

    def expired(self):
        return self.deadline is not None and time.monotonic() >= self.deadline

    def estimate(self, item, chosen, jobs, void_only, fills, axes):
        """Count one baseline rerun and the full schedule before short circuits or retries."""
        elapsed = time.monotonic() - self.started
        runs = 1
        waves = 0
        cumulative = []
        for _, got in chosen:
            kind = got["dtype"][1:]
            count = 1 if kind == "b1" else fills
            halves = 0 if void_only else 2 * min(got["ndim"], axes)
            rounding = not void_only and kind in ("f8", "c16")
            runs += count * (1 + halves) + rounding
            waves += ceil(count / jobs) + ceil(halves / jobs) * count
            if rounding and halves % jobs == 0:
                waves += 1
            cumulative.append(waves)
        arrays = "array" if len(chosen) == 1 else "arrays"
        message = (
            f"pysayme: {item.nodeid}: {len(chosen)} {arrays}, first observation {elapsed:.2f}s, "
            f"estimated upper limit {(1 + waves) * elapsed:.1f}s for up to {runs} more replays "
            f"before retries ({jobs} concurrent)"
        )
        self._report(item, message)
        return cumulative

    def progress(self, item, cumulative, start, done):
        """Scale remaining scheduled work by the observed cost of completed arrays."""
        now = time.monotonic()
        if self.deadline is not None and now >= self.deadline:
            return
        elapsed = now - start
        processed = cumulative[done - 1]
        remaining = elapsed * (cumulative[-1] - processed) / processed
        self._report(
            item,
            f"pysayme: {item.nodeid}: {done}/{len(cumulative)} arrays processed "
            f"in {elapsed:.2f}s, estimated {remaining:.1f}s remaining",
        )

    def _report(self, item, message):
        if self.deadline is not None:
            message += f", {max(0, self.deadline - time.monotonic()):.2f}s budget left"
        config = getattr(item, "config", None)
        manager = getattr(config, "pluginmanager", None)
        terminal = manager and manager.getplugin("terminalreporter")
        if terminal:
            terminal.write_line(message)
            terminal.flush()
        else:
            print(message, file=sys.stderr, flush=True)


def receive(out, pid, deadline):
    """Read a fork's result until its alarm grace period or the shared deadline."""
    end = time.monotonic() + TIMEOUT + 5
    if deadline is not None:
        end = min(end, deadline)
    chunks = []
    while True:
        remaining = end - time.monotonic()
        if remaining <= 0 or not select.select([out], [], [], remaining)[0]:
            os.kill(pid, signal.SIGKILL)
            break
        chunk = os.read(out, 1 << 20)
        if not chunk:
            break
        chunks.append(chunk)
    os.close(out)
    _, status = os.waitpid(pid, 0)
    return b"".join(chunks) if status == 0 else None
