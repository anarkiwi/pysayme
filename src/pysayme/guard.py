"""``tracemalloc`` shared between a watch and the tests it watches.

The peak survey and focus (`pysayme.peak`) and the copies backend (`pysayme.copies`) keep
``tracemalloc`` running while tests run, and some tests drive it themselves. `Guard` stands
in for the module's functions while a watch traces, so each side sees its own numbers, and
`Traced` is what such a watch does to start, keep and give back the tracing. The module's
own functions are bound here at import, before a test can replace or wrap them.
"""

from __future__ import annotations

import tracemalloc

#: The module's own functions, bound before a test can replace or wrap them.
start_tracing, stop_tracing = tracemalloc.start, tracemalloc.stop
_clear, _reset_peak = tracemalloc.clear_traces, tracemalloc.reset_peak
is_tracing, traced = tracemalloc.is_tracing, tracemalloc.get_traced_memory


class Guard:
    """``tracemalloc`` while a watch traces, for the tests that use it themselves. Every
    watch that keeps ``tracemalloc`` running (the peak survey and focus, the copies backend)
    installs one.

    - ``start()`` while tracing does not restart it (as in CPython), and the matching
      ``stop()`` keeps tracing: the test measured, and the watch goes on. In between, the
      test sees its own numbers: ``get_traced_memory()`` is counted from the ``start()``
      (``current`` less what was traced then, ``peak`` the most held since, every peak the
      watch reset on its way included), as a ``start()`` of its own would have counted.
    - ``reset_peak()`` first folds the peak into the watch's open calls.
    - A ``stop()`` of tracing the test did not start, or ``clear_traces()``, ends it: the
      watch drops the calls open at the time, and tracing restarts at the next test.

    Each is noted against the test (`touched`), so a report can say which tests' numbers
    are partial. A stop the guard did not see (a name bound before it was installed) is
    found at the next project call and noted as ``stopped``. The watch resets the peak
    through `reset`, so the test's peak keeps what each reset dropped."""

    NAMES = ("start", "stop", "clear_traces", "reset_peak", "get_traced_memory")

    def __init__(self, watch):
        self.watch = watch
        self.nested = 0
        self.base = self.high = 0  # traced at the test's start(), and its peak since
        self.touched: dict = {}
        self.held: dict = {}

    def note(self, what: str) -> None:
        self.touched.setdefault(self.watch.scope, set()).add(what)

    def reset(self, peak=None) -> None:
        """Reset the peak for the watch: a test measuring keeps `peak` (read now if
        None) as its own."""
        if self.nested:
            self.high = max(self.high, traced()[1] if peak is None else peak)
        _reset_peak()

    def start(self, nframe: int = 1):
        if is_tracing():
            if not self.nested:
                self.watch.fold()
                _reset_peak()
                self.base = self.high = traced()[0]
            self.nested += 1
            self.note("start (already tracing)")
            return None
        return start_tracing(nframe)

    def stop(self):
        if self.nested:
            self.nested -= 1
            self.note("stop (kept tracing)")
            return None
        self.note("stop")
        self.watch.lost()
        return stop_tracing()

    def clear_traces(self):
        self.note("clear_traces")
        self.watch.lost()
        if self.nested:
            self.base = self.high = 0
        return _clear()

    def reset_peak(self):
        self.note("reset_peak (folded)")
        self.watch.fold()
        _reset_peak()
        if self.nested:
            self.high = traced()[0]

    def get_traced_memory(self):
        current, peak = traced()
        if not self.nested:
            return current, peak
        return max(current - self.base, 0), max(peak, self.high) - self.base

    def resume(self, nframe: int | None = None) -> None:
        """Between tests: a test's unmatched ``start()`` is forgotten, and with `nframe`
        tracing a test stopped starts again, keeping that many frames."""
        self.nested = 0
        if nframe is not None and not is_tracing():
            start_tracing(nframe)

    def install(self) -> None:
        for name in self.NAMES:
            self.held[name] = getattr(tracemalloc, name)
            setattr(tracemalloc, name, getattr(self, name))

    def uninstall(self) -> None:
        for name, was in self.held.items():
            setattr(tracemalloc, name, was)
        self.held = {}

    def lines(self) -> list[dict]:
        return [
            {"kind": "tracemalloc", "test": test, "did": sorted(did)}
            for test, did in sorted(self.touched.items())
        ]


class Traced:
    """A watch that keeps ``tracemalloc`` running over a session, behind a `Guard`. It
    gives back what it took: tracing it started stops with it, and tracing that was
    running before it is left running. A watch defines `lost` and `fold` (what the guard
    tells it) and `scope` (the test under way)."""

    def __init__(self):
        self.guard = Guard(self)
        self.frames = 1
        self.began = False  # whether `trace` started tracemalloc

    def trace(self, frames: int = 1, afresh: bool = False) -> None:
        """Trace from now on, keeping `frames` frames per allocation, the tests guarded;
        `afresh` restarts a tracing already running, which keeps the frames it began
        with."""
        self.frames = frames
        self.began = not is_tracing()
        if afresh and not self.began:
            stop_tracing()
        if not is_tracing():
            start_tracing(frames)
        self.guard.install()

    def untrace(self) -> None:
        """The tests' ``tracemalloc`` back as it was, and the tracing `trace` started
        stopped."""
        self.guard.uninstall()
        if self.began and is_tracing():
            stop_tracing()
        self.began = False

    def resume(self) -> None:
        """Between tests: tracing a test stopped starts again."""
        self.guard.resume(self.frames)
