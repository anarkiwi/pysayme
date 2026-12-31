"""Worker activity during main-thread synchronization in peak focus."""

import _thread
import sys
import types
from collections import Counter

from . import guard, naming

_HANDLE = getattr(_thread, "_ThreadHandle", None)


def waiting(function):
    """A native lock acquisition or thread join that can block the main thread."""
    kind = type(function)
    if kind is types.MethodDescriptorType:
        owner = function.__objclass__
    elif kind is types.BuiltinFunctionType:
        owner = type(function.__self__)
    else:
        return False
    if owner is _thread.LockType or owner is _thread.RLock:
        return function.__name__ in ("acquire", "__enter__")
    return owner is _HANDLE and function.__name__ == "join"


def workers(names, codes=None):
    """Count threads by their innermost project function without retaining frames."""
    counts = Counter()
    try:
        frames = sys._current_frames()  # pylint: disable=protected-access
    except RuntimeError:
        return {}
    for ident, frame in frames.items():
        if ident == naming.MAIN:
            continue
        while frame:
            if func := names.function(frame.f_code):
                counts[func] += 1
                if codes is not None:
                    codes.add(frame.f_code)
                break
            frame = frame.f_back
    del frames
    return dict(counts)


class Wait:  # pylint: disable=too-few-public-methods
    """Project workers observed at a new traced high during one wait."""

    def __init__(self, names, floor):
        self.names = names
        self.next = floor
        self.current = 0
        self.workers = {}

    def observe(self, memory=None, step=1):
        """Sample on worker events while the main thread cannot observe the peak."""
        current, high = memory or guard.traced()
        if high >= self.next and current > self.current:
            self.current = current
            observed = workers(self.names)
            if current == self.current:
                self.workers = observed
                self.next = guard.traced()[1] + step


def allocations(snapshot, before, codes, minimum, inside):
    """Keep the focus tracebacks and growth from observed worker functions."""
    lines = {
        (code.co_filename, line)
        for code in codes
        for _, _, line in code.co_lines()
        if line is not None
    }
    prior = {}
    if lines and before is not None:
        prior = {s.traceback: s.size for s in before.statistics("traceback")}
    for stat in snapshot.statistics("traceback"):
        if stat.size < minimum:
            continue
        frames = list(stat.traceback)
        if any(map(inside, frames)):
            yield frames, stat.size
        elif lines and any((f.filename, f.lineno) in lines for f in frames):
            growth = stat.size - prior.get(stat.traceback, 0)
            if growth >= minimum:
                yield frames, growth
