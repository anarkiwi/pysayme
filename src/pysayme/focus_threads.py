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


def _workers(names):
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

    def observe(self):
        """Sample on worker events while the main thread cannot observe the peak."""
        current, high = guard.traced()
        if high >= self.next and current > self.current:
            self.current = current
            workers = _workers(self.names)
            if current == self.current:
                self.workers = workers
                self.next = guard.traced()[1] + 1
