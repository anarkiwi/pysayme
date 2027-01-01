"""Capture the focus process's Python stack at its deadline."""

import faulthandler
import os
import signal
import subprocess

from . import naming

STACK = "PYSAYME_PEAK_STACK"
_PACKAGE = os.path.dirname(os.path.realpath(__file__)) + os.sep


def arm(config, path):
    """Dump even when a native call holds the GIL, then terminate by signal."""
    if signal.getsignal(signal.SIGUSR2) != signal.SIG_DFL:
        return
    stream = open(path, "x", encoding="ascii")  # pylint: disable=consider-using-with
    config.add_cleanup(stream.close)
    print(naming.MAIN, file=stream, flush=True)
    faulthandler.register(signal.SIGUSR2, file=stream, chain=True)
    config.add_cleanup(lambda: faulthandler.unregister(signal.SIGUSR2))


def location(path):
    """Innermost main-thread Python frame and its nearest project caller."""
    try:
        with open(path, encoding="ascii", errors="replace") as stream:
            ident = stream.readline().strip()
            lines = stream.readlines()
    except FileNotFoundError:
        return None
    names = naming.Names()
    active = False
    top = None
    for line in lines:
        title, _, thread = line.partition(" 0x")
        if title in ("Current thread", "Thread") and thread.strip():
            active = str(int(thread.split()[0], 16)) == ident
        filename, _, number = line.rpartition('", line ')
        number = number.partition(" ")[0].strip()
        if active and filename.startswith('  File "') and number.isdecimal():
            filename = filename.removeprefix('  File "')
            if os.path.isabs(filename):
                filename = os.path.realpath(filename)
                if filename.startswith(_PACKAGE):
                    # Discard the sampler and any calls it made.
                    top = None
                    continue
            place = names.line(filename, int(number))
            top = top or place
            if names.project(filename):
                return top if place == top else f"{top} (called from {place})"
    return top


def stop(child, stack):
    """Allow a bounded traceback dump before enforcing the hard stop."""
    if stack and os.path.exists(stack):
        child.send_signal(signal.SIGUSR2)
        try:
            child.wait(timeout=1)
            return
        except subprocess.TimeoutExpired:
            pass
    child.kill()
