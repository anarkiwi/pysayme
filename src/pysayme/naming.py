"""Which code is the project's, and how the facts backends name it (docs/efficiency/memory.md).

Every backend that watches project code (the peak survey and focus, memray's sites, the
arrays, copies and probes backends) names what it saw the same way, so facts from two
backends join on the same keys:

- a **file** is the project's when `trace.project_file` says so (not pysayme, the standard
  library or an installed package) and `trace.in_scope` does (under ``[tool.pysayme]``
  ``roots``, in no ``exclude``); it is named relative to the settings' base. Test code
  (`trace.testing`) is in scope, but `Names.project` leaves it out;
- a **function** is ``path:qualname``;
- a **line** is ``path:lineno``, a dependency's path read from its package directory on
  (`dependency`); its **key** adds a short hash of its source (`churn.line_key`), so two
  runs compare across edits that move it.

The callbacks that use these run on every project call, so each answer is remembered per
file or line.
"""

from __future__ import annotations

import os
import sysconfig
import threading

from . import churn, trace

#: ``co_flags`` of code that suspends (generator, coroutine, async generator, iterable
#: coroutine): its returns are not a call's.
SUSPENDS = 0x20 | 0x80 | 0x100 | 0x200
#: The main thread, which every watch measures alone.
MAIN = threading.main_thread().ident

#: Compiler entry points, qualified by the frame's defining module.
COMPILERS = {
    "_compile_for_args": "numba.core.dispatcher",
    "compile": "numba.core.dispatcher",
    "compile_extra": "numba.core.compiler",
    "compile_ir": "numba.core.compiler",
    "_compile": "torch._dynamo.convert_frame",
    "compile_fx": "torch._inductor.compile_fx",
    "backend_compile": "jax._src.compiler",
    "backend_compile_and_load": "jax._src.compiler",
}

_STDLIB = {
    os.path.join(os.path.realpath(sysconfig.get_paths()[k]), "")
    for k in ("stdlib", "platstdlib")
}


def dependency(name: str) -> str:
    """A file named as a dependency reads it: from its package directory on, or from the
    standard library's directory on (``ast.py``, ``email/feedparser.py``)."""
    for marker in ("site-packages" + os.sep, "dist-packages" + os.sep):
        if marker in name:
            return name.split(marker, 1)[1]
    if not os.path.isabs(name):
        return name
    real = os.path.realpath(name)
    for lib in _STDLIB:
        if real.startswith(lib):
            return real[len(lib) :]
    return os.path.relpath(name)


def parameters(code, packed: bool = False) -> tuple:
    """The names of `code`'s parameters, positional and keyword-only; with `packed`, its
    ``*args`` and ``**kwargs`` too."""
    count = code.co_argcount + code.co_kwonlyargcount
    if packed:
        count += bool(code.co_flags & 0x04) + bool(code.co_flags & 0x08)
    return code.co_varnames[:count]


class Names:
    """The project's files, functions and lines, as the facts name them."""

    def __init__(self):
        self.base = trace.settings()["base"]
        self.files: dict = {}
        self.keys: dict = {}

    def scoped(self, filename: str) -> str:
        """The project-relative path of a project file in scope, test code included,
        else ``""``."""
        rel = self.files.get(filename)
        if rel is None:
            rel = ""
            if trace.project_file(filename):
                rel = trace.relative(filename, self.base)
                rel = rel if trace.in_scope(rel) else ""
            self.files[filename] = rel
        return rel

    def project(self, filename: str) -> str:
        """The project-relative path of a project file that is no test, else ``""``: a
        file under ``[tool.pysayme]`` ``roots`` and in no ``exclude`` (`trace.in_scope`).
        """
        rel = self.scoped(filename)
        return "" if rel and trace.testing(rel) else rel

    def function(self, code) -> str:
        """``path:qualname`` of project code that is no test's, else ``""``."""
        rel = self.project(code.co_filename)
        return f"{rel}:{code.co_qualname}" if rel else ""

    def watched(self, code) -> str:
        """`function`, but ``""`` for code that suspends (`SUSPENDS`) and for attribute
        accessors (`trace.accessor`): what the backends that watch calls and returns
        leave alone."""
        if code.co_flags & SUSPENDS or trace.accessor(code):
            return ""
        return self.function(code)

    def project_line(self, frame, boundary):
        """Nearest project caller inside the focused invocation."""
        while frame is not None:
            code = frame.f_code
            if code is boundary or (
                code.co_name != "<module>" and self.project(code.co_filename)
            ):
                return self.line(code.co_filename, frame.f_lineno)
            frame = frame.f_back
        return None

    def line(self, filename: str, lineno: int) -> str:
        """``path:lineno``: the project's path, else the `dependency`'s."""
        rel = self.project(filename)
        return f"{rel or dependency(filename)}:{lineno}"

    def key(self, filename: str, lineno: int) -> str:
        """The `line`, keyed by its source (`churn.line_key`)."""
        got = self.keys.get((filename, lineno))
        if got is None:
            got = churn.line_key(filename, lineno, self.line(filename, lineno))
            self.keys[(filename, lineno)] = got
        return got
