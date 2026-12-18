"""Another interpreter for ``churn collect --python`` (docs/efficiency/memory.md).

A path is used as it is; a version uv provides gets ``.pysayme/venv-<version>`` under the
project, with the project, its extras and pysayme's requirements installed (`prepare`).
"""

from __future__ import annotations

import importlib.metadata
import os
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

#: The directory under the project the environments go in.
VENVS = ".pysayme"
#: The file a complete install leaves in the environment.
DONE = ".pysayme-installed"
#: The directory pysayme's package is imported from: what `environment` puts on the path.
SOURCE = str(Path(__file__).resolve().parent.parent)
#: The variable that keeps a free-threaded build's GIL off (``0``) whatever is imported.
GIL_ENV = "PYTHON_GIL"
#: What an interpreter runs to say whether it is a free-threaded build (prints 1 or 0).
FREE_PROBE = (
    "import sysconfig; print(int(bool(sysconfig.get_config_var('Py_GIL_DISABLED'))))"
)


class NoUv(RuntimeError):
    """uv is needed to provide an interpreter by version, and is not on ``PATH``."""

    def __init__(self, version: str):
        super().__init__(
            f"pysayme: --python {version} needs uv to provide the interpreter; install uv "
            "(https://docs.astral.sh/uv/getting-started/installation/) and run again, or "
            "give --python the path of an interpreter"
        )


def project_root(start=None) -> Path:
    """The nearest directory from `start` (the working directory) up that holds a
    ``pyproject.toml``; `start` itself without one."""
    here = Path(start or os.getcwd()).resolve()
    for one in (here, *here.parents):
        if (one / "pyproject.toml").is_file():
            return one
    return here


def is_path(spec: str) -> bool:
    """Whether ``--python`` names an interpreter's path rather than a version."""
    return os.sep in spec or os.path.exists(spec)


def extras(root: Path) -> list[str] | None:
    """The extras `root`'s ``[project]`` table names; None without one (the tests then
    import the project from the working directory, uninstalled)."""
    try:
        with open(root / "pyproject.toml", "rb") as f:
            doc = tomllib.load(f)
    except OSError:
        return None
    project = doc.get("project")
    if project is None:
        return None
    return sorted(project.get("optional-dependencies", {}))


def own_requirements() -> list[str]:
    """pysayme's own runtime requirements (none an extra's), as installed here."""
    out = []
    for line in importlib.metadata.requires("pysayme") or ():
        req = Requirement(line)
        if req.marker is None or "extra" not in str(req.marker):
            out.append(str(req))
    return out


def install_command(uv: str, python: Path, root: Path) -> list[str]:
    """The ``uv pip install`` of the project at `root`, editable with every extra, and of
    pysayme's requirements, into the environment of `python`."""
    command = [uv, "pip", "install", "--python", str(python)]
    names = extras(root)
    if names is not None:
        command += ["-e", f"{root}[{','.join(names)}]" if names else str(root)]
    return command + own_requirements()


def _step(what: str, command: list[str], run) -> None:
    """Run `command`, its output streamed (uv shows its own progress), saying `what` it
    does and how long it took; a failure raises."""
    print(f"pysayme: {what}: {' '.join(command)}", file=sys.stderr, flush=True)
    start = time.monotonic()
    run(command, check=True)
    print(
        f"pysayme: {what}: done in {time.monotonic() - start:.1f}s",
        file=sys.stderr,
        flush=True,
    )


def environment_for(version: str, root: Path, run=None) -> Path:
    """The interpreter of `version`'s environment under `root`: made and installed
    into, unless a complete install (`DONE`) is there already."""
    venv = root / VENVS / f"venv-{version}"
    python = venv / "bin" / "python"
    if (venv / DONE).is_file() and python.exists():
        print(f"pysayme: reusing {venv}", file=sys.stderr, flush=True)
        return python
    uv = shutil.which("uv")
    if uv is None:
        raise NoUv(version)
    run = run or subprocess.run
    _step(
        f"creating {venv}",
        [uv, "venv", "--allow-existing", "--python", version, str(venv)],
        run,
    )
    _step(f"installing into {venv}", install_command(uv, python, root), run)
    (venv / DONE).write_text(version + "\n", encoding="utf-8")
    return python


def prepare(spec: str, root=None, run=None) -> str:
    """The interpreter ``--python`` `spec` names: a path as it is, or a version's
    environment under the project at `root` (`project_root` by default)."""
    if is_path(spec):
        python = Path(spec)
        if not python.exists():
            raise FileNotFoundError(f"pysayme: --python {spec}: no such interpreter")
        return str(python.absolute())
    return str(environment_for(spec, Path(root) if root else project_root(), run))


def free_threaded(spec: str, python: str, run=None) -> bool:
    """Whether the interpreter ``--python`` `spec` names, at `python`, is a free-threaded
    build: a version ending in ``t`` is; any other is asked (`FREE_PROBE`), and one that
    cannot answer is taken for a GIL build."""
    if not is_path(spec) and spec.endswith("t"):
        return True
    try:
        done = (run or subprocess.run)(
            [python, "-c", FREE_PROBE], capture_output=True, text=True, check=False
        )
    except OSError:
        return False
    return done.returncode == 0 and done.stdout.strip() == "1"


def environment(env: dict, spec: str, free: bool = False) -> dict:
    """`env` for a run under ``--python`` `spec`: for a version's environment, where
    pysayme is not installed, pysayme's source first on ``PYTHONPATH``; for a
    free-threaded build (`free`), `GIL_ENV` set to ``0`` over any value of its own."""
    out = {**env, GIL_ENV: "0"} if free else env
    if is_path(spec):
        return out
    ahead = out.get("PYTHONPATH")
    return {**out, "PYTHONPATH": os.pathsep.join(filter(None, [SOURCE, ahead]))}
