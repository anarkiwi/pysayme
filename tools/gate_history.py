"""A project as it was before a commit, under that commit's pysayme settings.

    python tools/gate_history.py REPO COMMIT DEST

Writes REPO's tree at COMMIT's first parent into DEST, with the ``[tool.pysayme]``
tables COMMIT's ``pyproject.toml`` has, less its allowlist: what a gate added by
COMMIT saw before COMMIT fixed or allowed anything. Prints the functions the commit
removed or changed, as ``path:qualname``, one per line.
"""

from __future__ import annotations

import argparse
import ast
import io
import subprocess
import sys
import tarfile
from pathlib import Path

from pysayme import extract

TABLE = "[tool.pysayme"
ALLOW = "[tool.pysayme.allow]"


def split(text):
    """(lines outside ``[tool.pysayme]`` tables, lines of those tables but the
    allowlist) of a ``pyproject.toml``'s `text`."""
    rest, tables = [], []
    into = rest
    for line in text.splitlines():
        if line.startswith(ALLOW):
            into = []
        elif line.startswith("["):
            into = tables if line.startswith(TABLE) else rest
        into.append(line)
    return rest, tables


def settings(before, after):
    """`before` (a ``pyproject.toml``'s text) with `after`'s pysayme tables in
    place of its own, and no allowlist."""
    return "\n".join(split(before)[0] + [""] + split(after)[1]) + "\n"


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, check=True
    ).stdout


def bodies(source):
    """{qualname: its source as an AST dump} of the functions in `source`."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    return {
        name: ast.dump(node)
        for name, node, _ in extract.walk_defs(tree)
        if not isinstance(node, ast.ClassDef)
    }


def shown(repo, ref):
    """The text of the file ``commit:path`` names in `repo`, "" when it has none."""
    try:
        return git(repo, "show", ref).decode()
    except subprocess.CalledProcessError:
        return ""


def touched(repo, commit):
    """``path:qualname`` of each function `commit` removed or changed."""
    names = git(repo, "diff", "--name-only", f"{commit}^", commit, "--", "*.py")
    out = []
    for path in names.decode().split():
        was = bodies(shown(repo, f"{commit}^:{path}"))
        now = bodies(shown(repo, f"{commit}:{path}"))
        out += [f"{path}:{name}" for name, dump in was.items() if now.get(name) != dump]
    return sorted(out)


def _member(member, path):
    """`member` as the ``data`` filter passes it, or None for one it refuses (a
    link out of the tree): left out, as the gate reads no such file."""
    try:
        return tarfile.data_filter(member, path)
    except tarfile.FilterError:
        return None


def export(repo, commit, dest):
    """Write `repo`'s tree at `commit`'s parent under `dest`, with `commit`'s
    pysayme settings, as a git repository of its own whose index lists the files
    (the gate reads a project's files from git)."""
    with tarfile.open(fileobj=io.BytesIO(git(repo, "archive", f"{commit}^"))) as tar:
        tar.extractall(dest, filter=_member)
    before = shown(repo, f"{commit}^:pyproject.toml")
    after = shown(repo, f"{commit}:pyproject.toml")
    (Path(dest) / "pyproject.toml").write_text(
        settings(before, after), encoding="utf-8"
    )
    git(dest, "init", "-q")
    git(dest, "add", "-A")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("repo", help="git checkout of the project")
    ap.add_argument("commit", help="the commit that added or changed the gate")
    ap.add_argument("dest", help="directory to write the earlier tree into")
    a = ap.parse_args(argv)
    export(a.repo, a.commit, a.dest)
    print("\n".join(touched(a.repo, a.commit)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
