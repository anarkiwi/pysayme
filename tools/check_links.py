"""Relative links and anchors in markdown files that point nowhere.

    python tools/check_links.py [FILE_OR_DIR ...]

Defaults to README.md and docs/. Prints each broken link as ``file:line: target`` and
exits 1 if there is any. Anchors follow GitHub's rule: lowercase, spaces to ``-``, and
every character but letters, digits, ``-`` and ``_`` dropped.
"""

import re
import sys
from pathlib import Path

LINK = re.compile(r"\]\(([^)\s]+)\)")
HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")


def slug(heading):
    """GitHub's anchor for a heading's text."""
    text = heading.strip().lower().replace(" ", "-")
    return re.sub(r"[^\w-]", "", text)


def _lines(path):
    """Lines of `path` outside fenced code blocks, with their numbers."""
    fenced = False
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if FENCE.match(line):
            fenced = not fenced
        elif not fenced:
            yield n, line


def anchors(path):
    """Every anchor `path`'s headings define, with GitHub's ``-1`` suffixes."""
    seen, out = {}, set()
    for _, line in _lines(path):
        m = HEADING.match(line)
        if m:
            base = slug(m.group(1))
            k = seen.get(base, 0)
            seen[base] = k + 1
            out.add(f"{base}-{k}" if k else base)
    return out


def broken(path):
    """``(line, target)`` of each relative link in `path` whose file or anchor is
    missing."""
    out = []
    for n, line in _lines(path):
        for target in LINK.findall(line):
            if re.match(r"[a-z]+:", target):
                continue
            name, _, anchor = target.partition("#")
            dest = (path.parent / name).resolve() if name else path.resolve()
            if dest.is_dir():
                dest = dest / "README.md"
            if not dest.exists():
                out.append((n, target))
            elif anchor and dest.suffix == ".md" and anchor not in anchors(dest):
                out.append((n, target))
    return out


def markdown(paths):
    """The markdown files `paths` names, directories searched."""
    for p in map(Path, paths):
        yield from sorted(p.rglob("*.md")) if p.is_dir() else [p]


def main(argv=None):
    args = (sys.argv[1:] if argv is None else argv) or ["README.md", "docs"]
    bad = [(f, n, t) for f in markdown(args) for n, t in broken(f)]
    for f, n, t in bad:
        print(f"{f}:{n}: {t}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
