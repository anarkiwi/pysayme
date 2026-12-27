"""What two pysayme source trees report on one consumer project.

    python tools/compare_reports.py OLD_SRC NEW_SRC PROJECT [--python PY] [--behaviour]
        [--json OUT]

Prints the keys only one tree reports, the allowlist entries each leaves stale, and
the narrowing and unchecked-code notices of a tree that has them. With ``--json``,
writes both trees' reports there as ``{"old": ..., "new": ...}``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

CHILD = """
import json, sys
sys.path.insert(0, sys.argv[1])
from pysayme import config, gate
cfg = config.load_config(sys.argv[2], behaviour=sys.argv[3] == "1" or None)
notes = {k: getattr(gate, k)(cfg) for k in ("narrowings", "unchecked")
         if hasattr(gate, k)}
json.dump({"found": gate.report(cfg), "allow": sorted(cfg.allow),
           "dists": cfg.dists, **notes}, sys.stdout)
"""


def report(src, project, python=sys.executable, behaviour=False):
    """{"found": {key: message}, "allow": [keys], "dists": [names]} of `project`
    from pysayme in source tree `src` (a directory holding ``pysayme/``), run by
    `python` in `project`."""
    pyproject = Path(project, "pyproject.toml")
    args = [python, "-c", CHILD, str(src), str(pyproject), str(int(behaviour))]
    out = subprocess.run(args, cwd=project, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def compare(old, new):
    """{name: sorted keys} of what changes between two reports."""
    allow = set(old["allow"])
    was, now = set(old["found"]), set(new["found"])
    return {
        "dropped": sorted(was - now),
        "added": sorted(now - was),
        "stale before": sorted(allow - was),
        "stale now": sorted(allow - now),
        "dists dropped": sorted(set(old["dists"]) - set(new["dists"])),
        "narrowings without a reason": new.get("narrowings", []),
        "unchecked": new.get("unchecked", []),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("old", help="source tree of the baseline pysayme")
    ap.add_argument("new", help="source tree of the pysayme under test")
    ap.add_argument("project", help="consumer project directory")
    ap.add_argument("--python", default=sys.executable, help="interpreter to use")
    ap.add_argument("--behaviour", action="store_true", help="also probe behaviour")
    ap.add_argument("--json", help="write both reports to this file")
    a = ap.parse_args(argv)
    old, new = (report(src, a.project, a.python, a.behaviour) for src in (a.old, a.new))
    if a.json:
        text = json.dumps({"old": old, "new": new}, indent=1)
        Path(a.json).write_text(text, encoding="utf-8")
    for name, keys in compare(old, new).items():
        print(f"{name} ({len(keys)}):")
        for k in keys:
            print(f"  {k}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
