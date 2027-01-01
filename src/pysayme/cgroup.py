"""Linux cgroup v2 memory diagnostics for subprocess runs."""

from pathlib import Path

PROC_SELF = Path("/proc/self")


def _mount_path(field: str) -> Path:
    """Decode the octal escapes Linux uses in mountinfo paths, backslash included."""
    head, *escaped = field.split("\\")
    return Path(head + "".join(chr(int(s[:3], 8)) + s[3:] for s in escaped))


def _events():
    """Locate the unified cgroup relative to each visible cgroup2 mount root."""
    with (PROC_SELF / "cgroup").open(
        encoding="utf-8", errors="surrogateescape"
    ) as groups:
        group = next(
            (Path(line[3:].rstrip("\n")) for line in groups if line.startswith("0::/")),
            None,
        )
    if group is None:
        return
    with (PROC_SELF / "mountinfo").open(
        encoding="utf-8", errors="surrogateescape"
    ) as mounts:
        for line in mounts:
            info, _, filesystem = line.partition(" - ")
            if not filesystem.startswith("cgroup2 "):
                continue
            fields = info.split()
            if len(fields) < 5:
                continue
            root, mount = map(_mount_path, fields[3:5])
            if mount.is_absolute() and group.is_relative_to(root):
                relative = group.relative_to(root)
                if ".." not in relative.parts:
                    yield mount / relative / "memory.events"


def oom_kills() -> int | None:
    """Read this cgroup's cumulative OOM kill count, if the kernel exposes it."""
    try:
        for path in _events():
            try:
                with path.open(encoding="ascii") as events:
                    for line in events:
                        match line.split():
                            case ["oom_kill", count] if count.isdecimal():
                                return int(count)
            except (OSError, ValueError):
                continue
    except (OSError, ValueError):
        return None
    return None
