"""Render peak focus measurements."""

from .trace import plural

RSS_ABSENT = "absent"
IMPORT = "<frozen importlib."


def memory_size(n: int) -> str:
    """Format a peak measurement in binary units."""
    if abs(n) >= 1 << 20:
        return f"{n / (1 << 20):.1f} MiB"
    if abs(n) >= 1 << 10:
        return f"{n / (1 << 10):.1f} KiB"
    return f"{n} B"


def _focus_notes(focus):
    """Which part of the call the measurements cover."""
    out = []
    if focus.get("partial"):
        place = focus.get("sample")
        detail = (
            "largest completed segment"
            if focus.get("segmented")
            else "best completed call"
        )
        if place:
            detail = f"sampled near {place}"
        out.append(
            f"    partial focus ({detail}): {memory_size(focus['excess'])} above entry"
        )
    if not focus.get("repeat", True) and not focus.get("partial"):
        out.append(
            "    focus: the test made no second call at this size; one-time costs may be in it"
        )
    if focus.get("segmented"):
        out.append(
            "    focus paused for Numba compilation; showing the largest measured segment"
        )
    if focus.get("touched"):
        out.append(f"    focus test touched tracemalloc: {', '.join(focus['touched'])}")
    return out


def _live_lines(focus):
    """Compare the displayed snapshot rows with net growth in this focus run."""
    if "sample" in focus:
        return ["    no live allocation snapshot in this checkpoint"]
    out = []
    listed = 0
    for place, deep, size in focus["live"]:
        listed += size
        via = f" -> {deep}" if deep and not deep.startswith(IMPORT) else ""
        out.append(f"    live at the peak: {place}{via}: {memory_size(size)}")
    if "excess" in focus:
        total = focus["excess"]
        detail = f"    focus peak above entry: {memory_size(total)}"
        detail += f" (itemised: {memory_size(listed)})"
        if listed < total:
            detail += f", not itemised: {memory_size(total - listed)}"
        elif listed > total:
            detail += " (live allocations exceed net growth)"
        out.append(detail)
    return out


def focus_lines(focus: dict) -> list[str]:
    """The additional details collected during one focus run."""
    out = _focus_notes(focus) + _live_lines(focus)
    for line, size, workers in focus.get("worker_peaks", ()):
        detail = (
            f"    traced peak while main thread waited at {line}: +{memory_size(size)}"
        )
        if workers:
            count = sum(workers.values())
            functions = ", ".join(
                f"{func} ({n})" for func, n in sorted(workers.items())
            )
            detail += (
                f", {plural(count, 'worker thread')} observed near peak: {functions}"
            )
        out.append(detail)
    for line, name, size in focus["c_peaks"]:
        out.append(f"    peak inside {name}, called at {line}: +{memory_size(size)}")
    if focus.get("rss_peak") is not None:
        label = "sampled peak" if focus.get("rss_sampled") else "peak"
        out.append(f"    {label} resident memory: {memory_size(focus['rss_peak'])}")
    gap = focus.get("untracked", RSS_ABSENT)
    if gap != RSS_ABSENT and gap:
        place = focus.get("untracked_at")
        via = f" near {place}" if place and not place.startswith(IMPORT) else ""
        out.append(
            f"    RSS beyond tracemalloc (untracked estimate): about {memory_size(gap)}{via}"
            " (can include PySayMe and runtime overhead)"
        )
    elif gap == 0 and not focus.get("rss_sampled"):
        out.append("    RSS beyond tracemalloc (untracked estimate): no positive gap")
    for array in focus.get("narrow", ()):
        site = f" at {array['site']}" if array.get("site") else ""
        lo, hi = array["range"]
        out.append(
            f"    narrowable live array{site}: {array['dtype']} -> "
            f"{array['fits']} ({lo}..{hi}), {memory_size(array['bytes'])}"
        )
    for candidate in focus.get("packed_candidates", ()):
        if not (candidate.get("packed") and candidate.get("field")):
            continue
        out.append(
            f"    candidate packed/split arrays: {candidate['packed']} and "
            f"{candidate['field']} ({memory_size(candidate['bytes'])})"
        )
    for candidate in focus.get("repeat_candidates", ()):
        out.append(
            f"    candidate repeat owner at {candidate['site']}: "
            f"{memory_size(candidate['bytes'])}; consider searchsorted on starts/counts"
        )
    return out
