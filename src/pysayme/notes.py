"""What ``pysayme churn report`` prints: each loaded backend's facts through the policy
(`pysayme.policy`), as advice."""

from __future__ import annotations

from . import arrays, churn, peak, pipeline, policy, trace

#: Entries shown of each list a report ends with.
LISTED = 6


def none_held(rules) -> str:
    return f"pysayme: no call held {rules.min_bytes} bytes beyond its inputs and result"


def report(facts, rules) -> None:
    """Print the sections of every backend whose facts are loaded."""
    backends = facts.backends()
    if "tracemalloc" in backends:
        rows, _ = pipeline.plan(facts, rules)
        for row in rows:
            print("\n".join(peak.report(row, None)))
        peak_notes(facts, rules)
        if not rows:
            print(none_held(rules))
    sections = (
        ("memray", _churn_notes), ("arrays", _array_notes), ("probes", _probe_notes),
        ("process", _process_notes), ("copies", _copy_notes), ("gil", _gil_notes),
    )  # fmt: skip
    for backend, section in sections:
        if backend in backends:
            section(facts, rules)
    if policy.judged_keys(facts):
        _verdict_notes(facts, rules)


def _verdict_notes(facts, rules):
    """The findings a gate fails on (`gate.check_facts`, ``churn verdicts``), with their
    allowlist keys, and the verdicts' notes."""
    found, _, notes = policy.verdict(facts, rules)
    print(
        f"\npysayme: {len(found)} findings a gate fails on (pysayme churn verdicts; each "
        "key in brackets, for [tool.pysayme.allow]):"
    )
    for line in sorted(found.values()):
        print(f"  {line}")
    if notes:
        print("\n" + notes)


def _share(x):
    """A share as a percentage that reads 100% only when it is whole."""
    if x is None:
        return "-"
    return "100%" if x >= 1 else f"{min(100 * x, 99.9):.1f}%"


def _churn_notes(facts, rules):
    """The memray facts through the policy: the lines and functions that churn most."""
    lines = policy.churn_lines(facts, rules)
    print(
        f"\npysayme: the {len(lines)} project lines that allocated the most "
        f"({rules.churn_by}; at least {churn.mb(rules.churn_min_bytes)} on the heap):"
    )
    for r in lines:
        via = f" -> {r['within']}" if r["within"] else ""
        mapped = f", {churn.mb(r['mapped'])} mapped" if r["mapped"] else ""
        print(
            f"  {r['line']}{via} ({r['func']}): {churn.mb(r['volume'])} in "
            f"{r['allocations']} allocations{mapped}, {churn.mb(r['mean'])} each; "
            f"median lifetime: {churn.mb(r['lifetime'] or 0)} allocated meanwhile; "
            f"{_share(r['freed_share'])} freed in its test, {churn.mb(r['outlived'])} "
            f"outlived it; most in {r['test']}"
        )
    funcs = policy.churn_functions(facts, rules)
    what = {
        "self": "allocated the most themselves",
        "inclusive": "allocated the most with their callees",
        "amplification": "allocated the most for their inputs (every call, at least "
        f"{churn.mb(rules.churn_input_floor)} each)",
    }[rules.churn_functions_by]
    print(f"\npysayme: the {len(funcs)} functions that {what}:")
    for r in funcs:
        extra = ""
        if r["amplified"] is not None:
            extra += f", {r['amplified']:.1f}x their inputs"
        if r["recycling"] is not None:
            extra += f", {r['recycling']:.1f}x their peaks summed"
        if extra:
            extra += f" over {r['all_calls']} calls"
        print(
            f"  {r['func']}: {churn.mb(r['self_volume'])} its own, {churn.mb(r['volume'])} "
            f"with callees, in {r['allocations']} allocations{extra}"
        )
    print("\npysayme: allocation volume relative to per-function peak excess:")
    if "tracemalloc" not in facts.backends():
        print("  unavailable: load tracemalloc facts alongside memray facts")
    else:
        temporary = policy.temporary_churn(facts, rules)
        if not temporary:
            print("  no comparable functions met the allocation volume threshold")
        for r in temporary:
            at = (
                f"; largest site {r['site']} ({churn.mb(r['site_volume'])})"
                if r["site"]
                else ""
            )
            print(
                f"  {r['func']}: {r['temporary_ratio']:.1f}x volume over peak excess "
                f"({churn.mb(r['self_volume'])} / {churn.mb(r['max'])}){at}; candidate signal"
            )
    untracked = [t for t in facts.tests.values() if not t.get("tracked")]
    if untracked:
        print(f"\npysayme: {len(untracked)} tests could not be tracked:")
        for t in untracked[:LISTED]:
            print(f"  {t['test']}: {t.get('why', '?')}")


def _array_notes(facts, rules):
    """The arrays backend's facts through the policy (advice)."""
    found = policy.returned_arrays(facts, rules)
    floor = churn.mb(rules.arrays_min_bytes)

    def named(r):
        return policy.output_name(r["func"], r["index"])

    print(
        f"\npysayme: {len(found['narrow'])} returned arrays (at least {floor}) whose "
        "values always fit a narrower dtype:"
    )
    for r in found["narrow"]:
        most = r["distinct"]
        most = f"over {arrays.DISTINCT_MAX}" if most > arrays.DISTINCT_MAX else most
        print(
            f"  {named(r)}: {r['dtype']} holds values that fit {r['fits']} "
            f"(from {r['min']} to {r['max']}; {most} distinct in a call at most), "
            f"up to {churn.mb(r['bytes'].high)}, {trace.plural(r['calls'], 'call')}"
        )
    print(
        f"\npysayme: {len(found['constant'])} returned arrays (at least {floor}) "
        "repeated along an axis on every call (a broadcast made real):"
    )
    for r in found["constant"]:
        axes = ", ".join(map(str, r["constant_axes"])) or "every"
        print(
            f"  {named(r)}: {r['dtype']}, axes {axes}, up to "
            f"{churn.mb(r['bytes'].high)}, {trace.plural(r['calls'], 'call')}"
        )
    print(
        f"\npysayme: {len(found['replicas'])} returned arrays (at least {floor}) equal "
        "to a live array returned earlier, in other memory:"
    )
    for r in found["replicas"]:
        print(
            f"  {named(r)} repeats {r['held']}: {trace.plural(r['count'], 'time')}, up to "
            f"{churn.mb(r['bytes'])}"
        )
    print(
        f"\npysayme: {len(found['retained'])} returned views alone held a buffer at "
        f"least {rules.arrays_retain_ratio:g}x their size:"
    )
    for r in found["retained"]:
        print(
            f"  {r['func']}{r['where']}: {churn.mb(r['view'])} of "
            f"{churn.mb(r['root'])}, {churn.mb(r['drag'])} held for nothing over "
            f"{trace.plural(r['held'], 'check')} (last in {r['test']})"
        )


def _probe_notes(facts, rules):
    """The probes backend's facts through the policy (advice)."""
    found = policy.probe_outcomes(facts, rules)
    floor = churn.mb(rules.probes_min_bytes)

    def named(r):
        shape = "x".join(map(str, r["shape"]))
        name = policy.output_name(r["func"], r["index"])
        return f"{name} ({r['dtype']} {shape}, up to {churn.mb(r['bytes'])})"

    print(
        f"\npysayme: {len(found['void'])} returned arrays (at least {floor}) that "
        "changed nothing downstream under every fill (NaN, zero, huge, a comb):"
    )
    for r in found["void"]:
        print(f"  {named(r)}: in {trace.plural(r['tests'], 'test')}")
    print(
        f"\npysayme: {len(found['partial'])} halves of returned arrays (at least "
        f"{floor}) that changed nothing downstream under every fill:"
    )
    for r in found["partial"]:
        axis, half = r["half"].split(":")
        which = "first" if half == "lo" else "second"
        print(
            f"  {named(r)}: the {which} half along axis {axis}, in "
            f"{trace.plural(r['tests'], 'test')}"
        )
    print(
        f"\npysayme: {len(found['precision'])} returned arrays (at least {floor}) "
        "rounded through float32 (complex64) with every non-float value downstream and "
        "the outcome the same (the tests ask no more; that may be their blind spot):"
    )
    for r in found["precision"]:
        print(f"  {named(r)}: in {trace.plural(r['tests'], 'test')}")
    if found["skipped"]:
        print(f"\npysayme: {len(found['skipped'])} inconclusive probes:")
        for r in found["skipped"][:LISTED]:
            target = f" {r['func']}{churn.position(r['index'])}" if "func" in r else ""
            site = f" at {r['site']}" if r.get("site") else ""
            destination = f" -> {r['destination']!r}" if "destination" in r else ""
            hint = ""
            if r.get("import_write") and not r.get("warmup"):
                hint = " (try --probe-warmup)"
            print(f"  {r['test']}{target}: {r['why']}{site}{destination}{hint}")


def size(n):
    return n if isinstance(n, str) else churn.mb(n)


def _process_notes(facts, rules):
    """The process backend's facts through the policy (advice), with memray's view of
    the same tests where it was loaded."""
    rows = policy.process_tests(facts, rules)
    print(
        f"\npysayme: the {len(rows)} tests with the most {rules.process_by} (process "
        "counters, every thread):"
    )
    for r in rows:
        malloc = r["malloc"]
        arena = ""
        if isinstance(malloc, dict):
            free = malloc["free"] / malloc["arena"] if malloc["arena"] else 0
            arena = (
                f"; malloc arena {churn.mb(malloc['arena'])} ({_share(free)} free), "
                f"grown {size(malloc['arena_grown'])}"
            )
        seen = r["memray"]
        memray = ""
        if seen and seen.get("tracked"):
            memray = (
                f"; memray: {churn.mb(seen['volume'])} allocated, peak "
                f"{churn.mb(seen['peak'])}"
            )
        print(
            f"  {r['test']}: resident {size(r['rss_start'])} -> "
            f"{size(r['rss_end'])}, high-water {size(r['rss_peak'])}; "
            f"{r['minor_faults']} minor and {r['major_faults']} major page faults"
            f"{arena}{memray}"
        )


def _copy_notes(facts, rules):
    """The copies backend's facts through the policy (advice)."""
    rows = policy.copy_lines(facts, rules)
    print(
        f"\npysayme: the {len(rows)} project lines whose copies and dtype conversions "
        f"left the most bytes held (at least {churn.mb(rules.copies_min_bytes)}):"
    )
    for r in rows:
        memray = ""
        if r["volume"] is not None:
            memray = f"; memray: {churn.mb(r['volume'])} allocated at the line"
        print(
            f"  {r['line']} ({r['func']}): {churn.mb(r['copied'])} in "
            f"{trace.plural(r['calls'], 'call')}{memray}"
        )
        for c in r["copies"][:3]:
            none = f", {c['none']} copied nothing" if c["none"] else ""
            print(
                f"    {c['callable']} {c['from']} -> {c['to']}: "
                f"{churn.mb(c['copied'])} in {trace.plural(c['calls'], 'call')}{none}"
            )


def ms(seconds) -> str:
    """Seconds as milliseconds, or ``absent``."""
    return seconds if isinstance(seconds, str) else f"{seconds * 1e3:.0f} ms"


def _gil_notes(facts, rules):
    """The gil backend's facts through the policy (advice)."""
    heads = [h for h in facts.headers if h.get("backend") == "gil"]
    without = [h for h in heads if not h.get("gil_enabled", True)]
    if without:
        print(
            f"\npysayme: {len(without)} of {len(heads)} processes ran without a GIL: "
            "no stalls to measure there"
        )
    print(f"\npysayme: the gil facts' samplers: {_samplers(heads)}")
    beats = [h for h in heads if "threshold" in h]
    if beats:
        _gil_stall_notes(facts, rules, max(h["threshold"] for h in beats))
    _gil_wait_notes(facts, rules, [h["sample"] for h in heads if "sample" in h])
    if facts.gils and facts.gil_free:
        _gil_cost_notes(facts, rules, heads)


#: What each sampler's waits are, as the report says.
SAMPLED_BY = {
    "heartbeat": "a thread in the test process; its waits are a lower bound",
    "py-spy": "py-spy and /proc, outside the test process",
}


def _samplers(heads) -> str:
    """Each sampler of the gil backend's headers, with what its waits are."""
    names = sorted({h.get("sampler", "heartbeat") for h in heads})
    return "; ".join(f"{n} ({SAMPLED_BY.get(n, 'unknown')})" for n in names)


def _gil_stall_notes(facts, rules, threshold):
    """The tests and lines the heartbeat found the GIL held on."""
    floor = rules.gil_min_ms / 1e3
    rows = policy.gil_tests(facts, rules)
    print(
        f"\npysayme: the {len(rows)} tests that waited longest on a held GIL (stalls "
        f"over {ms(threshold)}; at least {ms(floor)} in all):"
    )
    for r in rows:
        contended = ""
        if r.get("contended"):
            contended = (
                f"; {ms(r['contended_stalled'])} more in "
                f"{trace.plural(r['contended'], 'stall')} threads contended for"
            )
        print(
            f"  {r['test']}: {ms(r['stalled'])} stalled in "
            f"{trace.plural(r['stalls'], 'stall')}, longest {ms(r['max_stall'])}, of "
            f"{ms(r['wall'])}; up to {trace.plural(r['threads'], 'thread')}{contended}"
        )
    rows = policy.gil_sites(facts, rules)
    print(
        f"\npysayme: the {len(rows)} lines threads were on when the GIL came back "
        f"(at least {ms(floor)} in all):"
    )
    for r in rows:
        where = "" if r["project"] else " (not project code)"
        most = max(r["tests"], key=r["tests"].get)
        print(
            f"  {r['line']}{where}: {ms(r['stalled'])} in "
            f"{trace.plural(r['count'], 'stall')}, longest {ms(r['max_stall'])}; "
            f"most in {most}"
        )
        if r["source"]:
            print(f"    {r['source']}")


def _gil_wait_notes(facts, rules, samples):
    """The tests whose threads queued behind the GIL, and the lines they queued on."""
    if not samples:
        return
    floor = rules.gil_min_ms / 1e3
    rows = policy.gil_waiting(facts, rules)
    print(
        f"\npysayme: the {len(rows)} tests whose threads queued behind the GIL longest "
        f"(sampled every {ms(max(samples))}; at least {ms(floor)} of thread time):"
    )
    for r in rows:
        share = r["serialized"] / r["wall"] if r["wall"] > 0 else None
        print(
            f"  {r['test']}: {ms(r['gil_waiting'])} waiting for the GIL over "
            f"{ms(r['wall'])}; up to {trace.plural(r['threads'], 'thread')}, parallelism "
            f"{r['parallelism']:.2f}, serialized {_share(share)} of the time"
        )
    rows = policy.gil_wait_sites(facts, rules)
    print(
        f"\npysayme: the {len(rows)} lines threads waited for the GIL on (at least "
        f"{ms(floor)} in all):"
    )
    for r in rows:
        where = "" if r["project"] else " (not project code)"
        most = max(r["tests"], key=r["tests"].get)
        print(
            f"  {r['line']}{where}: {ms(r['waited'])} in "
            f"{trace.plural(r['samples'], 'sample')}; most in {most}"
        )
        if r["source"]:
            print(f"    {r['source']}")


def _interpreters(heads, free: bool) -> str:
    """The Pythons (version and executable) of the gil backend's headers of a
    free-threaded build (`free`) or not."""
    seen = sorted(
        {f"{h['python']['version']} at {h['python']['executable']}"
         for h in heads if "python" in h and bool(h.get("free_threaded")) == free}
    )  # fmt: skip
    return ", ".join(seen) or "unrecorded"


def _gil_cost_notes(facts, rules, heads):
    """Each test's wall time with the GIL and on a free-threaded build without it."""
    rows, apart = policy.gil_cost(facts, rules)
    print(
        f"\npysayme: what the GIL costs: the {len(rows)} tests that saved the most wall "
        f"time without it (with: {_interpreters(heads, False)}; without: "
        f"{_interpreters(heads, True)}):"
    )
    for r in rows:
        ratio = "-" if r["ratio"] is None else f"{r['ratio']:.2f}x"
        waiting = ""
        if churn.number(r["gil_waiting"]) is not None:
            share = r["serialized"] / r["with_gil"] if r["with_gil"] > 0 else None
            waiting = (
                f"; with it, {ms(r['gil_waiting'])} waiting for it, serialized "
                f"{_share(share)} of the time"
            )
        print(
            f"  {r['test']}: {ms(r['with_gil'])} with the GIL, {ms(r['without'])} "
            f"without ({ratio}, {ms(r['saved'])} saved){waiting}"
        )
    if apart:
        print(f"\npysayme: {len(apart)} tests not compared:")
        for r in apart[: rules.gil_top or None]:
            print(f"  {r['test']}: {r['why']}")


def peak_notes(facts, rules):
    """The one-time costs left out, and the tests that drove tracemalloc themselves."""
    once = policy.once(facts, rules)
    if once:
        print(
            f"\npysayme: {len(once)} functions' first calls at an input size held more "
            "than a later call as large (a cache filled, a plan made, an import): "
            "one-time costs, left out of the ranking:"
        )
        for row in once[:LISTED]:
            print(
                f"  {row['func']}: up to {peak.memory_size(row['once_bytes'])} "
                f"({row['once_test']})"
            )
    tests = policy.touched(facts)
    if tests:
        print(
            f"\npysayme: {len(tests)} tests drove tracemalloc themselves; a stop or "
            "clear left their calls open at the time out:"
        )
        for r in tests[:LISTED]:
            print(f"  {r['test']}: {', '.join(r['did'])}")
