"""Command line: ``pysayme check`` (the gate) and ``pysayme rank`` (semantic leads)."""

from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import tempfile
import time

from . import (
    __version__,
    advise,
    allocs,
    arrays,
    churn,
    copies,
    floor as xla,
    gate,
    peak,
    policy,
    probes,
    process,
    semantic,
    sources,
    trace,
    vectorize,
    workers,
)
from .config import load_config

COMMANDS = ("check", "rank", "vectorize", "advise", "peak", "churn")
#: Entries shown of each list a report ends with.
LISTED = 6
NO_NOISE = " (no noise estimate: churn collect --repeat 2 makes one)"


def _none_held(rules) -> str:
    return f"pysayme: no call held {rules.min_bytes} bytes beyond its inputs and result"


def _common(p):
    p.add_argument("--config", default="pyproject.toml", help="pyproject.toml to read")
    p.add_argument("--dist", nargs="+", dest="dists", help="installed distributions")
    p.add_argument("--jobs", type=int, help="indexing processes (default: all CPUs)")
    p.add_argument(
        "--no-introspect",
        dest="introspect",
        action="store_false",
        default=None,
        help="do not import dependencies to find their public names",
    )
    p.add_argument("roots", nargs="*", help="project directories or files")


def _ranking(p):
    """The default policy's settings a command line can override (`policy.Policy`)."""
    p.add_argument("--policy", help="a TOML file of policy settings")
    p.add_argument("--top", type=int, help="calls to rank (0: all; default 10)")
    p.add_argument(
        "--min-bytes",
        type=int,
        help=f"smallest excess recorded and ranked (default {policy.MIN_BYTES})",
    )
    p.add_argument(
        "--by",
        choices=policy.RANKS,
        help="rank by what a call held beyond its inputs and result for their size "
        "(ratio, the default) or in bytes",
    )


def _churn(sub):
    c = sub.add_parser(
        "churn",
        help="collect memory facts from a test run, or judge saved ones with a policy",
    )
    c.set_defaults(introspect=None, roots=None)
    verbs = c.add_subparsers(dest="verb", required=True)
    r = verbs.add_parser(
        "report", help="the policy's ranking and notes, from facts files (runs no test)"
    )
    _ranking(r)
    r.add_argument(
        "--churn-by", choices=policy.CHURN, help="rank lines by (default volume)"
    )
    r.add_argument(
        "--churn-functions-by",
        choices=policy.FUNCTIONS_BY,
        help="rank functions by their own volume, with callees, or for their inputs "
        "(default self)",
    )
    r.add_argument("--churn-top", type=int, help="lines and functions to rank by churn")
    r.add_argument(
        "--process-by",
        choices=policy.PROCESS_BY,
        help="rank tests' process counters by (default rss_growth)",
    )
    r.add_argument("facts", nargs="+", help="facts files (pysayme churn collect)")
    d = verbs.add_parser(
        "diff",
        help="per-measure deltas between two facts files, as JSON lines (runs no test)",
    )
    d.add_argument("before", help="the facts of the run compared with")
    d.add_argument("after", help="the facts of the run compared")
    d.add_argument("--out", help="write the deltas here, not to stdout")
    d.add_argument(
        "--all", action="store_true", help="every measure, not only those that changed"
    )
    t = verbs.add_parser(
        "gate",
        help="fail (exit 1) on measures that grew past the policy's limits between two "
        "facts files, outside run-to-run noise (runs no test)",
    )
    t.add_argument("--policy", help="a TOML file of policy settings")
    t.add_argument(
        "--ratio", type=float, help=f"least growth ratio (default {policy.GATE_RATIO})"
    )
    t.add_argument(
        "--min-bytes",
        type=int,
        help=f"least growth of a measure in bytes (default {policy.GATE_MIN_BYTES})",
    )
    t.add_argument(
        "--min-count",
        type=int,
        help=f"least growth of a measure that counts (default {policy.GATE_MIN_COUNT})",
    )
    t.add_argument(
        "--deltas", help="judge the delta rows churn diff wrote here, not two files"
    )
    t.add_argument("facts", nargs="*", help="the facts before and after (two files)")
    g = verbs.add_parser("collect", help="run the tests and write their memory facts")
    g.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="run the tests this many times; keep the first run's facts and each "
        "measure's spread over all of them (a noise estimate for churn diff)",
    )
    g.add_argument(
        "--backend",
        choices=tuple(BACKENDS),
        default="tracemalloc",
        help="tracemalloc: each call's peak (the peak survey); memray: every "
        "allocation's volume and lifetime, by line (needs pysayme[churn]); arrays: "
        "what the arrays project functions return hold (dtype, values, views, "
        "replicas); probes: what changing a returned array changes downstream (each "
        "test rerun in forked children); process: each test's page faults, resident "
        "high-water mark and malloc arena; copies: the bytes numpy's copying and "
        "converting calls left held, and their dtypes, by project line",
    )
    g.add_argument("--facts", required=True, help="the facts file to write")
    g.add_argument(
        "--append", action="store_true", help="add to the facts file, not replace it"
    )
    g.add_argument(
        "--min-bytes",
        type=int,
        help="tracemalloc: the smallest excess a call record is kept for; arrays: "
        f"the smallest array measured (default {arrays.MIN_BYTES}); probes: the "
        f"smallest array probed (default {probes.MIN_BYTES})",
    )
    g.add_argument(
        "--no-children",
        action="store_true",
        help="measure the test processes alone, not the worker processes tests start "
        "(DataLoader, multiprocessing; PYSAYME_CHILDREN=0)",
    )
    g.add_argument("--native", action="store_true", help="memray: native stacks too")
    g.add_argument("--keep-captures", help="memray: keep each test's capture here")
    g.add_argument("pytest_args", nargs="*", help="arguments for pytest (after --)")


def _runners(sub):
    """``pysayme peak``: run the tests, rank calls by peak memory."""
    k = sub.add_parser(
        "peak",
        help="rank project calls by memory held beyond their inputs and result, and "
        "name the lines (in dependencies too) that held it (advice; never fails)",
    )
    k.add_argument("--config", default="pyproject.toml", help="pyproject.toml to read")
    k.set_defaults(introspect=None, roots=None)
    _ranking(k)
    k.add_argument(
        "--facts", help="keep the facts file here (pysayme churn report reads it)"
    )
    k.add_argument("--no-focus", action="store_true", help="rank only, run no focus")
    k.add_argument(
        "--floor",
        action="store_true",
        help="also say whether each ranked function would lower through XLA (jax.numpy): "
        "a static coverage check, no floor is measured",
    )
    k.add_argument("pytest_args", nargs="*", help="arguments for pytest (after --)")


def parser():
    ap = argparse.ArgumentParser(
        prog="pysayme",
        description="Find project code that duplicates its dependencies' code.",
    )
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="report duplicates; exit 1 if any are new")
    _common(c)
    c.add_argument("--copy", type=float, help="Jaccard threshold for a copy")
    c.add_argument("--inlined", type=float, help="containment threshold for inlining")
    c.add_argument("--private", action="store_true", default=None)
    c.add_argument("--no-cache", dest="cache", action="store_false", default=None)
    c.add_argument(
        "--no-self",
        dest="self_join",
        action="store_false",
        default=None,
        help="do not report duplicates within the project",
    )
    c.add_argument(
        "--behaviour",
        action="store_true",
        default=None,
        help="also run functions to find ones behaving like library callables",
    )
    c.add_argument(
        "--vectorize",
        action="store_true",
        default=None,
        help="also report pure-Python loops that numpy would do faster",
    )
    c.add_argument(
        "--trace",
        action="store_true",
        default=None,
        help="also run the tests traced and fail on computation repeated on "
        "identical input (also on with trace = true)",
    )
    c.add_argument("--all", action="store_true", help="include allowlisted matches")
    d = sub.add_parser("advise", help="rank loops worth refactoring (never fails)")
    _common(d)
    d.add_argument("--top", type=int, default=20, help="items to show (0: all)")
    d.add_argument(
        "--min-score", type=float, default=10.0, help="decibel-style score floor"
    )
    d.add_argument("--kind", nargs="+", help="only these kinds, e.g. PARALLEL JIT")
    d.add_argument(
        "--profile",
        help="pstats file (python -m cProfile -o out.prof ...): rank by measured time",
    )
    d.add_argument(
        "--include-unprofiled",
        action="store_true",
        help="with --profile, also list functions it never saw run (score 0)",
    )
    d.add_argument(
        "--min-trip", type=int, help="smallest literal loop length considered"
    )
    v = sub.add_parser("vectorize", help="report loops that numpy should replace")
    _common(v)
    v.add_argument("--likely", action="store_true", help="include unproved matches")
    v.add_argument("--min-trip", type=int, help="smallest literal loop length reported")
    v.add_argument("--all", action="store_true", help="include allowlisted matches")
    r = sub.add_parser("rank", help="rank library look-alikes of project functions")
    _common(r)
    r.add_argument("--depth", type=int, default=2, help="library call depth")
    r.add_argument("--top", type=int, default=3)
    r.add_argument("--min-score", type=float, default=0.3)
    _runners(sub)
    _churn(sub)
    return ap


def _advise(a):
    cfg = load_config(a.config, roots=a.roots or None, vectorize_min_trip=a.min_trip)
    files = sources.project_files(cfg.roots, cfg.base, cfg.exclude)
    prof = None
    if a.profile:
        try:
            prof = advise.Profile(a.profile)
        except (OSError, EOFError, TypeError, ValueError) as err:
            print(f"pysayme: cannot read profile {a.profile}: {err}", file=sys.stderr)
            return 2
    found = advise.advise(
        files, cfg, a.top, a.min_score, tuple(a.kind or ()), prof, a.include_unprofiled
    )
    for i, item in enumerate(found, 1):
        print(f"{i:3d}. {item}")
    if not found:
        print("pysayme: nothing worth refactoring at this score")
    return 0


_SPREAD = frozenset(("-n", "--numprocesses", "-m", "-k", "--dist", "--maxprocesses"))


_VALUED = frozenset(
    """-p -o -W -c -r --tb --rootdir --confcutdir --basetemp --import-mode
    --override-ini --deselect --ignore --ignore-glob --cov --cov-report --durations
    --maxfail --timeout --log-level""".split()
)


def _flags(args):
    """`args` without test paths and without the options that select or spread tests."""
    out, skip, keep = [], False, False
    for arg in args:
        if skip:
            skip = False
        elif keep:
            out.append(arg)
            keep = False
        elif arg in _SPREAD:
            skip = True
        elif arg.split("=", 1)[0] in _SPREAD or not arg.startswith("-"):
            continue
        else:
            out.append(arg)
            keep = arg in _VALUED
    return out


def _policy(a) -> policy.Policy:
    """The policy file's settings (or the defaults), overridden by the command line."""
    return policy.read_policy(a.policy).but(
        top=a.top,
        min_bytes=a.min_bytes,
        by=a.by,
        churn_by=getattr(a, "churn_by", None),
        churn_top=getattr(a, "churn_top", None),
        churn_functions_by=getattr(a, "churn_functions_by", None),
        process_by=getattr(a, "process_by", None),
    )


def _peak(a):
    rules = _policy(a)
    with tempfile.TemporaryDirectory() as tmp:
        survey = a.facts or os.path.join(tmp, "survey.jsonl")
        if a.facts and os.path.exists(a.facts):
            os.remove(a.facts)  # the facts of this run only
        env = _env(peak, survey, rules.min_bytes)
        _pytest(peak.__name__, a.pytest_args, env)
        facts = churn.load(survey)
        rows = policy.ranked(facts, rules)
        flags = _flags(a.pytest_args)
        listed = {row["func"] for row in rows}
        lowers = _lowers(a, listed)
        for at, row in enumerate(rows):
            focus = None
            inside = row.get("within") in listed  # that call's focus says it
            if not a.no_focus and not inside and row.get("test", "-") != "-":
                out = os.path.join(tmp, f"focus{at}.jsonl")
                run_env = {
                    **env,
                    peak.ENV: out,
                    peak.FOCUS: row["func"],
                    peak.GIVEN: str(row["given"]),
                }
                _pytest(
                    peak.__name__, [*flags, "-q", row["test"]], run_env,
                    capture_output=True,
                )  # fmt: skip
                got = churn.read_records(out)
                focus = got[0] if got else None
            print("\n".join(peak.report(row, focus)))
            if row["func"] in lowers:
                why = lowers[row["func"]]
                print(f"    XLA floor: {'lowers' if not why else 'refused: ' + why}")
    _peak_notes(facts, rules)
    if lowers:
        good = sum(1 for why in lowers.values() if not why)
        print(
            f"pysayme: {good} of {len(lowers)} ranked functions would lower through XLA"
        )
    if not rows:
        print(_none_held(rules))
    return 0


def _lowers(a, funcs) -> dict:
    """With ``--floor``: `floor.coverage` of the ranked functions, imported from the
    working directory as the tests import them."""
    if not a.floor or not funcs:
        return {}
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    return xla.coverage(sorted(funcs), load_config(a.config))


def _churn_cmd(a):
    return {
        "collect": _churn_collect, "diff": _churn_diff, "gate": _churn_gate
    }.get(a.verb, _churn_report)(a)  # fmt: skip


#: ``churn collect --backend``: name -> (the module that runs it, the floor its
#: ``<ENV>_MIN_BYTES`` defaults to, None for a backend that takes no floor).
BACKENDS = {
    "tracemalloc": (peak, policy.MIN_BYTES), "memray": (allocs, None),
    "arrays": (arrays, arrays.MIN_BYTES), "probes": (probes, probes.MIN_BYTES),
    "process": (process, None), "copies": (copies, None),
}  # fmt: skip


def _pytest(plugin: str, args, env: dict, **kwargs):
    """Run pytest with the pysayme `plugin` module loaded, in a process of its own."""
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", plugin, *args],
        env=env,
        check=False,
        **kwargs,
    )


def _env(module, path: str, floor) -> dict:
    """This process's environment with backend `module` writing its facts to `path`, its
    floor at `floor` (None: its own), and a tracemalloc run the survey, never a focus.
    """
    env = {**os.environ, module.ENV: path}
    if floor is not None:
        env[churn.floor_env(module.ENV)] = str(floor)
    if module is peak:
        env.pop(peak.FOCUS, None)
    return env


def _backend(a, path):
    """The environment and plugin that run backend `a.backend` into the facts at `path`."""
    module, floor = BACKENDS[a.backend]
    if floor is not None and a.min_bytes is not None:
        floor = a.min_bytes
    env = _env(module, os.path.abspath(path), floor)
    if a.no_children:
        env[workers.FOLLOW] = "0"
    if module is allocs:
        if a.native:
            env[allocs.NATIVE] = "1"
        if a.keep_captures:
            env[allocs.KEEP] = os.path.abspath(a.keep_captures)
    return env, module.__name__


def _churn_collect(a):
    """``pysayme churn collect``: run the tests with a backend writing facts; with
    ``--repeat N``, N times, keeping the first run's facts and the spread of every measure
    over all N (`churn.noise`)."""
    if os.path.exists(a.facts) and not a.append:
        os.remove(a.facts)
    repeat = max(a.repeat, 1)
    with tempfile.TemporaryDirectory() as tmp:
        paths = [a.facts] if repeat == 1 else [
            os.path.join(tmp, f"run{at}.jsonl") for at in range(repeat)
        ]  # fmt: skip
        for path in paths:
            env, plugin = _backend(a, path)
            done = _pytest(plugin, a.pytest_args, env)
        if repeat > 1:
            runs = [churn.load(path) for path in paths]
            with open(paths[0], encoding="utf-8") as first:
                text = first.read()
            with open(a.facts, "a", encoding="utf-8") as out:
                out.write(text)
            churn.append(a.facts, churn.noise(runs))
    facts = churn.load(a.facts)
    print(
        f"pysayme: {a.facts}: {len(facts.headers)} processes, {len(facts.funcs)} "
        f"functions surveyed, {len(facts.sites)} allocation sites, {len(facts.tests)} "
        f"tests, {len(facts.arrays)} returned arrays, {len(facts.probes)} probes, "
        f"{len(facts.copies)} copy sites, {len(facts.workers)} worker processes, "
        f"{len(facts.noise)} noisy measures over "
        f"{facts.noise_runs} runs (pytest exited {done.returncode})"
    )
    return 0 if facts.headers else 2


def _pair(paths):
    """The facts of the two files `paths`, or None, said on stderr, where one has none."""
    pair = tuple(churn.load(one) for one in paths)
    for path, facts in zip(paths, pair):
        if not facts.headers:
            print(f"pysayme: no facts in {path}", file=sys.stderr)
            return None
    return pair


def _churn_diff(a):
    """``pysayme churn diff A B``: per-measure deltas, as facts; never fails a build."""
    pair = _pair((a.before, a.after))
    if pair is None:
        return 2
    rows = churn.diff(*pair, everything=a.all)
    text = "".join(json.dumps(row) + "\n" for row in rows)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as out:
            out.write(text)
    else:
        sys.stdout.write(text)
    changed = [r for r in rows if r["delta"]]
    quiet = sum(1 for r in changed if r["within_noise"])
    known = any(r["noise"] is not None for r in rows)
    print(
        f"pysayme: {len(changed)} measures changed"
        + (f", {quiet} of them within run-to-run noise" if known else NO_NOISE),
        file=sys.stderr,
    )  # fmt: skip
    return 0


def _churn_gate(a):
    """``pysayme churn gate A B`` (or ``--deltas``): the regressions among the deltas
    (`policy.regressions`); exit 1 on any, 2 without facts or deltas to judge."""
    rules = policy.read_policy(a.policy).but(
        gate_ratio=a.ratio, gate_min_bytes=a.min_bytes, gate_min_count=a.min_count
    )
    if a.deltas and not a.facts:
        with open(a.deltas, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    elif len(a.facts) == 2 and not a.deltas:
        pair = _pair(a.facts)
        if pair is None:
            return 2
        rows = churn.diff(*pair)
    else:
        print("pysayme: churn gate takes two facts files or --deltas", file=sys.stderr)
        return 2
    found = policy.regressions(rows, rules)

    def shown(metric, n):
        return (
            "-" if n is None else str(n) if metric in churn.COUNT_METRICS else _size(n)
        )

    for r in found:
        grown = "new" if r["ratio"] is None else f"{r['ratio']:.2f}x"
        noise = (
            "" if r["noise"] is None else f", noise {shown(r['metric'], r['noise'])}"
        )
        print(
            f"  {r['key']} {r['metric']}: {shown(r['metric'], r['a'])} -> "
            f"{shown(r['metric'], r['b'])} (+{shown(r['metric'], r['delta'])}, {grown}"
            f"{noise}; limits {r['limit_ratio']:g}x and "
            f"{shown(r['metric'], r['limit_floor'])})"
        )
    known = any(r["noise"] is not None for r in rows)
    print(
        f"pysayme: {len(found)} regressions among {len(rows)} deltas"
        + ("" if known else NO_NOISE),
        file=sys.stderr,
    )
    return 1 if found else 0


def _churn_report(a):
    """``pysayme churn report``: the policy over saved facts; no test runs."""
    rules = _policy(a)
    facts = churn.load(a.facts)
    if not facts.headers:
        print("pysayme: no facts in " + ", ".join(a.facts), file=sys.stderr)
        return 2
    backends = facts.backends()
    if "tracemalloc" in backends:
        rows = policy.ranked(facts, rules)
        for row in rows:
            print("\n".join(peak.report(row, None)))
        _peak_notes(facts, rules)
        if not rows:
            print(_none_held(rules))
    if "memray" in backends:
        _churn_notes(facts, rules)
    if "arrays" in backends:
        _array_notes(facts, rules)
    if "probes" in backends:
        _probe_notes(facts, rules)
    if "process" in backends:
        _process_notes(facts, rules)
    if "copies" in backends:
        _copy_notes(facts, rules)
    if policy.judged_keys(facts):
        _verdict_notes(facts, rules)
    return 0


def _verdict_notes(facts, rules):
    """The findings a gate fails on (`gate.check_facts`), with their allowlist keys, and
    the verdicts' notes."""
    found, _, notes = policy.verdict(facts, rules)
    print(
        f"\npysayme: {len(found)} findings a gate fails on (gate.check_facts; each key "
        "in brackets, for [tool.pysayme.allow]):"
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
        print(f"\npysayme: {len(found['skipped'])} tests not probed:")
        for r in found["skipped"][:LISTED]:
            print(f"  {r['test']}: {r['why']}")


def _size(n):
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
                f"grown {_size(malloc['arena_grown'])}"
            )
        seen = r["memray"]
        memray = ""
        if seen and seen.get("tracked"):
            memray = (
                f"; memray: {churn.mb(seen['volume'])} allocated, peak "
                f"{churn.mb(seen['peak'])}"
            )
        print(
            f"  {r['test']}: resident {_size(r['rss_start'])} -> "
            f"{_size(r['rss_end'])}, high-water {_size(r['rss_peak'])}; "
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


def _peak_notes(facts, rules):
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
                f"  {row['func']}: up to {churn.mb(row['once_bytes'])} "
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


def _vectorize(a):
    over = {
        "vectorize": True,
        "vectorize_min_trip": a.min_trip,
        "vectorize_confidence": "likely" if a.likely else None,
    }
    cfg = load_config(a.config, roots=a.roots or None, **over)
    files = sources.project_files(cfg.roots, cfg.base, cfg.exclude)
    found = {k: str(f) for k, f in vectorize.find(files, cfg).items()}
    result = gate.check(cfg, found)
    for line in sorted((result.found if a.all else result.new).values()):
        print(line)
    if result.new:
        print("\n" + gate.VECTORIZE_HOW)
    problems = str(result.problems())
    if problems:
        print(problems)
    return 0 if result.ok else 1


#: Lines of a traced run's output shown when it could not be judged.
TAIL = 40
#: Failed or errored tests of a traced run named.
NAMED = 20


def trace_command(cfg, result):
    """The pytest command that traces `cfg`'s tests and writes the judgement to
    `result`. pysayme's plugin is loaded by module, so a project that turns it off
    by name in its addopts is still traced."""
    return [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "no:pysayme",
        "-p",
        "pysayme.plugin",
        "-p",
        "no:randomly",
        "--pysayme-trace-only",
        "--pysayme-trace-result",
        result,
        *cfg.trace_pytest_args,
    ]


def _run(command, cwd):
    """(exit code, last TAIL lines) of `command`, its output streamed to stderr."""
    tail = collections.deque(maxlen=TAIL)
    with subprocess.Popen(
        command,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as proc:
        for line in proc.stdout:
            sys.stderr.write(line)
            tail.append(line)
    return proc.returncode, "".join(tail)


def traced(cfg):
    """The judgement of `cfg`'s tests run traced, as written by the plugin: a dict
    with ``result`` (a gate.Result), ``passed``, ``failed`` and ``errors``; None when
    pytest wrote none."""
    with tempfile.TemporaryDirectory(prefix="pysayme-trace-") as tmp:
        path = os.path.join(tmp, "result.json")
        command = trace_command(cfg, path)
        print(
            f"pysayme: tracing tests in {cfg.base}: {' '.join(command[1:])}",
            file=sys.stderr,
            flush=True,
        )
        start = time.monotonic()
        code, tail = _run(command, cfg.base)
        print(
            f"pysayme: traced run exited {code} in {time.monotonic() - start:.1f}s",
            file=sys.stderr,
            flush=True,
        )
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            print(
                f"pysayme: the traced test run wrote no judgement; its output ended:\n"
                f"{tail}",
                file=sys.stderr,
            )
            return None
    data["result"] = gate.Result(**data["result"])
    return data


def _failures(data):
    """Lines naming a traced run's failed and errored tests, or []."""
    bad = data["failed"] + data["errors"]
    if not bad:
        return []
    out = [
        f"traced test run: {len(data['failed'])} failed, {len(data['errors'])} "
        f"errors (fix them, then trace again):"
    ]
    out += [f"  {one}" for one in bad[:NAMED]]
    if len(bad) > NAMED:
        out.append(f"  ... and {len(bad) - NAMED} more")
    return out


def _check(a, cfg):
    """``pysayme check``: the static gate, and with --trace or trace = true the
    traced run's; exit 1 if either fails, 2 if the traced run cannot be judged."""
    result = gate.check(cfg)
    run = None
    if a.trace or cfg.trace:
        run = traced(cfg)
        if run is None:
            return 2
    results = [result] + ([run["result"]] if run else [])
    for res in results:
        for line in sorted((res.found if a.all else res.new).values()):
            print(line)
    if run and run["result"].new:
        print("\n" + gate.TRACE_HOW)
    for res in results:
        problems = str(res.problems())
        if problems:
            print(problems)
    failures = _failures(run) if run else []
    for line in failures:
        print(line)
    return 0 if all(res.ok for res in results) and not failures else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in COMMANDS + ("-h", "--help", "--version"):
        argv.insert(0, "check")
    a = parser().parse_args(argv)
    over = {k: getattr(a, k, None) for k in ("dists", "jobs", "copy", "inlined")}
    flags = ("private", "cache", "self_join", "behaviour", "vectorize")
    over.update({k: getattr(a, k, None) for k in flags})
    over["introspect"] = a.introspect
    alone = {
        "vectorize": _vectorize,
        "advise": _advise,
        "peak": _peak,
        "churn": _churn_cmd,
    }
    if a.command in alone:
        return alone[a.command](a)
    cfg = load_config(a.config, roots=a.roots or None, **over)
    if not cfg.dists:
        print("pysayme: no dependencies to check against", file=sys.stderr)
        return 2
    if a.command == "rank":
        files = sources.project_files(cfg.roots, cfg.base, cfg.exclude)
        lib, proj, background = semantic.corpus(
            cfg.dists, files, a.depth, cfg.introspect
        )
        ranks = semantic.ranked(lib, proj, background, a.top)
        for key, hits in sorted(ranks.items()):
            hits = [h for h in hits if h[0] >= a.min_score]
            if hits:
                print(key)
                for score, lk in hits:
                    print(f"  {score:.2f} {lk}")
        return 0
    return _check(a, cfg)


if __name__ == "__main__":
    sys.exit(main())
