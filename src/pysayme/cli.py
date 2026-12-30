"""Command line: ``pysayme check`` (the gate) and ``pysayme rank`` (semantic leads)."""

from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

from tqdm import tqdm

from . import (
    __version__,
    advise,
    allocs,
    arrays,
    cgroup,
    churn,
    copies,
    floor as xla,
    focus_timeout,
    gate,
    gil,
    interpreter,
    memory_args,
    notes,
    org,
    peak,
    pipeline,
    policy,
    probes,
    process,
    pyspy,
    reached,
    recovery,
    retention,
    semantic,
    sources,
    trace,
    vectorize,
    workers,
)
from .config import load_config

COMMANDS = ("check", "org", "rank", "vectorize", "advise", "peak", "churn", "retention")
NO_NOISE = " (no noise estimate: churn collect --repeat 2 makes one)"


def _common(p):
    p.add_argument("--config", default="pyproject.toml", help="pyproject.toml to read")
    p.add_argument("--dist", nargs="+", dest="dists", help="installed distributions")
    p.add_argument(
        "--jobs",
        type=int,
        help="worker processes (default: the CPUs this process may use)",
    )
    p.add_argument(
        "--no-introspect",
        dest="introspect",
        action="store_false",
        default=None,
        help="do not import dependencies to find their public names",
    )
    reached.argument(p)
    p.add_argument("roots", nargs="*", help="project directories or files")


def parser():
    ap = argparse.ArgumentParser(
        prog="pysayme",
        description="Find project code that duplicates its dependencies' code.",
    )
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="command", required=True)
    org.arguments(sub)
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
        "--stdlib",
        action="store_true",
        default=None,
        help="also match against the standard library",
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
    d = sub.add_parser(
        "advise",
        help="rank refactors by static estimates or --profile function times (never fails)",
    )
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
        "--include-dependency",
        metavar="PATH",
        action="append",
        default=[],
        help="also scan profiled Python files under this dependency (repeatable)",
    )
    d.add_argument(
        "--churn",
        metavar="PATH",
        help="with --profile, show Memray allocation volume from churn facts",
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
    memory_args.arguments(sub, BACKENDS)
    return ap


def _advise(a):
    cfg = load_config(a.config, roots=a.roots or None, vectorize_min_trip=a.min_trip)
    if a.reached_by and not reached.collect(cfg, a.reached_by):
        return 2
    files = sources.project_files(cfg.roots, cfg.base, cfg.exclude)
    prof = None
    if a.profile:
        try:
            prof = advise.Profile(a.profile)
        except (OSError, EOFError, TypeError, ValueError) as err:
            print(f"pysayme: cannot read profile {a.profile}: {err}", file=sys.stderr)
            return 2
    if a.churn or a.include_dependency:
        if prof is None:
            print(
                "pysayme: --churn and --include-dependency require --profile",
                file=sys.stderr,
            )
            return 2
        try:
            for root in a.include_dependency:
                prof.include(root, files, cfg)
            if a.churn:
                prof.allocations(a.churn)
        except (KeyError, TypeError, ValueError, OSError) as err:
            print(f"pysayme: {err}", file=sys.stderr)
            return 2
    found = advise.advise(
        files, cfg, a.top, a.min_score, tuple(a.kind or ()), prof, a.include_unprofiled
    )
    if found:
        basis = (
            "measured function times with estimated loop shares"
            if prof
            else "static estimates only. Use --profile with cProfile data to rank by function time"
        )
        print(f"pysayme: ranking by {basis}", file=sys.stderr)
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
        _pytest(peak.__name__, a.pytest_args, {**env, pipeline.ENV: "1"})
        facts = churn.load(survey)
        rows, target = pipeline.plan(facts, rules)
        flags = _flags(a.pytest_args)
        listed = {row["func"] for row in rows}
        lowers = _lowers(a, listed)
        for at, row in enumerate(rows):
            focus = None
            if not a.no_focus and (row is target or a.focus_all) and row["test"] != "-":
                out = os.path.join(tmp, f"focus{at}.jsonl")
                run_env = {
                    **env,
                    peak.ENV: out,
                    peak.FOCUS: row["func"],
                    peak.PRELOAD: json.dumps(a.preload),
                    peak.CHECKPOINT: out + ".partial",
                    focus_timeout.STACK: out + ".stack",
                    peak.GIVEN: str(row["given"]),
                }
                done, timed_out = _focus(
                    [
                        sys.executable,
                        "-m",
                        "pytest",
                        "-p",
                        peak.__name__,
                        *flags,
                        "-q",
                        row["test"],
                    ],
                    run_env,
                    a.focus_timeout,
                    f"pysayme: focus {row['func']}",
                )
                if not timed_out and done.returncode and a.preload:
                    print(
                        f"pysayme: focus failed for {row['func']}: {done.stdout[-1500:]}",
                        file=sys.stderr,
                    )
                    return 2
                got = churn.read_records(run_env[peak.CHECKPOINT] if timed_out else out)
                focus = got[0] if got else None
                if timed_out:
                    if focus:
                        focus["partial"] = True
                    detail = (
                        "partial focus"
                        if focus
                        else "survey result without focus details"
                    )
                    print(
                        f"pysayme: focus timed out after {a.focus_timeout:g}s; showing {detail}",
                        file=sys.stderr,
                    )
                    if location := focus_timeout.location(run_env[focus_timeout.STACK]):
                        print(f"    running at timeout: {location}", file=sys.stderr)
            print("\n".join(peak.report(row, focus)))
            if row["func"] in lowers:
                why = lowers[row["func"]]
                print(f"    XLA floor: {'lowers' if not why else 'refused: ' + why}")
    notes.peak_notes(facts, rules)
    if lowers:
        good = sum(1 for why in lowers.values() if not why)
        print(
            f"pysayme: {good} of {len(lowers)} ranked functions would lower through XLA"
        )
    if not rows:
        print(notes.none_held(rules))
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
        "collect": _churn_collect, "diff": _churn_diff, "gate": _churn_gate,
        "verdicts": _churn_verdicts,
    }.get(a.verb, _churn_report)(a)  # fmt: skip


#: ``churn collect --backend``: name -> (the module that runs it, the floor its
#: ``<ENV>_MIN_BYTES`` defaults to, None for a backend that takes no floor).
BACKENDS = {
    "tracemalloc": (peak, policy.MIN_BYTES), "memray": (allocs, None),
    "arrays": (arrays, arrays.MIN_BYTES), "probes": (probes, probes.MIN_BYTES),
    "process": (process, None), "copies": (copies, None), "gil": (gil, None),
}  # fmt: skip


def _pytest(plugin: str, args, env: dict, python: str = sys.executable, **kwargs):
    """Run pytest with the pysayme `plugin` module loaded, in a process of its own (of
    `python`)."""
    return subprocess.run(
        [python, "-m", "pytest", "-p", plugin, *args],
        env=env,
        check=False,
        **kwargs,
    )


def _focus(command, env: dict, timeout: float, desc: str):
    """Run one focus with live progress and a bound; return its process and timeout flag."""
    started = time.monotonic()
    with tempfile.TemporaryFile(mode="w+t") as output:
        with subprocess.Popen(
            command, env=env, stdout=output, stderr=subprocess.STDOUT, text=True
        ) as child:
            with tqdm(
                total=timeout, desc=desc, unit="s", file=sys.stderr, leave=True
            ) as progress:
                timed_out = False
                while child.poll() is None:
                    elapsed = time.monotonic() - started
                    if elapsed >= timeout:
                        timed_out = True
                        focus_timeout.stop(child, env.get(focus_timeout.STACK))
                        break
                    try:
                        child.wait(timeout=min(1.0, timeout - elapsed))
                    except subprocess.TimeoutExpired:
                        pass
                    progress.update(
                        min(
                            1.0,
                            timeout - progress.n,
                            max(0.0, time.monotonic() - started - progress.n),
                        )
                    )
                if timed_out:
                    child.wait()
            output.seek(0)
            stdout = output.read()
    return (
        subprocess.CompletedProcess(command, child.returncode, stdout, ""),
        timed_out,
    )


def _env(module, path: str, floor) -> dict:
    """This process's environment with backend `module` writing its facts to `path`, its
    floor at `floor` (None: its own), and a tracemalloc run the survey, never a focus.
    """
    env = {**os.environ, module.ENV: path}
    if floor is not None:
        env[churn.floor_env(module.ENV)] = str(floor)
    if module is probes:
        for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            env.setdefault(key, "1")
    if module is peak:
        env.pop(peak.FOCUS, None)
    return env


def _backend(a, path):
    """The environment and plugin that run backend `a.backend` into the facts at `path`."""
    module, floor = BACKENDS[a.backend]
    if floor is not None and a.min_bytes is not None:
        floor = a.min_bytes
    env = _env(module, os.path.abspath(path), floor)
    if module is probes and a.probe_jobs is not None:
        env[probes.JOBS] = str(a.probe_jobs)
    if module is probes and a.void_only:
        env[probes.VOID_ONLY] = "1"
    if a.no_children:
        env[workers.FOLLOW] = "0"
    if module is gil:
        for value, name in ((a.stall_ms, gil.STALL_ENV), (a.sample_ms, gil.SAMPLE_ENV)):
            if value is not None:
                env[name] = str(value)
    if module is allocs:
        if a.native:
            env[allocs.NATIVE] = "1"
        if a.keep_captures:
            env[allocs.KEEP] = os.path.abspath(a.keep_captures)
    return env, module.__name__


def _interpreter(a):
    """The interpreter ``churn collect`` runs pytest with (`interpreter.prepare` for
    ``--python``); None, said on stderr, where it cannot be had."""
    if not a.python:
        return sys.executable
    if a.backend != "gil":
        print("pysayme: --python runs the gil backend only", file=sys.stderr)
        return None
    try:
        return interpreter.prepare(a.python)
    except (
        interpreter.NoUv, FileNotFoundError, subprocess.CalledProcessError
    ) as error:  # fmt: skip
        print(error, file=sys.stderr)
        return None


def _sampler(a, python):
    """The py-spy executable ``--sampler py-spy`` runs; None for the heartbeat; ``""``,
    said on stderr, where py-spy cannot run here."""
    if a.sampler != pyspy.SAMPLER:
        return None
    found = pyspy.executable()
    why = ""
    if a.backend != "gil":
        why = "--sampler runs the gil backend only"
    elif found is None:
        why = f"--sampler py-spy needs py-spy: {pyspy.INSTALL}"
    elif pyspy.xdist(a.pytest_args):
        why = pyspy.XDIST.removeprefix("pysayme: ")
    else:
        why = pyspy.problem(found, python)
    if why:
        print(f"pysayme: {why}", file=sys.stderr)
        return ""
    return found


def _probe_failed(facts):
    for record in facts.skipped:
        if record["why"] == "died":
            print(f"pysayme: probe process died for {record['test']}", file=sys.stderr)
            return True
    return False


def _valid_probes(code, path):
    if code not in (0, 1):
        print(f"pysayme: probe pytest exited {code}", file=sys.stderr)
        return False
    observed = churn.load(path)
    if not observed.headers:
        print("pysayme: pytest wrote no probe facts", file=sys.stderr)
        return False
    return not _probe_failed(observed)


def _churn_collect(a):
    """``pysayme churn collect``: run the tests with a backend writing facts; with
    ``--repeat N``, N times, keeping the first run's facts and the spread of every measure
    over all N (`churn.noise`)."""
    if (a.probe_jobs is not None and a.probe_jobs < 1) or (
        (a.void_only or a.probe_jobs is not None) and a.backend != "probes"
    ):
        print(
            "pysayme: --void-only and --probe-jobs require --backend probes. "
            "The job count must be positive.",
            file=sys.stderr,
        )
        return 2
    python = _interpreter(a)
    if python is None:
        return 2
    spy = _sampler(a, python)
    if spy == "":
        return 2
    free = bool(a.python) and interpreter.free_threaded(a.python, python)
    if free:
        print(
            f"pysayme: {python} is a free-threaded build: running it with "
            f"{interpreter.GIL_ENV}=0, so no import turns the GIL back on",
            file=sys.stderr,
        )
    if os.path.exists(a.facts) and not a.append:
        os.remove(a.facts)
    return _collect_runs(a, python, free, spy)


def _collect_runs(a, python, free, spy):
    """Publish the first run and only measure noise across completed runs."""
    repeat = max(a.repeat, 1)
    with tempfile.TemporaryDirectory() as tmp:
        paths = [os.path.join(tmp, f"run{at}.jsonl") for at in range(repeat)]
        for path in paths:
            env, plugin = _backend(a, path)
            if a.python:
                env = interpreter.environment(env, a.python, free)
            env[recovery.DIRECTORY] = tmp
            before = cgroup.oom_kills()
            if spy:
                sample = float(env.get(gil.SAMPLE_ENV, gil.SAMPLE_MS)) / 1e3
                done = pyspy.collect(spy, python, a.pytest_args, env, path, sample)
            else:
                done = _pytest(plugin, a.pytest_args, env, python)
            if recovery.interrupted(tmp, done.returncode, before, path):
                recovery.preserve(
                    path if os.path.exists(path) else paths[0], a.facts, a.append
                )
                return 2
            if a.backend == "probes" and not _valid_probes(done.returncode, path):
                return 2
            if not os.path.exists(path) or not os.path.getsize(path):
                print(
                    f"pysayme: pytest exited {done.returncode}, no facts were written",
                    file=sys.stderr,
                )
                return 2
        with open(paths[0], "rb") as first, open(a.facts, "ab") as out:
            shutil.copyfileobj(first, out)
        if repeat > 1:
            churn.append(a.facts, churn.noise([churn.load(path) for path in paths]))
    facts = churn.load(a.facts)
    print(
        f"pysayme: {a.facts}: {len(facts.headers)} processes, {len(facts.funcs)} "
        f"functions surveyed, {len(facts.sites)} allocation sites, {len(facts.tests)} "
        f"tests, {len(facts.arrays)} returned arrays, {len(facts.probes)} probes, "
        f"{len(facts.copies)} copy sites, {len(facts.gil_sites)} GIL stall sites, "
        f"{len(facts.workers)} worker processes, "
        f"{len(facts.noise)} noisy measures over "
        f"{facts.noise_runs} runs (pytest exited {done.returncode})"
    )
    return 0 if facts.headers else 2


def _incomplete(facts, paths):
    if any(header.get("partial") for header in facts.headers):
        print("pysayme: incomplete collection in " + ", ".join(paths), file=sys.stderr)
        return True
    return False


def _pair(paths):
    """The facts of the two files `paths`, or None, said on stderr, where one has none."""
    pair = tuple(churn.load(one) for one in paths)
    for path, facts in zip(paths, pair):
        if _probe_failed(facts):
            return None
        if _incomplete(facts, [path]):
            return None
        if not facts.headers:
            print(f"pysayme: no facts in {path}", file=sys.stderr)
            return None
    samplers = [facts.samplers() for facts in pair]
    if all(samplers) and samplers[0] != samplers[1]:
        print(
            f"pysayme: the gil facts of {paths[0]} come from the {_named(samplers[0])} "
            f"sampler and those of {paths[1]} from the {_named(samplers[1])} sampler: the "
            "heartbeat's waits are a lower bound, so the deltas would be the samplers' "
            "difference; collect both with one --sampler",
            file=sys.stderr,
        )
        return None
    return pair


def _named(samplers: set) -> str:
    return " and ".join(sorted(samplers))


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
        gate_ratio=a.ratio, gate_min_bytes=a.min_bytes, gate_min_count=a.min_count,
        gate_min_seconds=a.min_seconds,
    )  # fmt: skip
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
    return _show_regressions(rows, policy.regressions(rows, rules))


def _related_sites(rows, found):
    """Largest site increases for each failing function or test and metric."""
    wanted = {(r["key"], r["metric"]) for r in found}
    sites = {}
    for row in rows:
        if (
            not row["key"].startswith("site ")
            or row["delta"] <= 0
            or row["within_noise"]
        ):
            continue
        metric = row["metric"]
        owners = [("test " + test, metric) for test in row.get("tests", ())]
        if metric == "volume" and row.get("func"):
            owners.extend(
                ("function " + row["func"], m)
                for m in ("self_volume", "inclusive_volume")
            )
        for owner in owners:
            if owner in wanted and (
                owner not in sites or row["delta"] > sites[owner]["delta"]
            ):
                sites[owner] = row
    return sites


def _show_regressions(rows, found):
    sites = _related_sites(rows, found) if found else {}

    def shown(metric, n):
        if n is None:
            return "-"
        if metric in churn.COUNT_METRICS:
            return str(n)
        return notes.ms(n) if metric in churn.TIME_METRICS else notes.size(n)

    printed = set()
    for r in found:
        baseline = shown(r["metric"], r.get("baseline_max", r["a"]))
        if "baseline_max" in r:
            baseline = "baseline max " + baseline
        grown = "from zero" if r["gate_ratio"] is None else f"{r['gate_ratio']:.2f}x"
        noise = (
            "" if r["noise"] is None else f", noise {shown(r['metric'], r['noise'])}"
        )
        print(
            f"  {r['key']} {r['metric']}: {baseline} -> "
            f"{shown(r['metric'], r['b'])} (+{shown(r['metric'], r['gate_delta'])}, {grown}"
            f"{noise}; limits {r['limit_ratio']:g}x and "
            f"{shown(r['metric'], r['limit_floor'])})"
        )
        site = sites.get((r["key"], r["metric"]))
        if site and (site["key"], site["metric"]) not in printed:
            printed.add((site["key"], site["metric"]))
            change = "new, " if site["a"] is None else "+"
            print(
                f"    related {site['key']} {site['metric']} "
                f"({change}{shown(site['metric'], site['delta'])} across tests)"
            )
    known = any(r["noise"] is not None for r in rows)
    new = sum(r["a"] is None for r in rows)
    print(
        f"pysayme: {len(found)} regressions among {len(rows)} deltas"
        + (f" ({new} new measures, details in churn diff)" if new else "")
        + ("" if known else NO_NOISE),
        file=sys.stderr,
    )
    return 1 if found else 0


def _saved(paths, include=None):
    """The facts of `paths`, merged; None, said on stderr, where they hold none."""
    facts = churn.load(paths, include=include)
    if _probe_failed(facts):
        return None
    if not facts.headers:
        print("pysayme: no facts in " + ", ".join(paths), file=sys.stderr)
        return None
    return facts


def _churn_report(a):
    """Rank saved facts, optionally selecting reached code with a test run."""
    include = None
    if a.reached_by:
        cfg = load_config(a.config, discover=False)
        if not reached.collect(cfg, a.reached_by):
            return 2
        include = reached.records(cfg)
        print(
            "pysayme: showing reached sites with totals from the saved run",
            file=sys.stderr,
        )
    facts = _saved(a.facts, include)
    if facts is None:
        return 2
    notes.report(facts, _policy(a))
    return 0


def _churn_verdicts(a):
    """``pysayme churn verdicts``: the memory verdicts of saved facts against the allowlist
    (`gate.check_facts`); exit 1 when they fail, 2 without arrays, copies or probes facts.
    """
    facts = _saved(a.facts)
    if facts is None or _incomplete(facts, a.facts):
        return 2
    if not policy.judged_keys(facts):
        print(
            "pysayme: no arrays, copies or probes facts in " + ", ".join(a.facts)
            + " (churn collect --backend arrays, copies or probes)",
            file=sys.stderr,
        )  # fmt: skip
        return 2
    cfg = load_config(a.config, discover=False)
    return _show(gate.check_facts(cfg, facts, policy.read_policy(a.policy)), a.all)


def _show(result, everything=False):
    """Print `result`'s findings (new ones, or with `everything` all of them), its
    advice on what to do when any is new, then its allowlist problems and notices,
    then the summary of how many there are of each kind; the exit code: 0 when it
    passes, else 1."""
    for line in sorted((result.found if everything else result.new).values()):
        print(line)
    if result.new:
        print("\n" + result.how)
    problems = result.problems().text()
    if problems:
        print(problems)
    _summarise([result], everything)
    return 0 if result.ok else 1


def _summarise(results, everything):
    """Print the summary of `results`' counts together, when there is any."""
    text = gate.summary(*(res.counts(everything) for res in results))
    if text:
        print("\n" + text)


def _vectorize(a):
    over = {
        "vectorize": True,
        "vectorize_min_trip": a.min_trip,
        "vectorize_confidence": "likely" if a.likely else None,
    }
    cfg = load_config(a.config, roots=a.roots or None, **over)
    files = sources.project_files(cfg.roots, cfg.base, cfg.exclude)
    if a.reached_by and not reached.collect(cfg, a.reached_by):
        return 2
    skipped = collections.Counter()
    found = {k: str(f) for k, f in vectorize.find(files, cfg, skipped).items()}
    if skipped:
        count = trace.plural(skipped.total(), "loop")
        print(
            f"vectorize skipped {count} over unannotated parameters. "
            "Annotate array inputs with numpy.ndarray to enable matching."
        )
    result = gate.check(cfg, found, kinds=dict.fromkeys(found, "vectorize"))
    result.how = gate.VECTORIZE_HOW
    return _show(result, a.all)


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
        problems = res.problems().text()
        if problems:
            print(problems)
    failures = _failures(run) if run else []
    for line in failures:
        print(line)
    _summarise(results, a.all)
    return 0 if all(res.ok for res in results) and not failures else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in COMMANDS + ("-h", "--help", "--version"):
        argv.insert(0, "check")
    a = parser().parse_args(argv)
    alone = {
        "retention": retention.run,
        "org": org.run,
        "vectorize": _vectorize,
        "advise": _advise,
        "peak": _peak,
        "churn": _churn_cmd,
    }
    if a.command in alone:
        return alone[a.command](a)
    over = {k: getattr(a, k, None) for k in ("dists", "jobs", "copy", "inlined")}
    flags = ("private", "cache", "self_join", "behaviour", "vectorize", "stdlib")
    over.update({k: getattr(a, k, None) for k in flags})
    over["introspect"] = a.introspect
    cfg = load_config(a.config, roots=a.roots or None, **over)
    inward = a.command == "check" and (cfg.self_join or cfg.vectorize)
    if not cfg.dists and not inward:
        print("pysayme: no dependencies to check against", file=sys.stderr)
        return 2
    if a.reached_by and not reached.collect(cfg, a.reached_by):
        return 2
    if a.command == "rank":
        files = sources.project_files(cfg.roots, cfg.base, cfg.exclude)
        lib, proj, background = semantic.corpus(
            cfg.dists, files, a.depth, cfg.introspect
        )
        if cfg.reached is not None:
            proj = {k: v for k, v in proj.items() if cfg.includes(*k.rsplit(":", 1))}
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
