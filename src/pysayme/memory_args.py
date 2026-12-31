"""Argument definitions for memory measurement and reporting commands."""

import math
import sys

from . import arrays, gil, policy, probe_time, probes, pyspy, reached, retention

FOCUS_TIMEOUT = 30 * 60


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


def _gate(verbs):
    t = verbs.add_parser(
        "gate",
        help="fail (exit 1) on shared measures that grew past policy limits between two "
        "facts files, outside run-to-run noise (Memray sites explain failures)",
    )
    t.add_argument(
        "--confirm-baseline",
        action="append",
        metavar="FACTS",
        help="clear failing test peaks reached in additional baseline Memray runs (repeatable)",
    )
    t.add_argument(
        "--confirm-peaks",
        metavar="FACTS",
        help="require failing test peaks to recur in a separate candidate Memray run",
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
        "--min-seconds",
        type=float,
        help=f"least growth of a measure in seconds (default {policy.GATE_MIN_SECONDS})",
    )
    t.add_argument(
        "--deltas", help="judge the delta rows churn diff wrote here, not two files"
    )
    t.add_argument("facts", nargs="*", help="the facts before and after (two files)")


def _churn(sub, backends):
    c = sub.add_parser(
        "churn",
        help="collect memory facts from a test run, or judge saved ones with a policy",
    )
    c.set_defaults(introspect=None, roots=None)
    verbs = c.add_subparsers(dest="verb", required=True)
    r = verbs.add_parser(
        "report", help="the policy's ranking and notes, from facts files"
    )
    _ranking(r)
    reached.argument(r)
    r.add_argument(
        "--config", default="pyproject.toml", help="project config for --reached-by"
    )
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
    j = verbs.add_parser(
        "verdicts",
        help="fail (exit 1) on the arrays, copies and probes facts' findings that are new "
        "against [tool.pysayme.allow], or on stale entries (runs no test)",
    )
    j.add_argument("--policy", help="a TOML file of policy settings")
    j.add_argument("--config", default="pyproject.toml", help="pyproject.toml to read")
    j.add_argument("--all", action="store_true", help="include allowlisted findings")
    j.add_argument("facts", nargs="+", help="facts files (pysayme churn collect)")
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
    _gate(verbs)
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
        choices=tuple(backends),
        default="tracemalloc",
        help="tracemalloc: each call's peak (the peak survey); memray: every "
        "allocation's volume and lifetime, by line (needs pysayme[churn]); arrays: "
        "what the arrays project functions return hold (dtype, values, views, "
        "replicas); probes: what changing a returned array changes downstream (each "
        "test rerun in isolated children); process: each test's page faults, resident "
        "high-water mark and malloc arena; copies: the bytes numpy's copying and "
        "converting calls left held, and their dtypes, by project line; gil: the "
        "time each test's threads waited on a call that held the GIL, and queued "
        "behind it, by line",
    )
    g.add_argument(
        "--probe-warmup",
        action="store_true",
        help="run each ordinary test first to populate caches before fresh guarded replays",
    )
    g.add_argument(
        "--probe-budget",
        type=float,
        metavar="SECONDS",
        help="limit time in isolated replays per pytest worker (default unlimited)",
    )
    g.add_argument(
        "--probe-jobs",
        type=int,
        metavar="N",
        help="probes: maximum concurrent replays per pytest worker (default 1)",
    )
    g.add_argument(
        "--void-only",
        action="store_true",
        help="probes: check unused arrays only, skipping half-array and rounding replays",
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
    g.add_argument(
        "--stall-ms",
        type=float,
        help=f"gil: the least lateness of the heartbeat counted as a stall (default "
        f"{gil.STALL_MS:g}; {gil.STALL_ENV})",
    )
    g.add_argument(
        "--sample-ms",
        type=float,
        help=f"gil: the interval between samples of the threads' states (default "
        f"{gil.SAMPLE_MS:g}; {gil.SAMPLE_ENV})",
    )
    g.add_argument(
        "--sampler",
        choices=pyspy.SAMPLERS,
        default=gil.SAMPLER,
        help="gil: heartbeat: a thread in the test process samples the others (stalls "
        "too; waits a lower bound); py-spy: py-spy and /proc read the threads from "
        "outside the process, unbiased by the GIL (waits only; needs ptrace and "
        "pysayme[gil]; no xdist)",
    )
    g.add_argument(
        "--python",
        help="gil: run the tests under this interpreter: a path, used as it is, or a "
        "version uv provides (3.14t), in .pysayme/venv-<version> under the project with "
        "the project and its extras installed; a free-threaded build runs with PYTHON_GIL=0",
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
        "--repeat",
        type=int,
        default=1,
        metavar="N",
        help="repeat the survey N times to report a range of resident peak gaps",
    )
    k.add_argument(
        "--facts", help="keep the facts file here (pysayme churn report reads it)"
    )
    k.add_argument(
        "--preload",
        action="append",
        default=[],
        metavar="MODULE",
        help="import a module before tracing each focus rerun (repeatable)",
    )
    focus = k.add_mutually_exclusive_group()
    focus.add_argument(
        "--no-focus", action="store_true", help="rank only, run no focus"
    )
    focus.add_argument(
        "--focus-all",
        action="store_true",
        help="rerun all listed calls (default: focus on the highest resident peak only)",
    )
    k.add_argument(
        "--focus-timeout",
        type=float,
        default=FOCUS_TIMEOUT,
        metavar="SECONDS",
        help=f"maximum time for each focus rerun (default {FOCUS_TIMEOUT:g})",
    )
    k.add_argument(
        "--floor",
        action="store_true",
        help="also say whether each ranked function would lower through XLA (jax.numpy): "
        "a static coverage check, no floor is measured",
    )
    k.add_argument("pytest_args", nargs="*", help="arguments for pytest (after --)")


def arguments(sub, backends):
    """Register memory commands with the supported collection backends."""
    _runners(sub)
    _churn(sub, backends)
    retained = sub.add_parser(
        "retention", help="find allocations growing across distinct calls"
    )
    retained.add_argument(
        "target", help="importable module:callable accepting an integer key"
    )
    retained.add_argument(
        "--runs", type=int, default=5, help="calls on keys 0 through N-1"
    )
    retained.add_argument(
        "--preload",
        action="append",
        default=[],
        metavar="MODULE",
        help="import before tracing to exclude lazy imports (repeatable)",
    )
    retained.add_argument(
        "--net-only",
        action="store_true",
        help="measure only first and final live bytes, skipping intermediate snapshots",
    )
    retained.add_argument(
        "--frames",
        type=int,
        default=retention.FRAMES,
        help=f"stack depth (default {retention.FRAMES}, 1 for faster process-wide sampling)",
    )
    retained.add_argument(
        "--min-bytes",
        type=int,
        default=policy.MEMORY_MIN_BYTES,
        help="minimum growth after the first call",
    )


def probe_options(a):
    """Validate replay options before replacing any facts."""
    budget = a.probe_budget
    requested = (
        a.probe_warmup or a.void_only or a.probe_jobs is not None or budget is not None
    )
    invalid_time = budget is not None and (not math.isfinite(budget) or budget <= 0)
    if (
        invalid_time
        or (a.probe_jobs is not None and a.probe_jobs < 1)
        or (requested and a.backend != "probes")
    ):
        print(
            "pysayme: --void-only, --probe-warmup, --probe-jobs and --probe-budget require "
            "--backend probes. The job count and seconds must be positive and finite.",
            file=sys.stderr,
        )
        return False
    return True


def probe_environment(a, env):
    """Pass replay limits to pytest and its workers."""
    if a.probe_jobs is not None:
        env[probes.JOBS] = str(a.probe_jobs)
    if getattr(a, "probe_warmup", False):
        env[probes.WARMUP] = "1"
    if a.void_only:
        env[probes.VOID_ONLY] = "1"
    if getattr(a, "probe_budget", None) is not None:
        env[probe_time.BUDGET] = str(a.probe_budget)
