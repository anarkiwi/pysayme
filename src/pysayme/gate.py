"""The CI gate: duplicates found, minus the allowlist, plus stale allowlist entries."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

from packaging.utils import canonicalize_name

from . import behaviour, claims, policy, runtime, sources, trace, vectorize
from .match import allow_key, find, find_constants, find_self

HOW = """\
Each line above is project code that duplicates code in an installed dependency.
Delete the copy and import/call the dependency's version. If the dependency's version
is not quite right, change the call site, or the dependency, rather than keep a copy.
A line naming two project locations is a copy within the project: call one from the
other, or move it to a module both import; two tests in one module that differ only
in their data are one test under pytest.mark.parametrize. Only if the duplication is
deliberate, add its key to [tool.pysayme.allow] in pyproject.toml with the reason as
the value."""


VECTORIZE_HOW = """\
Each line above is a Python loop over a numpy array that numpy does in one call. Replace
it with the call shown. If the loop is deliberate (a naive reference implementation a
fast path is tested against, say), add its key to [tool.pysayme.allow] in
pyproject.toml with the reason as the value."""


TRACE_HOW = """\
Each line above is computation done again on input bytes identical to an earlier call's
in the same test (the time shown is information only). Its key names the shared function,
the deepest invocation both calls were made under: the shared function is where to
compute once and reuse the result, or cache it. Only if the repeat is deliberate, add its
key (in brackets) to [tool.pysayme.allow] in pyproject.toml with the reason as the
value."""

FACTS_HOW = """\
Each line above identifies a potential saving in array memory or copying from measured
project calls (pysayme churn collect; docs/efficiency/memory.md). Its key names the
function and what was found. Only if it is deliberate, add its key (in brackets) to
[tool.pysayme.allow] in pyproject.toml with the reason as the value."""


#: Singular and plural of each kind a summary counts, in the order it lists them:
#: the kinds of finding `scan` and the judged runs tell apart, then the notices.
LABELS = {
    "library": ("library duplicate", "library duplicates"),
    "local": ("within-project duplicate", "within-project duplicates"),
    "constant": ("redefined constant", "redefined constants"),
    "behaviour": ("behaviour match", "behaviour matches"),
    "vectorize": ("vectorizable loop", "vectorizable loops"),
    **{p.rstrip(":"): (f"{p} finding", f"{p} findings") for p in claims.JUDGED},
    "finding": ("finding", "findings"),
    "stale": ("stale allowlist entry", "stale allowlist entries"),
    "unreasoned": (
        "allowlist entry without a reason",
        "allowlist entries without a reason",
    ),
    "invalid": (
        "malformed or false allowlist entry",
        "malformed or false allowlist entries",
    ),
    "unexercised": (
        "allowlist entry not seen in this partial run",
        "allowlist entries not seen in this partial run",
    ),
    "narrowing": ("narrowing without a reason", "narrowings without a reason"),
    "redundant": ("redundant ignore-dists entry", "redundant ignore-dists entries"),
    "unchecked": ("unchecked group of files", "unchecked groups of files"),
}
#: The Result fields that hold notices, as LABELS names them.
NOTICES = tuple(LABELS)[tuple(LABELS).index("stale") :]


def kind_of(key, kinds=()):
    """The LABELS kind of the finding under allowlist `key`: what a run judged is
    named by its key's prefix, the rest by `kinds` ({key: kind})."""
    if claims.judged(key):
        return key.partition(":")[0]
    return dict(kinds).get(key, "finding")


def summary(*counts):
    """The closing summary of `counts` ({kind: number}, as Result.counts gives),
    added up: a ``summary:`` section of one line per kind, or "" with none."""
    total = {k: sum(c.get(k, 0) for c in counts) for k in LABELS}
    lines = [f"{n} {LABELS[k][n != 1]}" for k, n in total.items() if n]
    return "\n".join(_section("summary:", lines)).strip("\n")


def _facts(cfg, files, facts):
    """(top-level modules the package code imports, names the project defines), from
    extract.facts() of each of `files` that parsed (`facts`, None for the rest)."""
    imported, defined = set(), set()
    for (_, rel, _), got in zip(files, facts):
        if got is None:
            continue
        tops, defs = got
        defined |= defs
        if not cfg.wide(rel):
            imported |= tops
    return imported, defined


def _dist(item):
    """Canonical name of the distribution a library Func or Const is from."""
    return canonicalize_name(item.path.split("/", 1)[0])


def _scope(cfg, project, library, allowed):
    """(wide per project item, in package scope per library item), or None."""
    if allowed is None:
        return None
    return (
        [cfg.wide(p.path) for p in project],
        [_dist(lib) in allowed for lib in library],
    )


def _narrow(cfg, by_name, allowed):
    """Behaviour scope: a Candidate's allowed library paths, None when wide."""
    paths = frozenset(
        c.path
        for n, i in by_name.items()
        if canonicalize_name(n) in allowed
        for c in i.callables
    )

    def narrow(candidate):
        return None if cfg.wide(candidate.path) else paths

    return narrow


def _sized(cfg, funcs):
    """(project Funcs at least their scope's min-shingles, test mark of each)."""
    floor = cfg.test_thresholds()[2]
    marks = [cfg.wide(f.path) for f in funcs]
    keep = [
        (f, t)
        for f, t in zip(funcs, marks)
        if len(f.shingles) >= (floor if t else cfg.min_shingles)
    ]
    return [f for f, _ in keep], [t for _, t in keep]


def scan(cfg, groups=None):
    """(report, owners, kinds): report(cfg), {top-level module: canonical
    distribution} of the distributions indexed, and the LABELS kind of each key."""
    jobs = cfg.jobs or runtime.cpu_total()
    tc, ti, ts, tm = cfg.test_thresholds()
    kw = {
        "jobs": jobs,
        "min_shingles": cfg.min_shingles,
        "k": cfg.shingle,
        "progress": cfg.progress,
    }
    introspect = cfg.introspect or cfg.behaviour
    by_name = sources.indexes_by_name(
        cfg.dists, cache=cfg.cache, introspect=introspect, **kw
    )
    idx = list(by_name.values())
    tops = {n: {m.name.split(".", 1)[0] for m in i.modules} for n, i in by_name.items()}
    owners = {t: canonicalize_name(n) for n, ts in tops.items() for t in ts}
    lib_funcs, lib_consts = sources.publish(idx)
    files = sources.project_files(cfg.roots, cfg.base, cfg.exclude)
    index = groups.index if groups else sources.index_project
    proj_funcs, proj_consts, facts = index(
        files, **{**kw, "min_shingles": min(ts, kw["min_shingles"])}
    )
    proj_funcs, marks = _sized(cfg, proj_funcs)
    imported, defined = _facts(cfg, files, facts)
    allowed = cfg.package_scope(imported, tops)
    matches = find(
        proj_funcs,
        lib_funcs,
        cfg.copy,
        cfg.inlined,
        cfg.min_inlined,
        cfg.private,
        cfg.ambiguous,
        jobs,
        _scope(cfg, proj_funcs, lib_funcs, allowed),
        (marks, (tc, ti, tm)),
        sources.renames(idx),
        min_shared=cfg.min_shingles,
    )
    if cfg.self_join:
        matches += find_self(
            proj_funcs,
            cfg.copy,
            cfg.inlined,
            cfg.min_inlined,
            cfg.ambiguous,
            jobs,
            defined,
            cfg.min_shingles,
            (marks, (tc, ti, tm, ts)),
        )
    if cfg.reached is not None:
        matches = [
            m
            for m in matches
            if cfg.includes(m.project.path, m.project.qualname)
            or (m.local and cfg.includes(m.library.path, m.library.qualname))
        ]
    if groups:
        groups.copies.update((m.key(), m) for m in matches if m.kind == "copy")
    out = {m.key(): str(m) for m in matches}
    kinds = {m.key(): "local" if m.local else "library" for m in matches}
    consts = find_constants(
        proj_consts,
        lib_consts,
        cfg.private,
        _scope(cfg, proj_consts, lib_consts, allowed),
    )
    for p, lib in consts:
        if not cfg.includes(p.path, p.line):
            continue
        key = allow_key(p, lib.qualname)
        kinds[key] = "constant"
        out[key] = (
            f"{p.where()} {p.qualname} = {p.value!r} redefines "
            f"{lib.qualname} ({lib.where()})"
        )
    if cfg.behaviour:
        project = [
            p
            for p in behaviour.project_candidates(files)
            if cfg.includes(p.path, p.qualname)
        ]
        narrow = None if allowed is None else _narrow(cfg, by_name, allowed)
        found = behaviour.find(
            project,
            [i for n, i in by_name.items() if n != sources.STDLIB],
            kw["jobs"],
            cfg.cache,
            cfg.ambiguous,
            cfg.progress,
            cfg.child_memory or None,
            narrow,
            cfg.edge_probes,
        )
        for f in found:
            kinds.setdefault(f.key(), "behaviour")
            out.setdefault(f.key(), str(f))
    if cfg.vectorize:
        for f in vectorize.find(files, cfg).values():
            kinds.setdefault(f.key(), "vectorize")
            out.setdefault(f.key(), str(f))
    return out, owners, kinds


def report(cfg):
    """{allowlist key: message} of every project function and constant that
    duplicates one in `cfg.dists` (in Config.package_scope for package code), if
    `cfg.self_join` another project one, and if `cfg.behaviour` every project
    function that behaves like a library callable. The standard library is matched
    by shape only: behaviour mode never calls it."""
    return scan(cfg)[0]


@dataclass
class Result:
    """Outcome of checking a report against an allowlist, and the configuration's
    narrowings that give no reason or drop nothing, and project code no root checks:
    notices, failures under `strict_reasons` and `strict_roots`."""

    found: dict
    new: dict
    stale: list
    unreasoned: list
    invalid: list = field(default_factory=list)
    narrowing: list = field(default_factory=list)
    #: ``ignore-dists`` entries that drop nothing (config.redundant_ignores).
    redundant: list = field(default_factory=list)
    unchecked: list = field(default_factory=list)
    strict_reasons: bool = False
    strict_roots: bool = False
    #: Entries a partial run did not see: notices, since the tests that make their
    #: match may not have run.
    unexercised: list = field(default_factory=list)
    deselected: int = 0
    how: str = HOW
    info: str = ""
    #: The LABELS kind of each finding's key (`kind_of` names the rest).
    kinds: dict = field(default_factory=dict)

    @property
    def ok(self):
        return not (
            self.new
            or self.stale
            or self.unreasoned
            or self.invalid
            or (self.strict_reasons and (self.narrowing or self.redundant))
            or (self.strict_roots and self.unchecked)
        )

    def counts(self, everything=False):
        """{LABELS kind: number} of the new findings (with `everything`, of all
        found) and of each kind of notice; no kind without any."""
        shown = self.found if everything else self.new
        out = dict.fromkeys(LABELS, 0)
        for key in shown:
            out[kind_of(key, self.kinds)] += 1
        for name in NOTICES:
            out[name] = len(getattr(self, name))
        return {k: n for k, n in out.items() if n}

    def __str__(self):
        return "\n\n".join(filter(None, (self.text(), summary(self.counts()))))

    def text(self):
        """The findings, advice, allowlist problems and notices, without the
        summary."""
        parts = []
        if self.new:
            parts += [*sorted(self.new.values()), "", self.how]
        parts += _section(
            "remove from [tool.pysayme.allow], they no longer match:", self.stale
        )
        parts += _section(
            "[tool.pysayme.allow] entries need a reason:", self.unreasoned
        )
        parts += _section(
            "[tool.pysayme.allow] entries that are malformed or false:", self.invalid
        )
        parts += self._notices()
        return "\n".join(parts).strip("\n")

    def _notices(self):
        parts = _section(
            f"not seen in this partial run ({self.deselected} tests deselected); "
            "a full run judges them:",
            self.unexercised,
        )
        how = "" if self.strict_reasons else " (fails with strict-reasons = true)"
        parts += _section(
            "[tool.pysayme] narrowings need a reason: write the key as a table "
            f'{{"entry" = "reason"}}{how}:',
            self.narrowing,
        )
        parts += _section(
            "remove from [tool.pysayme] ignore-dists, pysayme already leaves these "
            f"out (tool-dists, or pysayme itself){how}:",
            self.redundant,
        )
        how = "" if self.strict_roots else " (fails with strict-roots = true)"
        parts += _section(
            "unchecked: no root covers these and no exclude names them; add a "
            f"root, or an exclude with a reason{how}:",
            self.unchecked,
        )
        if self.info:
            parts += ["", self.info]
        return parts

    def notices(self):
        """The narrowing, unchecked and informational notices alone, as text."""
        return "\n".join(self._notices()).strip("\n")

    def problems(self):
        """This Result without its findings: only the allowlist's problems and
        the notices."""
        return dataclasses.replace(self, found={}, new={})


def _section(header, items):
    """A blank line, `header` and each of `items` indented; nothing without items."""
    return ["", header, *(f"  {k}" for k in items)] if items else []


def narrowings(cfg):
    """``key "entry"`` of each `exclude` and `ignore-dists` entry without a
    reason."""
    out = []
    for key, table in (("exclude", cfg.exclude), ("ignore-dists", cfg.ignore_dists)):
        if isinstance(table, dict):
            out += [f'{key} "{k}"' for k, r in table.items() if not claims.reason(r)]
        else:
            out += [f'{key} "{k}"' for k in table]
    return out


def unchecked(cfg):
    """``group (n files)`` of the project code no root covers (sources.unchecked)."""
    groups = sources.unchecked(cfg.roots, cfg.base, cfg.exclude)
    return [f"{g} ({trace.plural(n, 'file')})" for g, n in groups]


def _verdict(cfg, allow, found, present, verify, **more):
    """Result of `found` against the `allow` entries: an entry whose key is not in
    `present` is stale."""
    invalid = []
    for k, entry in sorted(allow.items()):
        bad = claims.malformed(entry, k)
        why = [bad] if bad else verify.problems(k, entry, k in present)
        invalid += [f"{k}: {w}" for w in why]
    return Result(
        found=found,
        new={k: v for k, v in found.items() if k not in allow},
        stale=sorted(set(allow) - set(present)),
        unreasoned=sorted(k for k, r in allow.items() if not claims.reason(r)),
        invalid=invalid,
        strict_reasons=cfg.strict_reasons,
        strict_roots=cfg.strict_roots,
        **more,
    )


def check(cfg, found=None, owners=None, kinds=None):
    """Result of `cfg`: new duplicates, and allowlist entries that are stale (so the
    list only shrinks), lack a reason, are malformed, or claim what is false; `kinds`
    names the LABELS kind of each key of a `found` given. The
    ``repeat:`` entries are a traced run's (`check_trace`), and the memory facts' keys
    (``narrow:``, ``retain:``, ...) are `check_facts`'; neither is judged here."""
    if found is None:
        found, owners, kinds = scan(cfg)
    allow = {
        k: v
        for k, v in cfg.allow.items()
        if not claims.judged(k) and (cfg.reached is None or k in found)
    }
    return _verdict(
        cfg,
        allow,
        found,
        found,
        claims.Verifier(cfg, owners),
        narrowing=narrowings(cfg),
        redundant=[f'ignore-dists "{k}"' for k in cfg.redundant],
        unchecked=unchecked(cfg) if cfg.reached is None else [],
        kinds=kinds or {},
    )


def _partial(result, deselected):
    """`result` of a run with `deselected` tests left out: its stale entries are notices,
    since the tests that would make their keys may not have run."""
    if deselected:
        result.unexercised, result.stale = result.stale, []
        result.deselected = deselected
    return result


def check_trace(cfg, calls, deselected=0, projects=None):
    """Result of a traced run's `calls`: repeats on at least ``trace-min-bytes`` of
    input (`trace.judge`), test-driven ones only with ``trace-tests``, against the
    ``repeat:`` allowlist entries. An entry is stale when its key repeated nowhere in
    the run, at any size; when `deselected` tests did not run (``-k``, ``-m``, a
    pytest-split group), it is only a notice. The rest of the judgement is notices."""
    found, occurred, info = trace.judge(
        calls, cfg.trace_min_bytes, cfg.wide, cfg.trace_tests, projects
    )
    allow = {k: v for k, v in cfg.allow.items() if claims.repeat(k)}
    result = _verdict(
        cfg,
        allow,
        found,
        occurred,
        claims.Verifier(cfg),
        how=TRACE_HOW,
        info=info,
    )
    return _partial(result, deselected)


def check_facts(cfg, facts, rules=None, deselected=0):
    """Result of loaded memory facts (`pysayme.churn.load`) through the policy's verdicts
    (`policy.verdict`, with `rules` or the defaults), against the allowlist entries of the
    keys those facts can judge (`policy.judged_keys`: the arrays backend's ``narrow:``,
    ``replica:``, ``broadcast:`` and ``retain:``; the probes backend's ``void:`` and
    ``partial:``). An entry is stale when its key held nowhere in the facts, at any size;
    when `deselected` tests did not run, that is only a notice."""
    found, occurred, info = policy.verdict(facts, rules or policy.Policy())
    prefixes = policy.judged_keys(facts)
    allow = {k: v for k, v in cfg.allow.items() if prefixes and k.startswith(prefixes)}
    result = _verdict(
        cfg, allow, found, occurred, claims.Verifier(cfg), how=FACTS_HOW, info=info
    )
    return _partial(result, deselected)
