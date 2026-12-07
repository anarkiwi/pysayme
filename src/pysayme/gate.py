"""The CI gate: duplicates found, minus the allowlist, plus stale allowlist entries."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

from packaging.utils import canonicalize_name
from tqdm import tqdm

from . import behaviour, claims, extract, sources, vectorize
from .match import allow_key, find, find_constants, find_self

HOW = """\
Each line above is project code that duplicates code in an installed dependency.
Delete the copy and import/call the dependency's version. If the dependency's version
is not quite right, change the call site, or the dependency, rather than keep a copy.
A line naming two project locations is a copy within the project: call one from the
other, or move it to a module both import. Only if the duplication is deliberate, add
its key to [tool.pysayme.allow] in pyproject.toml with the reason as the value."""


VECTORIZE_HOW = """\
Each line above is a Python loop over a numpy array that numpy does in one call. Replace
it with the call shown. If the loop is deliberate (a naive reference implementation a
fast path is tested against, say), add its key to [tool.pysayme.allow] in
pyproject.toml with the reason as the value."""


def _facts(cfg, files):
    """(top-level modules the package code imports, names the project defines)."""
    imported, defined = set(), set()
    opts = {"desc": "project facts", "unit": "file", "leave": False}
    for path, rel, _ in tqdm(files, file=sys.stderr, disable=not cfg.progress, **opts):
        tree = extract.parse(path)
        if tree is not None:
            tops, defs = extract.facts(tree)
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


def scan(cfg):
    """(report, owners): report(cfg), and {top-level module: canonical
    distribution} of the distributions indexed."""
    jobs = cfg.jobs or os.cpu_count() or 1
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
    proj_funcs, proj_consts, _ = sources.index_files(
        files, "project", detail=True, **kw
    )
    imported, defined = _facts(cfg, files)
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
        )
    out = {m.key(): str(m) for m in matches}
    consts = find_constants(
        proj_consts,
        lib_consts,
        cfg.private,
        _scope(cfg, proj_consts, lib_consts, allowed),
    )
    for p, lib in consts:
        out[allow_key(p, lib.qualname)] = (
            f"{p.where()} {p.qualname} = {p.value!r} redefines "
            f"{lib.qualname} ({lib.where()})"
        )
    if cfg.behaviour:
        project = behaviour.project_candidates(files)
        narrow = None if allowed is None else _narrow(cfg, by_name, allowed)
        found = behaviour.find(
            project,
            idx,
            kw["jobs"],
            cfg.cache,
            cfg.ambiguous,
            cfg.progress,
            cfg.child_memory or None,
            narrow,
        )
        for f in found:
            out.setdefault(f.key(), str(f))
    if cfg.vectorize:
        for f in vectorize.find(files, cfg).values():
            out.setdefault(f.key(), str(f))
    return out, owners


def report(cfg):
    """{allowlist key: message} of every project function and constant that
    duplicates one in `cfg.dists` (in Config.package_scope for package code), if
    `cfg.self_join` another project one, and if `cfg.behaviour` every project
    function that behaves like a library callable."""
    return scan(cfg)[0]


@dataclass
class Result:
    """Outcome of checking a report against an allowlist."""

    found: dict
    new: dict
    stale: list
    unreasoned: list
    invalid: list = field(default_factory=list)

    @property
    def ok(self):
        return not (self.new or self.stale or self.unreasoned or self.invalid)

    def __str__(self):
        parts = []
        if self.new:
            parts += [*sorted(self.new.values()), "", HOW]
        if self.stale:
            parts += ["", "remove from [tool.pysayme.allow], they no longer match:"]
            parts += [f"  {k}" for k in self.stale]
        if self.unreasoned:
            parts += ["", "[tool.pysayme.allow] entries need a reason:"]
            parts += [f"  {k}" for k in self.unreasoned]
        if self.invalid:
            parts += ["", "[tool.pysayme.allow] entries that are malformed or false:"]
            parts += [f"  {k}" for k in self.invalid]
        return "\n".join(parts).strip("\n")

    def problems(self):
        """This Result without its findings: only the allowlist's problems."""
        return Result({}, {}, self.stale, self.unreasoned, self.invalid)


def check(cfg, found=None, owners=None):
    """Result of `cfg`: new duplicates, and allowlist entries that are stale (so the
    list only shrinks), lack a reason, are malformed, or claim what is false."""
    if found is None:
        found, owners = scan(cfg)
    allow = cfg.allow
    verify = claims.Verifier(cfg, owners)
    invalid = []
    for k, entry in sorted(allow.items()):
        bad = claims.malformed(entry)
        why = [bad] if bad else verify.problems(k, entry, k in found)
        invalid += [f"{k}: {w}" for w in why]
    return Result(
        found=found,
        new={k: v for k, v in found.items() if k not in allow},
        stale=sorted(set(allow) - set(found)),
        unreasoned=sorted(k for k, r in allow.items() if not claims.reason(r)),
        invalid=invalid,
    )
