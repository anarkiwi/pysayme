"""``[tool.pysayme.allow]`` entries: a reason string, or a table with a reason and
claims pysayme checks (``claim`` and ``until``)."""

from __future__ import annotations

import ast
from functools import cached_property
from importlib import metadata
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from . import config, extract, sources
from .behaviour import importable
from .policy import KEYS as _FACT_KEYS
from .trace import REPEAT

#: Prefixes of the keys a run judges rather than the code: a traced run's repeats, and the
#: memory facts' verdicts (`pysayme.policy.verdict`).
JUDGED = (REPEAT,) + tuple(p for ps in _FACT_KEYS.values() for p in ps)

CLAIMS = ("downstream", "optional-extra", "parity", "reference")
KEYS = frozenset(("reason", "claim", "until"))
_FLOORS = (">=", "==", "~=", "===", ">")


def repeat(key):
    """Whether allowlist `key` names computation a traced run repeated
    (``repeat:path:qualname -> op``) rather than duplicated code."""
    return key.startswith(REPEAT)


def judged(key):
    """Whether allowlist `key` names what a run judged (`JUDGED`), not duplicated code."""
    return key.startswith(JUDGED)


def reason(entry):
    """The stripped reason of an allowlist value, or "" when it has none."""
    text = entry.get("reason") if isinstance(entry, dict) else entry
    return text.strip() if isinstance(text, str) else ""


def malformed(entry, key=""):
    """Why an allowlist value (of `key`) is not a reason or a valid table, or None."""
    if isinstance(entry, str):
        return None
    if not isinstance(entry, dict):
        return f"must be a reason or a table, not {type(entry).__name__}"
    unknown = sorted(set(entry) - KEYS)
    if unknown:
        return f"unknown key(s) {', '.join(unknown)}; use {', '.join(sorted(KEYS))}"
    claim = entry.get("claim")
    if claim is not None:
        bad = _claimed(claim, key)
        if bad:
            return bad
    until = entry.get("until")
    if until is not None:
        try:
            Requirement(until)
        except (InvalidRequirement, TypeError):
            return f"until {until!r} is not a requirement such as 'numpy>=2'"
    return None


def _claimed(claim, key):
    """Why `claim` cannot be made of `key`, or None."""
    if judged(key):
        prefix = key.partition(":")[0] + ":"
        return f"claim {claim!r} cannot apply to a {prefix} key; give only a reason"
    if claim not in CLAIMS:
        return f"unknown claim {claim!r}; use one of {', '.join(CLAIMS)}"
    return None


def floor(req):
    """The highest lower bound of requirement `req`'s specifier, or None."""
    out = None
    for spec in req.specifier:
        if spec.operator in _FLOORS:
            try:
                v = Version(spec.version.removesuffix(".*"))
            except InvalidVersion:
                continue
            out = v if out is None or v > out else out
    return out


def _sides(key):
    left, _, right = key.removeprefix(REPEAT).partition(" -> ")
    return left, right


def _local(side):
    return side.partition(":")[0].endswith(".py")


class Verifier:
    """Checks the claims of allowlist entries against the project `cfg`.
    `owners` maps top-level modules to canonical distribution names."""

    def __init__(self, cfg, owners=None):
        self.cfg = cfg
        self.owners = owners or {}

    def problems(self, key, entry, found):
        """Why `entry` (allowing `key`) is false or expired; claims that depend on
        a match are checked only when it is `found`."""
        if not isinstance(entry, dict):
            return []
        out = []
        if entry.get("until") is not None:
            out += self._until(Requirement(entry["until"]))
        claim = None if judged(key) else entry.get("claim")
        if found and claim in ("downstream", "optional-extra"):
            out += self._dependency(key, claim)
        elif found and claim == "reference":
            out += self._reference(key)
        return out

    @cached_property
    def _declared(self):
        project = self.cfg.project
        reqs = [*project.get("dependencies", [])]
        for extra in project.get("optional-dependencies", {}).values():
            reqs += extra
        out = []
        for line in reqs:
            try:
                out.append(Requirement(line))
            except InvalidRequirement:
                continue
        return out

    @cached_property
    def _runtime(self):
        names = config.project_dependencies(self.cfg.project, extras=False)
        return {canonicalize_name(n) for n in names}

    @cached_property
    def _dependents(self):
        return config.dependents(self.cfg.project.get("name"))

    def _until(self, want):
        name = canonicalize_name(want.name)
        mine = [r for r in self._declared if canonicalize_name(r.name) == name]
        if not mine:
            return [f"until {want} names a distribution [project] does not declare"]
        floors = [f for f in map(floor, mine) if f is not None]
        top = max(floors) if floors else None
        if top is not None and want.specifier.contains(top, prereleases=True):
            return [f"until {want} holds: [project] requires {want.name}>={top}"]
        return []

    def owner(self, module):
        """Canonical names of the distributions that provide `module`."""
        top = module.split(".", 1)[0]
        if top in self.owners:
            return {self.owners[top]}
        found = metadata.packages_distributions().get(top, ())
        return {canonicalize_name(d) for d in found}

    def _dependency(self, key, claim):
        target = _sides(key)[1]
        if _local(target):
            return [f"claim {claim!r} needs a dependency on the right, not {target}"]
        dists = self.owner(target.partition(":")[0])
        if not dists:
            return [f"claim {claim!r}: no installed distribution provides {target}"]
        runtime = sorted(dists & self._runtime)
        if runtime:
            where = "downstream" if claim == "downstream" else "an optional extra"
            return [
                f"claim {claim!r} is false: {', '.join(runtime)} is a runtime "
                f"dependency in [project].dependencies, not {where}"
            ]
        if claim == "downstream" and not dists & self._dependents:
            name = self.cfg.project.get("name") or "the project"
            return [
                f"claim 'downstream' is false: {', '.join(sorted(dists))} does not "
                f"require {name}"
            ]
        return []

    @cached_property
    def _references(self):
        """[(file, {(top-level package, name)})] of the test files under the
        roots: the names each imports or reads as an attribute of an import."""
        cfg = self.cfg
        out = []
        for path, rel, _ in sources.project_files(cfg.roots, cfg.base, cfg.exclude):
            if cfg.wide(rel):
                tree = extract.parse(path)
                if tree is not None:
                    out.append((rel, referenced(tree)))
        return out

    def _side(self, side):
        where, _, qual = side.partition(":")
        if _local(side):
            module = importable(self.cfg.base / where)[1]
            module = Path(module).stem if module.endswith(".py") else module
        else:
            module = where
        return module.split(".", 1)[0], set(qual.split("."))

    def _reference(self, key):
        sides = [self._side(s) for s in _sides(key)]
        for _, refs in self._references:
            if all(any((top, n) in refs for n in names) for top, names in sides):
                return []
        return [
            "claim 'reference' is false: no test file under the roots references "
            "both sides"
        ]


def referenced(tree):
    """{(top-level package, name)} a module imports, or reads as an attribute of a
    module it imports, at any depth."""
    out, aliases = set(), {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                aliases[a.asname or a.name.split(".", 1)[0]] = a.name
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            top = node.module.split(".", 1)[0]
            for a in node.names:
                out.add((top, a.name))
                aliases[a.asname or a.name] = f"{node.module}.{a.name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            base = node
            while isinstance(base, ast.Attribute):
                base = base.value
            if isinstance(base, ast.Name) and base.id in aliases:
                out.add((aliases[base.id].split(".", 1)[0], node.attr))
    return out
