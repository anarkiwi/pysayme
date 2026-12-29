"""``[tool.pysayme]`` configuration and dependency discovery."""

from __future__ import annotations

import tomllib
from collections import defaultdict
from dataclasses import dataclass, field, fields
from fnmatch import fnmatch
from importlib import metadata
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

from . import extract, match
from .sources import STDLIB
from .pyproject import has_section  # pylint: disable=unused-import
from .vecexpr import EXCLUDE
from .trace import MIN_BYTES, OUTPUT

SELF = "pysayme"
TOOL_DISTS = (
    "black",
    "build",
    "coverage",
    "hatch*",
    "maturin",
    "pip",
    "pylint",
    "pytest",
    "pytest-*",
    "setuptools",
    "twine",
    "wheel",
)
TEST_PATHS = (
    "tests/*",
    "test/*",
    "*/tests/*",
    "*/test/*",
    "test_*.py",
    "*/test_*.py",
    "*_test.py",
    "conftest.py",
    "*/conftest.py",
    "tools/*",
    "scripts/*",
    "benchmarks/*",
    "examples/*",
    "docs/*",
)
TESTS = {"copy": 0.6, "inlined": 0.8, "min-shingles": 16, "min-inlined": 40}


@dataclass
class Config:
    """What to check against what, and the matcher's thresholds."""

    base: Path = Path(".")
    roots: list = field(default_factory=lambda: ["."])
    dists: list = field(default_factory=list)
    runtime: list | None = None
    optional: list = field(default_factory=list)
    project: dict = field(default_factory=dict)
    test_paths: list = field(default_factory=lambda: list(TEST_PATHS))
    tool_dists: list = field(default_factory=lambda: list(TOOL_DISTS))
    allow: dict = field(default_factory=dict)
    exclude: dict = field(default_factory=dict)
    ignore_dists: dict = field(default_factory=dict)
    redundant: list = field(default_factory=list)
    stdlib: bool = False
    strict_reasons: bool = False
    strict_roots: bool = False
    tests: dict = field(default_factory=dict)
    copy: float = match.COPY
    inlined: float = match.INLINED
    min_shingles: int = 12
    min_inlined: int = match.MIN_INLINED
    shingle: int = extract.K
    private: bool = False
    ambiguous: bool = False
    self_join: bool = True
    behaviour: bool = False
    edge_probes: bool = False
    jobs: int = 0
    child_memory: int = 0
    cache: bool = True
    introspect: bool = True
    progress: bool = True
    vectorize: bool = False
    vectorize_min_trip: int = 64
    vectorize_confidence: str = "proved"
    vectorize_exclude: list = field(default_factory=lambda: list(EXCLUDE))
    array_libs: list = field(default_factory=lambda: ["numpy", "scipy"])
    trace: bool = False
    trace_pure: list = field(default_factory=list)
    trace_primitives: list = field(default_factory=list)
    trace_forwarders: list = field(default_factory=list)
    trace_ignore: list = field(default_factory=list)
    trace_children: bool = True
    trace_memory: bool = False
    trace_output: str = OUTPUT
    trace_min_bytes: int = MIN_BYTES
    trace_tests: bool = False
    trace_pytest_args: list = field(default_factory=list)

    reached: set | None = None

    def includes(self, path, location):
        """Whether the selected tests reached this qualified name or line number."""
        return self.reached is None or (path, location) in self.reached

    def test_thresholds(self):
        """(copy, inlined, min-shingles, min-inlined) for test code: TESTS
        overridden by ``[tool.pysayme.tests]``."""
        t = {**TESTS, **self.tests}
        return t["copy"], t["inlined"], t["min-shingles"], t["min-inlined"]

    def wide(self, rel):
        """Whether project path `rel` is test or tool code, matched against every
        distribution rather than only the package's."""
        return any(fnmatch(rel, pat) for pat in self.test_paths)

    def package_scope(self, imported, tops):
        """Canonical names of the distributions package code is matched against:
        the runtime ones, and the optional ones one of whose top-level modules
        (`tops`, {name: set}) is in `imported`; None when every one is."""
        if self.runtime is None:
            return None
        return {canonicalize_name(n) for n in self.runtime} | {
            canonicalize_name(n)
            for n in self.optional
            if set(tops.get(n, ())) & set(imported)
        }


def _requirement(line):
    try:
        return Requirement(line).name
    except InvalidRequirement:
        return None


def requirement_names(path):
    """Distribution names a requirements file names, following ``-r`` includes."""
    path = Path(path)
    out = []
    text = path.read_text(encoding="utf-8").replace("\\\n", " ")
    for line in text.splitlines():
        line = line.split(" #", 1)[0].strip()
        opt, _, arg = line.partition(" ")
        if opt in ("-r", "--requirement"):
            out += requirement_names(path.parent / arg.strip())
        elif line and not line.startswith(("#", "-")):
            name = _requirement(line.split(" --", 1)[0])
            if name:
                out.append(name)
    return out


def project_requirements(project, runtime=True, extras=True):
    """Requirements of a PEP 621 ``[project]`` table's `runtime` dependencies and
    `extras`; lines that do not parse are skipped."""
    lines = list(project.get("dependencies", [])) if runtime else []
    for extra in project.get("optional-dependencies", {}).values() if extras else ():
        lines += extra
    out = []
    for line in lines:
        try:
            out.append(Requirement(line))
        except InvalidRequirement:
            continue
    return out


def project_dependencies(project, runtime=True, extras=True):
    """Names of a PEP 621 ``[project]`` table's `runtime` dependencies and
    `extras`."""
    return [r.name for r in project_requirements(project, runtime, extras)]


def dependents(name):
    """Canonical names of the installed distributions that require `name`, directly
    or through other installed distributions, outside extras."""
    if not name:
        return set()
    users = defaultdict(set)
    for dist in metadata.distributions():
        me = dist.metadata["Name"]
        for line in (dist.requires or ()) if me else ():
            try:
                req = Requirement(line)
            except InvalidRequirement:
                continue
            if req.marker is None or req.marker.evaluate({"extra": ""}):
                users[canonicalize_name(req.name)].add(canonicalize_name(me))
    root = canonicalize_name(name)
    seen, todo = set(), [root]
    while todo:
        for d in users.get(todo.pop(), ()):
            if d not in seen:
                seen.add(d)
                todo.append(d)
    return seen - {root}


def tooling(name, patterns):
    """Whether distribution `name` matches one of the `fnmatch` `patterns`."""
    c = canonicalize_name(name)
    return any(fnmatch(c, canonicalize_name(p)) for p in patterns)


def installed(name):
    try:
        metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return False
    return True


def unique(names, drop=()):
    seen = {canonicalize_name(d) for d in drop}
    out = []
    for n in names:
        c = canonicalize_name(n)
        if c not in seen:
            seen.add(c)
            out.append(n)
    return out


def discover_dists(cfg, doc, base):
    """(dists, runtime, optional): ``dists``, else ``requirements`` file names, else
    installed ``[project]`` dependencies (`runtime`, else None) and extras, else
    ``requirements.txt``; less non-runtime ``tool-dists`` unless named in ``dists``,
    pysayme and non-runtime dependents of the project; plus ``extra-dists``."""
    project = doc.get("project", {})
    runtime = optional = None
    if "dists" in cfg:
        names = list(cfg["dists"])
    elif "requirements" in cfg:
        reqs = cfg["requirements"]
        reqs = [reqs] if isinstance(reqs, str) else reqs
        names = [n for r in reqs for n in requirement_names(base / r)]
    else:
        runtime = [
            n for n in project_dependencies(project, extras=False) if installed(n)
        ]
        optional = [n for n in project_dependencies(project, False) if installed(n)]
        names = runtime + optional
        if not names:
            runtime = optional = None
            if (base / "requirements.txt").is_file():
                names = requirement_names(base / "requirements.txt")
    drop = list(cfg.get("ignore-dists", []))
    if project.get("name"):
        drop.append(project["name"])
    declared = {
        canonicalize_name(n) for n in project_dependencies(project, extras=False)
    }
    auto = [SELF, *(dependents(project.get("name")) - declared)]
    if "dists" not in cfg:
        keep = {canonicalize_name(n) for n in runtime or ()}
        tools = cfg.get("tool-dists", TOOL_DISTS)
        auto += [
            n for n in names if canonicalize_name(n) not in keep and tooling(n, tools)
        ]
    names = unique(unique(names, drop + auto) + list(cfg.get("extra-dists", [])), drop)
    kept = {canonicalize_name(n) for n in names}
    if runtime is not None:
        runtime = [n for n in unique(runtime) if canonicalize_name(n) in kept]
        optional = [
            n for n in unique(optional, runtime) if canonicalize_name(n) in kept
        ]
    return names, runtime, optional or []


def redundant_ignores(cfg, project):
    """The ``ignore-dists`` entries that drop nothing wherever the project is
    installed: pysayme itself, and with discovered ``dists`` a ``tool-dists`` match
    that is not a runtime dependency."""
    declared = {
        canonicalize_name(n) for n in project_dependencies(project, extras=False)
    }
    tools = () if "dists" in cfg else cfg.get("tool-dists", TOOL_DISTS)
    return [
        n
        for n in cfg.get("ignore-dists", ())
        if canonicalize_name(n) == SELF
        or (canonicalize_name(n) not in declared and tooling(n, tools))
    ]


_DERIVED = (
    "reached",
    "base",
    "progress",
    "runtime",
    "optional",
    "project",
    "redundant",
)
_KEYS = {
    f.name.replace("_", "-"): f.name for f in fields(Config) if f.name not in _DERIVED
}
_KEYS["self"] = _KEYS.pop("self-join")
_REASONED = ("exclude", "ignore-dists")


def reasoned(key, value):
    """{entry: reason} of a narrowing key's list (no reasons) or table form."""
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, (list, tuple)):
        return dict.fromkeys(value, "")
    raise ValueError(f"[tool.pysayme] {key} must be a list or a table of reasons")


def _tests(value):
    if not isinstance(value, dict):
        raise ValueError("[tool.pysayme.tests] must be a table")
    unknown = set(value) - set(TESTS)
    if unknown:
        raise ValueError(
            f"unknown [tool.pysayme.tests] keys: {', '.join(sorted(unknown))}"
        )
    return dict(value)


def load_config(pyproject="pyproject.toml", discover=True, **overrides):
    """Config from `pyproject`'s ``[tool.pysayme]``; `overrides` that are not None
    win. Paths are relative to the file's directory. Without `discover` the
    distributions are not looked up, and `dists` is empty: the table alone, read
    and checked."""
    path = Path(pyproject)
    doc = {}
    if path.is_file():
        with open(path, "rb") as f:
            doc = tomllib.load(f)
    cfg = dict(doc.get("tool", {}).get("pysayme", {}))
    for key in _REASONED:
        if key in cfg:
            cfg[key] = reasoned(key, cfg[key])
    if "tests" in cfg:
        cfg["tests"] = _tests(cfg["tests"])
    base = path.resolve().parent
    if overrides.get("dists") is not None:
        cfg["dists"] = overrides.pop("dists")
    kw = {_KEYS[k]: v for k, v in cfg.items() if k in _KEYS and k != "dists"}
    kw.update({k: v for k, v in overrides.items() if v is not None})
    unknown = set(cfg) - set(_KEYS) - {"requirements", "extra-dists"}
    if unknown:
        raise ValueError(f"unknown [tool.pysayme] keys: {', '.join(sorted(unknown))}")
    dists, runtime, optional = (
        discover_dists(cfg, doc, base) if discover else ([], None, [])
    )
    if kw.get("stdlib"):
        dists = [*dists, STDLIB]
        runtime = runtime if runtime is None else [*runtime, STDLIB]
    return Config(
        base=base,
        dists=dists,
        runtime=runtime,
        optional=optional,
        project=doc.get("project", {}),
        redundant=redundant_ignores(cfg, doc.get("project", {})),
        **kw,
    )
