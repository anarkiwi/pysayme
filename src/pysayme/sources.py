"""Finding and indexing the Python files of installed distributions and of a project,
with per-distribution indexes cached on disk."""

from __future__ import annotations

import functools
import hashlib
import multiprocessing
import importlib.util
import os
import pickle
import subprocess
import sys
import sysconfig
import tempfile
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fnmatch import fnmatch
from importlib import metadata
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from tqdm import tqdm

from . import extract, runtime

INDEX_VERSION = 13
SOURCE_SUFFIXES = (".py", ".pyi")
PARALLEL_MIN_FILES = 64
_SKIP_DIRS = frozenset(("tests", "test", "testing", "__pycache__"))
#: The name the standard library is indexed under, beside the distributions.
STDLIB = "stdlib"
#: Top-level standard library names left out: importing them acts (a browser, a
#: window, printed text), or they are tooling and not an API a project would copy.
_STDLIB_SKIP = frozenset(
    (
        "__hello__",
        "__phello__",
        "antigravity",
        "ensurepip",
        "idlelib",
        "lib2to3",
        "pydoc_data",
        "this",
        "tkinter",
        "turtle",
        "turtledemo",
        "venv",
    )
)


def _skip_lib(rel):
    parts = PurePosixPath(rel).parts
    return rel.endswith(("__main__.py", "conftest.py")) or any(
        p in _SKIP_DIRS or p.startswith("test_") for p in parts
    )


def module_name(rel):
    """Dotted module of a path relative to its import root."""
    mod = ".".join(PurePosixPath(rel).with_suffix("").parts)
    return mod.removesuffix(".__init__")


@functools.lru_cache(maxsize=1)
def _packages(_path):
    """``metadata.packages_distributions()``, which reads every installed distribution's
    metadata, read once for an import path `_path`."""
    return metadata.packages_distributions()


def _top_level(dist):
    packages = _packages(tuple(sys.path))
    names = {k for k, v in packages.items() if dist.metadata["Name"] in v}
    for name in sorted(names):
        spec = importlib.util.find_spec(name)
        if spec is None:
            continue
        if spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                root = Path(loc).parent
                for p in sorted(Path(loc).rglob("*.py*")):
                    if p.suffix in SOURCE_SUFFIXES:
                        yield p, p.relative_to(root).as_posix()
        elif spec.origin and spec.origin.endswith(".py"):
            yield Path(spec.origin), Path(spec.origin).name


def stdlib_files():
    """(path, ``stdlib/rel``, module) of the standard library's importable non-test
    .py files: its top-level modules and packages, less `_STDLIB_SKIP` and the
    directories that are not packages (``site-packages``, ``lib-dynload``)."""
    root = Path(sysconfig.get_paths()["stdlib"])
    found = []
    for top in sorted(root.iterdir()):
        if not top.stem.isidentifier() or top.stem in _STDLIB_SKIP:
            continue
        if top.suffix == ".py":
            found.append(top)
        elif (top / "__init__.py").is_file():
            found += sorted(top.rglob("*.py"))
    rels = [(p, p.relative_to(root).as_posix()) for p in found]
    return [
        (p, f"{STDLIB}/{rel}", module_name(rel))
        for p, rel in rels
        if not _skip_lib(rel)
    ]


def dist_files(name):
    """(path, ``dist/rel``, module) of the importable non-test .py and .pyi files of
    the installed distribution `name`, or None when it is not installed; of the
    standard library for `STDLIB`."""
    if name == STDLIB:
        return stdlib_files()
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return None
    found = [
        (Path(dist.locate_file(f)), f.as_posix())
        for f in dist.files or ()
        if f.suffix in SOURCE_SUFFIXES and ".." not in f.parts
    ]
    if not found:
        found = list(_top_level(dist))
    return [
        (path, f"{name}/{rel}", module_name(rel))
        for path, rel in found
        if not _skip_lib(rel) and path.is_file()
    ]


class Index(NamedTuple):
    """One distribution's functions, constants, Module records, runtime exports
    {(module, name): exporting modules}, compiled public callables, public
    callables that can be probed, API modules (api_modules), and its cache
    key."""

    funcs: list
    consts: list
    modules: list
    exports: dict
    compiled: list
    callables: list
    api: frozenset
    key: str | None


def index_file(entry, min_shingles=12, k=extract.K, detail=False):
    """(functions, constants, [Module]) of one (path, display, module) entry; a
    ``.pyi`` stub contributes its Module record only. `detail` as in
    extract.functions."""
    tree = extract.parse(entry[0])
    if tree is None:
        return [], [], []
    return _indexed(tree, entry, min_shingles, k, detail)


def _indexed(tree, entry, min_shingles, k, detail):
    path, display, module = entry
    path = Path(path)
    package = path.stem == "__init__"
    info = [extract.module_info(tree, module, package)]
    if path.suffix == ".pyi":
        return [], [], info
    return (
        extract.functions(tree, display, module, min_shingles, k, detail, package),
        extract.constants(tree, display, module),
        info,
    )


def project_file(entry, min_shingles=12, k=extract.K, detail=True, inspect_tree=None):
    """index_file() of a project's file and, from the same parse, extract.facts() of
    it: (functions, constants, [Module], facts), the facts None when it does not
    parse."""
    tree = extract.parse(entry[0])
    if tree is None:
        return [], [], [], None
    facts = extract.facts(tree)
    if inspect_tree:
        facts = facts, inspect_tree(tree)
    return (*_indexed(tree, entry, min_shingles, k, detail), facts)


def _star(args):
    one, *rest = args
    return one(*rest)


def index_each(
    entries,
    desc,
    jobs=None,
    min_shingles=12,
    k=extract.K,
    progress=True,
    detail=False,
    one=index_file,
):
    """`one` (index_file) of each of `entries`, in one process pool when many."""
    jobs = jobs or runtime.cpu_total()
    work = [(one, e, min_shingles, k, detail) for e in entries]
    opts = {"desc": desc, "unit": "file", "total": len(work), "leave": False}
    opts.update(file=sys.stderr, disable=None if progress else True)
    if jobs > 1 and len(work) >= PARALLEL_MIN_FILES:
        ctx = multiprocessing.get_context(
            "spawn" if sys.platform == "darwin" else "forkserver"
        )
        with ProcessPoolExecutor(jobs, mp_context=ctx) as pool:
            chunk = max(1, len(work) // (4 * jobs))
            return list(tqdm(pool.map(_star, work, chunksize=chunk), **opts))
    return list(tqdm(map(_star, work), **opts))


def _concat(results):
    funcs, consts, mods = [], [], []
    for f, c, m in results:
        funcs += f
        consts += c
        mods += m
    return funcs, consts, mods


def index_files(
    entries, desc, jobs=None, min_shingles=12, k=extract.K, progress=True, detail=False
):
    """Concatenated (functions, constants, Modules) of `entries`."""
    return _concat(index_each(entries, desc, jobs, min_shingles, k, progress, detail))


def index_project(entries, inspect_tree=None, **kw):
    """(functions, constants, facts) of a project's `entries`, each file parsed once:
    the functions with their detail, and extract.facts() of each entry in order, None
    where it does not parse. `kw` as index_each's."""
    one = functools.partial(project_file, inspect_tree=inspect_tree)
    each = index_each(entries, "project", detail=True, one=one, **kw)
    funcs, consts, _ = _concat(r[:3] for r in each)
    return funcs, consts, [r[3] for r in each]


def cache_dir():
    env = os.environ.get("PYSAYME_CACHE")
    if env:
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "pysayme"


def _cache_key(name, entries, params):
    h = hashlib.sha256(repr((INDEX_VERSION, name, params)).encode())
    for path, display, module in entries:
        st = path.stat()
        h.update(f"{display}\0{module}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def canonical(name):
    """The installed distribution `name`'s own spelling of its name; `STDLIB` is its
    own."""
    return name if name == STDLIB else metadata.distribution(name).metadata["Name"]


def load(path):
    """The object pickled at `path`, or None."""
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError):
        return None


def save(path, obj):
    """Pickle `obj` to `path` atomically, warning when it cannot."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            pickle.dump(obj, f, pickle.HIGHEST_PROTOCOL)
        os.replace(f.name, path)
    except OSError as e:
        warnings.warn(f"pysayme: cannot cache {path.name}: {e}")


def build(
    found,
    jobs=None,
    min_shingles=12,
    k=extract.K,
    cache=True,
    progress=True,
    introspect=True,
):
    """Index of each (name, entries) of `found`, cached by the size and mtime of
    each file. Uncached distributions are parsed in one process pool and their
    public modules imported by `jobs` workers; `introspect` adds what they export.
    An index one of whose modules cost its child (runtime.collect) is not cached,
    as another run may import it."""
    jobs = jobs or runtime.cpu_total()
    params = (min_shingles, k, introspect, sys.version)
    keys = [_cache_key(n, e, params) if cache else None for n, e in found]
    paths = [
        cache_dir() / f"{canonical(n)}-{key}.pkl" if key else None
        for (n, _), key in zip(found, keys)
    ]
    out = [load(p) if p is not None else None for p in paths]
    todo = [i for i, got in enumerate(out) if got is None]
    flat = [(i, e) for i in todo for e in found[i][1]]
    parsed = defaultdict(list)
    each = (
        index_each([e for _, e in flat], "index", jobs, min_shingles, k, progress)
        if flat
        else []
    )
    for (i, _), r in zip(flat, each):
        parsed[i].append(r)
    modules = sorted(
        {m for i in todo for m in runtime.public_modules(found[i][1])}
        if introspect
        else ()
    )
    collected = (
        runtime.collect(modules, progress=progress, jobs=jobs) if modules else {}
    )
    lost = set(modules).difference(collected)
    for i in todo:
        entries = found[i][1]
        own = {m for _, _, m in entries}
        mine = {m: v for m, v in collected.items() if m in own}
        funcs, consts, mods = _concat(parsed[i])
        api = api_modules(mods, runtime.links(mine))
        rt = runtime.resolve(entries, mine, api) if introspect else ({}, [], [])
        out[i] = Index(funcs, consts, mods, *rt, api, keys[i])
        if paths[i] is not None and not lost & own:
            save(paths[i], out[i])
    return out


def dist_index(name, **kw):
    """Index of installed distribution `name`; None when it is not installed."""
    entries = dist_files(name)
    return None if entries is None else build([(name, entries)], **kw)[0]


def _merged(modules):
    """{name: Module} of `modules`, a ``.pyi`` record merged with its module's."""
    mods = {}
    for m in modules:
        old = mods.get(m.name)
        if old is not None:
            known = [r for r in (old, m) if r.all_names is not None]
            m = extract.Module(
                m.name,
                old.imports + m.imports,
                old.stars + m.stars,
                old.bound | m.bound,
                frozenset().union(*(r.all_names for r in known)) if known else None,
                tuple(x for r in known for x in r.all_from),
                old.declared or m.declared,
                old.explicit | m.explicit,
            )
        mods[m.name] = m
    return mods


def _exported(mods):
    """{name: names it exports} of {name: Module} `mods`: its ``__all__`` and
    ``import x as x`` re-exports or, without a known ``__all__``, its public bound
    names, ``*`` imports and ``X.__all__`` references followed to a fixed point."""
    exported = dict.fromkeys(mods, frozenset())
    changed = True
    while changed:
        changed = False
        for name, m in mods.items():
            base, via = (
                (m.bound, m.stars)
                if m.all_names is None
                else (m.all_names | m.explicit, m.all_from)
            )
            new = base.union(*(exported.get(s, ()) for s in via))
            if new != exported[name]:
                exported[name] = new
                changed = True
    return exported


def exported_names(modules):
    """{module: names it exports} of the Module records `modules`."""
    return _exported(_merged(modules))


def reexports(modules):
    """(exporter, source, name, alias) of each re-export of `modules` (a ``.pyi``
    record merged with its module's), ``*`` imports expanded, filtered by the
    exporter's exported names (_exported)."""
    mods = _merged(modules)
    exported = _exported(mods)
    out = []
    for name, m in mods.items():
        allowed = exported[name]
        out += [(name, *r) for r in m.imports if r[2] in allowed]
        out += [
            (name, s, n, n)
            for s in m.stars
            for n in exported.get(s, ())
            if n in allowed
        ]
    return out


def api_modules(modules, links=()):
    """The modules of one distribution's Module records `modules` its users reach:
    its public top-level modules, and each public module another reached one
    exports by name (statically, or by the runtime `links` (parent, child)). A
    distribution that assigns ``__all__`` nowhere declares no API, so all its
    public modules count."""
    mods = _merged(modules)
    public = {n for n in mods if not extract.private_module(n)}
    if not any(m.declared for m in mods.values()):
        return frozenset(public)
    edges = defaultdict(set)
    for parent, names in _exported(mods).items():
        edges[parent].update(f"{parent}.{n}" for n in names)
    for parent, child in links:
        edges[parent].add(child)
    seen = {n for n in public if "." not in n}
    todo = list(seen)
    while todo:
        for child in edges.get(todo.pop(), ()):
            if child in public and child not in seen:
                seen.add(child)
                todo.append(child)
    return frozenset(seen)


def public_paths(reexp, exports=None, owner=None, api=None, exported=None):
    """{(module, name): module}: the shortest public module (own, then lexicographic
    on ties) of each definition's own and exporters, via static chains or runtime
    `exports`. With `owner` {module: distribution}, exporters count only in the
    definition's distribution and top-level package, unless that is private. With
    `api` (api_modules) and `exported` (exported_names), modules that are API and
    export the name come first."""
    owner = owner or {}

    def counts(exporter, src):
        top, src_top = exporter.split(".", 1)[0], src.split(".", 1)[0]
        same = top == src_top or src_top.startswith("_")
        return exporter != src and same and owner.get(exporter) == owner.get(src)

    edges = defaultdict(set)
    for exporter, src, name, alias in reexp:
        if alias == name:
            edges[src, name].add(exporter)
    for key, mods in (exports or {}).items():
        edges[key] |= mods
    edges = {k: {e for e in v if counts(e, k[0])} for k, v in edges.items()}
    best = {}
    for src, name in list(edges):
        seen, todo = set(), [src]
        while todo:
            for e in edges.get((todo.pop(), name), ()):
                if e not in seen:
                    seen.add(e)
                    todo.append(e)
        public = [m for m in seen | {src} if not extract.private_module(m)]
        if public:
            top = min(
                (not is_api(m, src, name, api, exported), m.count("."), m != src, m)
                for m in public
            )[3]
            if top != src:
                best[src, name] = top
    return best


def is_api(module, src, name, api, exported):
    """Whether `name`, defined in `src`, is API at `module`: always without `api`;
    else `module` is in `api` and, when it is `src`, exports `name`."""
    if api is None:
        return True
    return module in api and (module != src or name in exported.get(src, ()))


def _publish(items, best, api=None, exported=None):
    """`items` renamed to their public import path; those only reachable through a
    private module, or with `api`, through no API module, are marked not public."""
    for it in items:
        mod, _, qual = it.qualname.partition(":")
        name = qual.split(".", 1)[0]
        top = best.get((mod, name), mod)
        it.qualname = f"{top}:{qual}"
        it.public = (
            it.public
            and not extract.private_module(top)
            and is_api(top, mod, name, api, exported)
        )
    return items


def indexes(dists, **kw):
    """Index of each installed distribution of `dists`; names not installed are
    warned and skipped."""
    return list(indexes_by_name(dists, **kw).values())


def indexes_by_name(dists, **kw):
    """{name: Index} of each installed distribution of `dists`, in order; names not
    installed are warned and skipped."""
    found = []
    for name in dists:
        entries = dist_files(name)
        if entries is None:
            warnings.warn(f"pysayme: distribution {name!r} is not installed")
        else:
            found.append((name, entries))
    return dict(zip((n for n, _ in found), build(found, **kw)))


def naming(idx):
    """public_paths of the Index list `idx`, static and runtime exports merged."""
    return _naming(idx)[0]


def _naming(idx):
    """(public_paths, API modules, exported names) of the Index list `idx`."""
    exports = defaultdict(set)
    for i in idx:
        for key, mods in i.exports.items():
            exports[key] |= mods
    owner = {m.name: n for n, i in enumerate(idx) for m in i.modules}
    modules = [m for i in idx for m in i.modules]
    api = frozenset().union(*(i.api for i in idx))
    exported = exported_names(modules)
    best = public_paths(reexports(modules), exports, owner, api, exported)
    return best, api, exported


def library_index(dists, **kw):
    """Concatenated (functions, constants) of the installed distributions `dists`,
    named by their public import path."""
    return publish(indexes(dists, **kw))


def publish(idx):
    """Concatenated (functions, constants) of the Index list `idx`, named by their
    public import path."""
    best, api, exported = _naming(idx)
    funcs = [f for i in idx for f in i.funcs]
    consts = [c for i in idx for c in i.consts]
    return _publish(funcs, best, api, exported), _publish(consts, best, api, exported)


def renames(idx):
    """{dotted name: dotted name it is another name for} of the renaming
    re-exports (``from M import a as b``) in the Index list `idx`."""
    return {
        f"{m.name}.{local}": f"{src}.{name}"
        for i in idx
        for m in i.modules
        for src, name, local in m.imports
        if name != local
    }


def compiled_callables(dists, **kw):
    """[runtime.Compiled] public callables of `dists` that have no Python source."""
    return [c for i in indexes(dists, **kw) for c in i.compiled]


def _git_files(roots, base):
    try:
        out = subprocess.run(
            [
                "git",
                "--literal-pathspecs",
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
            ]
            + ["--", *map(str, roots)],
            cwd=base,
            capture_output=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return [p for p in out.decode().split("\0") if p]


def _walk_files(roots, base):
    for root in roots:
        top = Path(base, root)
        if top.is_file():
            yield top.relative_to(base).as_posix()
        for dirpath, dirs, files in os.walk(top):
            dirs[:] = sorted(
                d
                for d in dirs
                if not d.startswith(".")
                and d != "__pycache__"
                and not Path(dirpath, d, "pyvenv.cfg").exists()
            )
            for fn in sorted(files):
                yield Path(dirpath, fn).relative_to(base).as_posix()


def _project_paths(roots, base):
    """Query each external checkout in its own Git context."""
    groups = defaultdict(list)
    for root in roots:
        path = Path(os.path.abspath(base / root))
        anchor = path if path.is_dir() else path.parent
        groups[anchor].append(path.relative_to(anchor))
    for anchor, paths in groups.items():
        rels = _git_files(paths, anchor)
        if rels is None:
            rels = _walk_files(paths, anchor)
        for rel in rels:
            yield rel if anchor == base else os.path.relpath(anchor / rel, base)


def project_files(roots, base=".", exclude=()):
    """(path, relative posix path, "") of the project's .py files under `roots`:
    git's tracked and unignored files when `base` is in a work tree, else a walk."""
    base = Path(base).resolve()
    seen = set()
    out = []
    for rel in _project_paths(roots, base):
        if not rel.endswith(".py") or rel in seen:
            continue
        if any(fnmatch(rel, pat) for pat in exclude):
            continue
        seen.add(rel)
        path = base / rel
        if path.is_file():
            out.append((path, rel, ""))
    return sorted(out, key=lambda e: e[1])


def unchecked(roots, base=".", exclude=()):
    """[(group, files)] of the project's .py files under `base` that no root
    covers and no `exclude` glob names: each grouped under its highest directory
    holding no checked file (or by itself), in path order."""
    base = Path(base).resolve()
    if roots and all(
        not Path(os.path.abspath(base / root)).is_relative_to(base) for root in roots
    ):
        return []
    covered = {rel for _, rel, _ in project_files(roots, base, exclude)}
    dirs = {str(d) for rel in covered for d in PurePosixPath(rel).parents}
    groups = defaultdict(int)
    for _, rel, _ in project_files(["."], base, exclude):
        if rel in covered:
            continue
        parts = PurePosixPath(rel).parts
        group = rel
        for i in range(1, len(parts)):
            if "/".join(parts[:i]) not in dirs:
                group = "/".join(parts[:i]) + "/"
                break
        groups[group] += 1
    return sorted(groups.items())
