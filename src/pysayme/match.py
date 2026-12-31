"""Matching project functions and constants against dependencies, and each other.

Both function relations imply a share >= ``min(copy, inlined)`` of the library
function's shingles occurs in the project function, so candidates come from library
prefix filtering (rarest shingles first) and are scored exactly with sparse products.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .extract import Func, short_name, trivial

COPY = 0.45
INLINED = 0.70
MIN_INLINED = 30
CHUNK = 1 << 18
_NONE = np.empty(0, np.uint64)


def allow_key(item, target):
    """The allowlist key of project `item` (with a path and qualname) -> `target`."""
    return f"{item.path}:{item.qualname} -> {target}"


@dataclass
class Match:
    """A project function that duplicates a dependency function."""

    project: Func
    library: Func
    kind: str
    score: float
    rivals: int = 1
    local: bool = False

    def _target(self):
        lib = self.library
        return f"{lib.path}:{lib.qualname}" if self.local else lib.qualname

    def key(self):
        return allow_key(self.project, self._target())

    def tests_alike(self):
        """Whether this is a copy pair of two pytest tests in one module."""
        p, lib = self.project, self.library
        return (
            self.local
            and self.kind == "copy"
            and p.path == lib.path
            and p.name.startswith("test")
            and lib.name.startswith("test")
        )

    def __str__(self):
        if self.local:
            verb = "duplicates" if self.kind == "copy" else "is inlined in"
            hint = (
                "; make them one test with pytest.mark.parametrize"
                if self.tests_alike()
                else ""
            )
            return (
                f"{self.project.where()} {self.project.qualname} {verb} "
                f"{self.library.where()} {self.library.qualname} "
                f"score={self.score:.2f}{hint}"
            )
        verb = "duplicates" if self.kind == "copy" else "inlines"
        return (
            f"{self.project.where()} {self.project.qualname} {verb} "
            f"{self.library.qualname} ({self.library.where()}) score={self.score:.2f}"
        )


def _incidence(sets, vocab):
    """CSR row-per-set 0/1 matrix over the sorted column vocabulary `vocab`."""
    sizes = np.fromiter((len(s) for s in sets), np.int64, len(sets))
    indptr = np.zeros(len(sets) + 1, np.int64)
    np.cumsum(sizes, out=indptr[1:])
    cols = np.searchsorted(vocab, np.concatenate(sets))
    data = np.ones(len(cols), np.float32)
    m = sparse.csr_matrix((data, cols, indptr), shape=(len(sets), len(vocab)))
    return m, sizes


def _prefix(m, sizes, rank, threshold):
    """Rows of `m` cut to their first tokens in `rank` order: enough that any set
    holding ``>= threshold * size`` of a row's tokens holds one of them."""
    rows = np.repeat(np.arange(m.shape[0]), sizes)
    order = np.lexsort((rank[m.indices], rows))
    pos = np.arange(len(order)) - m.indptr[rows]
    keep = pos < (sizes - np.ceil(threshold * sizes - 1e-9) + 1)[rows]
    sel = order[keep]
    return sparse.csr_matrix((m.data[sel], (rows[sel], m.indices[sel])), shape=m.shape)


def _overlap(p, lib, pi, li):
    """|p row ∩ lib row| of each pair, in bounded-memory chunks."""
    out = np.empty(len(pi), np.float64)
    for lo in range(0, len(pi), CHUNK):
        sl = slice(lo, lo + CHUNK)
        prod = p[pi[sl]].multiply(lib[li[sl]])
        out[sl] = np.asarray(prod.sum(axis=1)).ravel()
    return out


def _balanced(sizes, n):
    """Row bounds of at most `n` contiguous chunks with about equal total size."""
    cum = np.cumsum(sizes)
    cuts = np.searchsorted(cum, cum[-1] * np.arange(1, n) / n) if len(cum) else []
    return np.unique(np.concatenate(([0], cuts, [len(sizes)])))


def _qualify(shared, ps, ls, mine, base, own):
    """(qualifies?, inlined?, score) of pairs of sizes `ps` and `ls` that share
    `shared` shingles, by the `base` (copy, inlined, min_inlined) thresholds, or
    the `own` ones where `mine`."""
    (copy, inlined, min_inlined), (tc, ti, tm) = base, own
    jac = shared / (ps + ls - shared)
    inl = shared / ls
    is_copy = jac >= np.where(mine, tc, copy)
    is_inl = (
        ~is_copy
        & (inl >= np.where(mine, ti, inlined))
        & (ls >= np.where(mine, tm, min_inlined))
    )
    return is_copy | is_inl, is_inl, np.where(is_inl, inl, jac)


def _covers(project, library, minimum):
    """Count the token union of one occurrence per shared shingle."""
    if project.positions is None:
        return False
    width, positions = project.positions
    shared = np.isin(project.shingles, library.shingles, assume_unique=True)
    starts = np.sort(positions[shared])
    return bool(starts.size and 1 + np.minimum(np.diff(starts), width).sum() >= minimum)


def _join(
    project, library, copy, inlined, min_inlined, jobs=1, tests=None, min_shared=0
):
    """(project index, library index, inlined?, score) of every qualifying pair.

    Candidates share a token in both prefixes (Jaccard) or in the library prefix
    (containment), the AllPairs bounds; a length filter precedes exact scoring.
    Project rows are joined in size-balanced chunks on `jobs` threads. `tests`
    (bool per project row, bool per library row, (copy, inlined, min_inlined))
    gives a pair whose sides are both marked its own thresholds."""
    if tests is None:
        tests = (np.zeros(len(project), bool), np.zeros(len(library), bool), ())
    tp, tl, own = np.asarray(tests[0], bool), np.asarray(tests[1], bool), tests[2]
    base = (copy, inlined, min_inlined)
    if own and (tp.any() and tl.any()):
        lo = tuple(map(min, base, own))
    else:
        own = lo = base
    psets = [f.shingles for f in project]
    lsets = [f.shingles for f in library]
    vocab = np.unique(np.concatenate(psets + lsets))
    p, psize = _incidence(psets, vocab)
    lib, lsize = _incidence(lsets, vocab)
    df = np.bincount(p.indices, minlength=len(vocab))
    df += np.bincount(lib.indices, minlength=len(vocab))
    rank = np.empty(len(vocab), np.int64)
    rank[np.lexsort((np.arange(len(vocab)), df))] = np.arange(len(vocab))
    lo_copy, lo_inl, lo_min = lo
    big = sparse.diags((lsize >= lo_min).astype(np.float32))
    p_copy = _prefix(p, psize, rank, lo_copy)
    l_copy = _prefix(lib, lsize, rank, lo_copy).T.tocsc()
    l_inl = (big @ _prefix(lib, lsize, rank, lo_inl)).T.tocsc()

    def rows(start, stop):
        cand = (p_copy[start:stop] @ l_copy + p[start:stop] @ l_inl).tocoo()
        pi, li = cand.row + start, cand.col
        ps, ls = psize[pi], lsize[li]
        fits = ((ls >= lo_copy * ps) & (lo_copy * ls <= ps)) | (
            (ls >= lo_min) & (lo_inl * ls <= ps)
        )
        pi, li = pi[fits], li[fits]
        shared = _overlap(p, lib, pi, li)
        mine = tp[pi] & tl[li]
        ok, is_inl, score = _qualify(shared, psize[pi], lsize[li], mine, base, own)
        if min_shared:
            for n in np.flatnonzero(ok & ~is_inl & (shared < min_shared)):
                ok[n] = _covers(project[pi[n]], library[li[n]], min_shared)
        return pi[ok], li[ok], is_inl[ok], score[ok]

    bounds = _balanced(psize, 4 * max(1, jobs))
    with ThreadPoolExecutor(max(1, jobs)) as pool:
        parts = list(pool.map(rows, bounds[:-1], bounds[1:]))
    return tuple(np.concatenate(x) for x in zip(*parts))


def _rivals(pi, li, library, n, callees=True):
    """Per project function, the number of distinct shapes matched: a shingle set,
    with the free names its body references when `callees`, so copies count once
    and one template forwarding to different callees counts per callee."""
    shapes = {}
    shape = np.fromiter(
        (
            shapes.setdefault((f.shingles.tobytes(), callees and f.free), len(shapes))
            for f in library
        ),
        np.int64,
        len(library),
    )
    pairs = np.unique(np.stack([pi, shape[li]]), axis=1)[0]
    return np.bincount(pairs, minlength=n)


def _take(keep, *arrays):
    """Each of `arrays` at the rows `keep` selects."""
    return tuple(a[keep] for a in arrays)


def _calls(caller, target):
    return bool(caller.calls) and target.name in caller.calls


def identity(target, renames=()):
    """The name the callee at dotted `target` was defined under: its last
    component, after following `renames` ({dotted name: the dotted name it is
    another name for}, sources.renames)."""
    seen = set()
    while target in renames and target not in seen:
        seen.add(target)
        target = renames[target]
    return target.rsplit(".", 1)[-1]


def _named(sigs, name):
    """Each signature of `sigs` as {offset: callee name}, without the callees
    `name` gives no name."""
    out = []
    for sig in sigs:
        named = ((offset, name(target)) for offset, target in sig)
        out.append({offset: n for offset, n in named if n is not None})
    return out


def clashes(p, lib, tops, renames=()):
    """The number of shingles project `p` and library `lib` share only by calling
    different things: every occurrence in each holds the name of a call to a known
    callee (Func.callees), and no occurrence in `p` agrees with one in `lib` on the
    callees both name. A callee of `p` is known when it is imported from one of
    `tops` (top-level library modules); one that is not may be a copy of anything
    and agrees with everything."""
    if not p.callees or not lib.callees:
        return 0

    def imported(target):
        known = target.split(".", 1)[0] in tops
        return identity(target, renames) if known else None

    count = 0
    for h in p.callees.keys() & lib.callees.keys():
        mine = _named(p.callees[h], imported)
        theirs = _named(lib.callees[h], lambda target: identity(target, renames))
        count += all(a for a in mine) and not any(
            all(a[o] == b[o] for o in a.keys() & b.keys()) for a in mine for b in theirs
        )
    return count


def _consistent(project, library, pairs, thresholds, renames):
    """`pairs` (pi, li, is_inl, score) rescored without the shingles each pair
    shares only by calling different things (clashes), less the pairs that then
    no longer qualify by `thresholds` (mine per project Func, base, own, as
    _qualify)."""
    pi, li, is_inl, score = pairs
    marks, base, own = thresholds
    tops = {f.qualname.split(":", 1)[0].split(".", 1)[0] for f in library}
    clash = np.fromiter(
        (clashes(project[i], library[j], tops, renames) for i, j in zip(pi, li)),
        np.int64,
        len(pi),
    )
    hit = np.flatnonzero(clash)
    if hit.size == 0:
        return pairs
    ps = np.array([len(project[i].shingles) for i in pi[hit]])
    ls = np.array([len(library[j].shingles) for j in li[hit]])
    shared = np.array(
        [
            len(np.intersect1d(project[i].shingles, library[j].shingles, True))
            for i, j in zip(pi[hit], li[hit])
        ]
    )
    ok, inl, rescored = _qualify(shared - clash[hit], ps, ls, marks[pi[hit]], base, own)
    is_inl, score = is_inl.copy(), score.copy()
    is_inl[hit], score[hit] = inl, rescored
    keep = np.ones(len(pi), bool)
    keep[hit] = ok
    return _take(keep, pi, li, is_inl, score)


def _in_scope(pi, li, scope):
    """Pairs whose project side is wide or whose library side is in scope:
    `scope` is (bool per project item, bool per library item), or None."""
    if scope is None:
        return np.ones(len(pi), bool)
    wide, narrow = (np.asarray(x, bool) for x in scope)
    return wide[pi] | narrow[li]


def find(
    project,
    library,
    copy=COPY,
    inlined=INLINED,
    min_inlined=MIN_INLINED,
    private=False,
    ambiguous=False,
    jobs=1,
    scope=None,
    tests=None,
    renames=(),
    min_shared=12,
):
    """Best library match of each project Func that has one, best score first.

    *copy*: shingle-set Jaccard >= `copy` with at least the token coverage of
    `min_shared` consecutive shingles. *inlined*: a share >= `inlined` of a
    library function's shingles (it having >= `min_inlined`) is in the project one.
    Shingles a pair shares only by calling different things (clashes, with
    `renames` as identity takes them) are not counted as shared.
    Only public, unambiguous (unless `private`, `ambiguous`) pairs in `scope`
    (_in_scope) whose project side does not call the library side; a pair those
    shingles disqualify still counts as a shape the project Func matches. `tests`
    (bool per project Func, (copy, inlined, min_inlined)) gives marked project
    Funcs their own thresholds."""
    if not project or not library:
        return []
    base = (copy, inlined, min_inlined)
    marks, own = (np.zeros(len(project), bool), base) if tests is None else tests
    marked = None
    if tests is not None:
        marked = (marks, np.ones(len(library), bool), own)
    pi, li, is_inl, score = _join(
        project, library, copy, inlined, min_inlined, jobs, marked, min_shared
    )
    keep = _in_scope(pi, li, scope)
    pairs = _take(keep, pi, li, is_inl, score)
    rivals = _rivals(pairs[0], pairs[1], library, len(project))
    thresholds = (np.asarray(marks, bool), base, own)
    pi, li, is_inl, score = _consistent(project, library, pairs, thresholds, renames)
    keep = np.fromiter(
        (not _calls(project[i], library[j]) for i, j in zip(pi, li)), bool, len(pi)
    )
    if not private:
        keep &= np.fromiter((f.public for f in library), bool, len(library))[li]
    pi, li, is_inl, score = _take(keep, pi, li, is_inl, score)
    order = np.lexsort((li, -score, ~is_inl, pi))
    rows, first = np.unique(pi[order], return_index=True)
    first = order[first]
    if not ambiguous:
        keep = rivals[rows] == 1
        rows, first = rows[keep], first[keep]
    out = [
        Match(project[i], library[j], "inlined" if k else "copy", float(s), int(r))
        for i, j, k, s, r in zip(
            rows, li[first], is_inl[first], score[first], rivals[rows]
        )
    ]
    return sorted(out, key=lambda m: (-m.score, m.key()))


def _nested(funcs, pi, li):
    """Whether each pair is one function and itself, or one nested in the other."""
    out = pi == li
    for n in np.flatnonzero(~out):
        a, b = funcs[pi[n]], funcs[li[n]]
        if a.path == b.path:
            qa, qb = a.qualname + ".", b.qualname + "."
            out[n] = qa.startswith(qb) or qb.startswith(qa)
    return out


def without(f, callees):
    """`f`'s shingles less those only its calls to `callees` hold."""
    held = [f.calls[c][1] for c in callees]
    return np.setdiff1d(f.shingles, np.concatenate([_NONE, *held]))


def cut(a, b, defined):
    """The project functions (`defined`) both `a` and `b` call, one of them at a single
    site: the calls `_shared_call` cuts from both."""
    return [
        c
        for c in set(a.calls or ()) & set(b.calls or ()) & defined
        if min(a.calls[c][0], b.calls[c][0]) == 1
    ]


def _shared_call(a, b, inl, defined, thresholds):
    """Whether what (a, b) share is their calls to project functions (`defined`)
    both call, one of them at a single site: cut from both, they leave less than
    `min_shingles`, or under half the shared shingles and no longer qualify. `b` is
    the inlined side when `inl`; `thresholds` is (copy, inlined, min_shingles)."""
    copy, inlined, min_shingles = thresholds
    shared = cut(a, b, defined)
    if not shared:
        return False
    ra, rb = without(a, shared), without(b, shared)
    if min(len(ra), len(rb)) < min_shingles:
        return True
    was = len(np.intersect1d(a.shingles, b.shingles, assume_unique=True))
    both = len(np.intersect1d(ra, rb, assume_unique=True))
    if 2 * both >= was:
        return False
    if inl:
        return both < inlined * len(rb)
    return both < copy * (len(ra) + len(rb) - both)


def _related(funcs, pi, li, is_inl, defined, thresholds, tests=None):
    """Mask of the pairs that stay copies: neither side calls the other, and what
    they share is not a call to one project function (_shared_call). `tests`
    (bool per Func, thresholds) gives pairs of two marked Funcs their own."""
    keep = np.ones(len(pi), bool)
    for n, (i, j) in enumerate(zip(pi, li)):
        a, b = funcs[i], funcs[j]
        thr = tests[1] if tests is not None and tests[0][i] and tests[0][j] else None
        keep[n] = not (
            _calls(a, b)
            or _calls(b, a)
            or _shared_call(a, b, is_inl[n], defined, thr or thresholds)
        )
    return keep


def find_self(
    funcs,
    copy=COPY,
    inlined=INLINED,
    min_inlined=MIN_INLINED,
    ambiguous=False,
    jobs=1,
    defined=None,
    min_shingles=12,
    tests=None,
):
    """Project Funcs duplicating other project Funcs, by path then qualname.

    One self-join: each copy pair once, each inlined pair as (helper, inliner), whose
    copying sides each match one shape unless `ambiguous`, and that pass _related
    (`defined` names project functions; by default the Funcs' own names). `tests`
    (bool per Func, (copy, inlined, min_inlined, min_shingles)) gives pairs of two
    marked Funcs their own thresholds."""
    if not funcs:
        return []
    marked = related = None
    if tests is not None:
        mark = np.asarray(tests[0], bool)
        tc, ti, tm, ts = tests[1]
        marked, related = (mark, mark, (tc, ti, tm)), (mark, (tc, ti, ts))
    pi, li, is_inl, score = _join(
        funcs, funcs, copy, inlined, min_inlined, jobs, marked
    )
    keep = ~_nested(funcs, pi, li)
    pi, li, is_inl, score = _take(keep, pi, li, is_inl, score)
    rivals = _rivals(pi, li, funcs, len(funcs), callees=False)
    defined = {f.name for f in funcs} if defined is None else set(defined)
    thresholds = (copy, inlined, min_shingles)
    keep = _related(funcs, pi, li, is_inl, defined, thresholds, related)
    pi, li, is_inl, score = _take(keep, pi, li, is_inl, score)
    rank = np.empty(len(funcs), np.int64)
    rank[np.lexsort(([f.qualname for f in funcs], [f.path for f in funcs]))] = (
        np.arange(len(funcs))
    )
    keep = is_inl | (rank[pi] < rank[li])
    if not ambiguous:
        keep &= (rivals[pi] == 1) & (is_inl | (rivals[li] == 1))
    a, b = np.where(is_inl, li, pi), np.where(is_inl, pi, li)
    sel = np.flatnonzero(keep)
    sel = sel[np.lexsort((rank[b[sel]], rank[a[sel]]))]
    return [
        Match(
            funcs[a[n]],
            funcs[b[n]],
            "inlined" if is_inl[n] else "copy",
            float(score[n]),
            int(rivals[pi[n]]),
            True,
        )
        for n in sel
    ]


def canonical(v):
    """Hashable, order-insensitive form of a literal value."""
    if isinstance(v, dict):
        items = ((canonical(k), canonical(x)) for k, x in v.items())
        return ("dict", tuple(sorted(items, key=repr)))
    if isinstance(v, (tuple, list)):
        return ("tuple", tuple(canonical(x) for x in v))
    if isinstance(v, (set, frozenset)):
        return ("set", tuple(sorted(map(canonical, v), key=repr)))
    return (type(v).__name__, v)


def _progression(v):
    """Whether `v` is a tuple of ints in arithmetic progression: a ``range``."""
    if not (
        isinstance(v, tuple)
        and v
        and all(isinstance(x, int) and not isinstance(x, bool) for x in v)
    ):
        return False
    return len(set(np.diff(v).tolist())) <= 1


def find_constants(project, library, private=False, scope=None):
    """(project Const, library Const) pairs: the same public name bound to the same
    value, or the same collection of 3+ items (not a range) under any name. Values
    that carry no information (extract.trivial) never match; with `scope` (as in
    _in_scope) only pairs in scope do."""
    wide, narrow = scope or ([True] * len(project), [True] * len(library))
    by_name, by_value = defaultdict(list), defaultdict(list)
    for c, ok in zip(library, narrow):
        name = short_name(c.qualname)
        if not private and (name.startswith("_") or not c.public):
            continue
        if trivial(c.value, name):
            continue
        v = canonical(c.value)
        by_name[name, v].append((c, ok))
        if isinstance(c.value, (tuple, dict)) and len(c.value) >= 3:
            if not _progression(c.value):
                by_value[v].append((c, ok))
    out = []
    for c, any_ok in zip(project, wide):
        name = short_name(c.qualname)
        if trivial(c.value, name):
            continue
        v = canonical(c.value)
        for table, key in ((by_name, (name, v)), (by_value, v)):
            hits = [lib for lib, ok in table.get(key, ()) if any_ok or ok]
            if hits:
                out.append((c, hits[0]))
                break
    return out
