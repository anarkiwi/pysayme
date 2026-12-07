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

from .extract import Func, trivial

COPY = 0.45
INLINED = 0.70
MIN_INLINED = 30
CHUNK = 1 << 18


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

    def __str__(self):
        if self.local:
            verb = "duplicates" if self.kind == "copy" else "is inlined in"
            return (
                f"{self.project.where()} {self.project.qualname} {verb} "
                f"{self.library.where()} {self.library.qualname} "
                f"score={self.score:.2f}"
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


def _join(project, library, copy, inlined, min_inlined, jobs=1):
    """(project index, library index, inlined?, score) of every qualifying pair.

    Candidates share a token in both prefixes (Jaccard) or in the library prefix
    (containment), the AllPairs bounds; a length filter precedes exact scoring.
    Project rows are joined in size-balanced chunks on `jobs` threads."""
    psets = [f.shingles for f in project]
    lsets = [f.shingles for f in library]
    vocab = np.unique(np.concatenate(psets + lsets))
    p, psize = _incidence(psets, vocab)
    lib, lsize = _incidence(lsets, vocab)
    df = np.bincount(p.indices, minlength=len(vocab))
    df += np.bincount(lib.indices, minlength=len(vocab))
    rank = np.empty(len(vocab), np.int64)
    rank[np.lexsort((np.arange(len(vocab)), df))] = np.arange(len(vocab))
    big = sparse.diags((lsize >= min_inlined).astype(np.float32))
    p_copy = _prefix(p, psize, rank, copy)
    l_copy = _prefix(lib, lsize, rank, copy).T.tocsc()
    l_inl = (big @ _prefix(lib, lsize, rank, inlined)).T.tocsc()

    def rows(lo, hi):
        cand = (p_copy[lo:hi] @ l_copy + p[lo:hi] @ l_inl).tocoo()
        pi, li = cand.row + lo, cand.col
        ps, ls = psize[pi], lsize[li]
        fits = ((ls >= copy * ps) & (copy * ls <= ps)) | (
            (ls >= min_inlined) & (inlined * ls <= ps)
        )
        pi, li = pi[fits], li[fits]
        shared = _overlap(p, lib, pi, li)
        jac = shared / (psize[pi] + lsize[li] - shared)
        inl = shared / lsize[li]
        is_copy = jac >= copy
        is_inl = ~is_copy & (inl >= inlined) & (lsize[li] >= min_inlined)
        ok = is_copy | is_inl
        return pi[ok], li[ok], is_inl[ok], np.where(is_inl, inl, jac)[ok]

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


def _calls(caller, target):
    return bool(caller.calls) and target.name in caller.calls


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
):
    """Best library match of each project Func that has one, best score first.

    *copy*: shingle-set Jaccard >= `copy`. *inlined*: a share >= `inlined` of a
    library function's shingles (it having >= `min_inlined`) is in the project one.
    Only public, unambiguous (unless `private`, `ambiguous`) pairs in `scope`
    (_in_scope) whose project side does not call the library side."""
    if not project or not library:
        return []
    pi, li, is_inl, score = _join(project, library, copy, inlined, min_inlined, jobs)
    keep = _in_scope(pi, li, scope)
    pi, li, is_inl, score = pi[keep], li[keep], is_inl[keep], score[keep]
    rivals = _rivals(pi, li, library, len(project))
    keep = np.fromiter(
        (not _calls(project[i], library[j]) for i, j in zip(pi, li)), bool, len(pi)
    )
    if not private:
        keep &= np.fromiter((f.public for f in library), bool, len(library))[li]
    pi, li, is_inl, score = pi[keep], li[keep], is_inl[keep], score[keep]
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


def _without(f, callees):
    """`f`'s shingles less those only its calls to `callees` hold."""
    held = [f.calls[c][1] for c in callees]
    return np.setdiff1d(f.shingles, np.concatenate(held))


def _shared_call(a, b, inl, defined, thresholds):
    """Whether what (a, b) share is their calls to project functions (`defined`)
    both call, one of them at a single site: cut from both, they leave less than
    `min_shingles`, or under half the shared shingles and no longer qualify. `b` is
    the inlined side when `inl`; `thresholds` is (copy, inlined, min_shingles)."""
    copy, inlined, min_shingles = thresholds
    cut = [
        c
        for c in set(a.calls or ()) & set(b.calls or ()) & defined
        if min(a.calls[c][0], b.calls[c][0]) == 1
    ]
    if not cut:
        return False
    ra, rb = _without(a, cut), _without(b, cut)
    if min(len(ra), len(rb)) < min_shingles:
        return True
    was = len(np.intersect1d(a.shingles, b.shingles, assume_unique=True))
    both = len(np.intersect1d(ra, rb, assume_unique=True))
    if 2 * both >= was:
        return False
    if inl:
        return both < inlined * len(rb)
    return both < copy * (len(ra) + len(rb) - both)


def _related(funcs, pi, li, is_inl, defined, thresholds):
    """Mask of the pairs that stay copies: neither side calls the other, and what
    they share is not a call to one project function (_shared_call)."""
    keep = np.ones(len(pi), bool)
    for n, (i, j) in enumerate(zip(pi, li)):
        a, b = funcs[i], funcs[j]
        keep[n] = not (
            _calls(a, b)
            or _calls(b, a)
            or _shared_call(a, b, is_inl[n], defined, thresholds)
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
):
    """Project Funcs duplicating other project Funcs, by path then qualname.

    One self-join: each copy pair once, each inlined pair as (helper, inliner), whose
    copying sides each match one shape unless `ambiguous`, and that pass _related
    (`defined` names project functions; by default the Funcs' own names)."""
    if not funcs:
        return []
    pi, li, is_inl, score = _join(funcs, funcs, copy, inlined, min_inlined, jobs)
    keep = ~_nested(funcs, pi, li)
    pi, li, is_inl, score = pi[keep], li[keep], is_inl[keep], score[keep]
    rivals = _rivals(pi, li, funcs, len(funcs), callees=False)
    defined = {f.name for f in funcs} if defined is None else set(defined)
    keep = _related(funcs, pi, li, is_inl, defined, (copy, inlined, min_shingles))
    pi, li, is_inl, score = pi[keep], li[keep], is_inl[keep], score[keep]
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


def _name(c):
    return c.qualname.rsplit(":", 1)[-1]


def find_constants(project, library, private=False, scope=None):
    """(project Const, library Const) pairs: the same public name bound to the same
    value, or the same collection of 3+ items (not a range) under any name. Values
    that carry no information (extract.trivial) never match; with `scope` (as in
    _in_scope) only pairs in scope do."""
    wide, narrow = scope or ([True] * len(project), [True] * len(library))
    by_name, by_value = defaultdict(list), defaultdict(list)
    for c, ok in zip(library, narrow):
        name = _name(c)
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
        if trivial(c.value, _name(c)):
            continue
        v = canonical(c.value)
        for table, key in ((by_name, (_name(c), v)), (by_value, v)):
            hits = [lib for lib, ok in table.get(key, ()) if any_ok or ok]
            if hits:
                out.append((c, hits[0]))
                break
    return out
