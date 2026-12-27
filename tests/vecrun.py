"""Run each vectorize finding's numpy form beside its loop.

`both` puts each finding's numpy form where its loop stands in the function
(``tools/vectorize_forms.py``), calls the two functions on the same arguments and
returns what each gave, so a test states only the loop and its inputs.
"""

import sys
import textwrap
import warnings
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

# pylint: disable=wrong-import-position,wrong-import-order,import-error
from pysayme import Config, vectorize
from vectorize_forms import rewritten

HEAD = "import math, cmath\nimport numpy as np\n"


class Raised(NamedTuple):
    """The exception a call ended with, in place of its result."""

    error: Exception


def scan(source, **kw):
    return vectorize.scan(HEAD + textwrap.dedent(source), "m.py", Config(**kw))


def afters(source):
    """The numpy form of each finding of `source`, without its note."""
    return [f.after.split("  #")[0] for f in scan(source)]


def call(source, args, name="f"):
    """What ``name(*args)`` of module `source` returns, or `Raised`."""
    ns = {}
    exec(source, ns)  # pylint: disable=exec-used
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            return ns[name](*args)
        except Exception as error:  # pylint: disable=broad-exception-caught
            return Raised(error)


def both(source, make, **cfg):
    """``(findings, loop result, rewrite result)`` of function ``f`` of `source`
    (dedented, under `HEAD`), each called on its own ``make()`` arguments. The rewrite
    result is None when nothing is found."""
    found = scan(source, **cfg)
    source = HEAD + textwrap.dedent(source)
    want = call(source, make())
    if not found:
        return found, want, None
    return found, want, call(rewritten(source, found), make())


def same(got, want):
    """Assert the rewrite's result `got` is the loop's `want`: equal shapes and values,
    whatever holds them (a list of scalars is an array)."""
    assert not isinstance(got, Raised), got
    if isinstance(want, tuple):
        assert isinstance(got, tuple) and len(got) == len(want)
        for g, w in zip(got, want):
            same(g, w)
        return
    g, w = np.asarray(got), np.asarray(want)
    assert g.shape == w.shape, (got, want)
    np.testing.assert_allclose(
        g.astype(complex), w.astype(complex), rtol=1e-9, atol=1e-12, equal_nan=True
    )


def check(source, make, **cfg):
    """Assert the rewrite of `source` equals its loop on ``make()`` wherever the loop
    runs; return the findings (empty when the loop stays silent)."""
    found, want, got = both(source, make, **cfg)
    if found and not isinstance(want, Raised):
        same(got, want)
    return found


def differs(source, make):
    """Whether the rewrite of `source`, which must be found and its loop run, gives
    something else on ``make()`` or raises."""
    found, want, got = both(source, make)
    assert found and not isinstance(want, Raised)
    if isinstance(got, Raised):
        return True
    try:
        same(got, want)
    except AssertionError:
        return True
    return False


def floats(*sizes):
    """A maker of one float array of each of `sizes`."""
    return lambda: [np.random.default_rng(3).normal(size=n) for n in sizes]
