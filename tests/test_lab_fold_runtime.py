"""Differential execution of generated folds against their Python source."""

import ast
import inspect
import os
import subprocess

import pytest

from pysayme import Config, vectorize
from tools.lab.fold import lower
from tools.lab import pipeline

OPT = os.getenv("LAB_OPT")
pytestmark = pytest.mark.skipif(not OPT, reason="MLIR lab integration")


def _xor(xs: tuple[int, ...]):
    acc = 0
    for x in xs:
        acc ^= x
    return acc


def _masked_or(xs: list[int]):
    acc = 2
    for x in xs:
        acc = acc | (x & 5)
    return acc


def _intersection(xs: tuple[int, ...]):
    acc = 15
    for x in xs:
        acc &= x
    return acc


def _bits(xs: tuple[int, ...], word: int):
    acc = 0
    for x in xs:
        acc ^= (word >> x) & 1
    return acc


def _staged_bits(xs: tuple[int, ...], word: int):
    acc = 0
    for x in xs:
        shifted = word >> x
        mask = 3
        selected = shifted & mask
        acc ^= selected
    return acc


def _staged_mask(xs: list[int]):
    acc = 1
    for x in xs:
        selected = x
        selected = selected & 6
        acc |= selected
    return acc


def _wrapper(xs, word):
    yield "func.func @main() -> i64 {"
    yield f"%n = arith.constant {len(xs)} : index"
    yield "%xs = memref.alloca(%n) : memref<?xi64>"
    for i, value in enumerate(xs):
        yield f"%i{i} = arith.constant {i} : index"
        yield f"%x{i} = arith.constant {value} : i64"
        yield f"memref.store %x{i}, %xs[%i{i}] : memref<?xi64>"
    args, types = "%xs", "memref<?xi64>"
    if word is not None:
        yield f"%word = arith.constant {word} : i64"
        args += ", %word"
        types += ", i64"
    yield f"%out = func.call @probe({args}) : ({types}) -> i64"
    yield "return %out : i64"
    yield "}"


def _run(command, source):
    return subprocess.run(
        command,
        input=source,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=120,
    ).stdout


@pytest.mark.parametrize("passes", [[], ["--canonicalize"]])
@pytest.mark.parametrize(
    "function,xs,word",
    [
        (_xor, (), None),
        (_xor, (3, 7, 3, -2), None),
        (_masked_or, [1, 12], None),
        (_intersection, (29, 11), None),
        (_staged_mask, [2, 13], None),
        (_staged_bits, (0, 3, 65), -10),
        (_bits, (), 8),
        (_bits, (0, 2, 2, 3), 13),
        (_bits, (64,), -2),
        (_bits, (65,), 2),
        (_bits, (63, 64, 126), -(1 << 63)),
    ],
)
def test_fold_runtime(function, xs, word, passes):
    tree = ast.parse(inspect.getsource(function))
    scope = list(vectorize.scopes(tree, Config()))[-1][-1]
    code, reason = lower(scope, next(iter(scope.iterations())), "probe")
    assert code, reason
    source = "\n".join([code, *_wrapper(xs, word)])
    llvm = _run(
        [
            *pipeline.command(OPT),
            *passes,
            "--convert-scf-to-cf",
            "--convert-to-llvm",
            "--reconcile-unrealized-casts",
        ],
        source,
    )
    runner = pipeline.command(OPT, "mlir-cpu-runner-19")
    value = _run([*runner, "-e", "main", "-entry-point-result=i64"], llvm)
    assert int(value) == (function(xs) if word is None else function(xs, word))
