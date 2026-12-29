"""Run bounded, typed MLIR experiments in a separate process."""

from hashlib import sha256
import re
import subprocess
from time import perf_counter_ns

from . import scalar

# A projection may only use passes that preserve its observation contract.
PASSES = {
    "scalar": {
        "canonicalize": "algebraic simplification",
        "cse": "common subexpressions",
        "loop-invariant-code-motion": "loop invariance",
    },
    "affine": {
        "affine-loop-normalize": "trip normalization",
        "affine-simplify-structures": "affine simplification",
        "affine-parallelize": "cross-iteration memory independence",
    },
}

PASSES["index"] = PASSES["scalar"]
PASSES["fold"] = PASSES["scalar"]


def initial(projection, task):
    return {
        key: case["ir"]
        for key, case in projection["cases"].items()
        if case["task"] == task
    }


def observe(task, functions):
    if task in ("scalar", "index", "fold"):
        return {name: scalar.observe(text) for name, text in functions.items()}
    return {name: "affine.parallel " in text for name, text in functions.items()}


def command(executable, tool=None):
    return (
        [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network=none",
            "--entrypoint",
            tool or "mlir-opt-19",
            "pysayme-mlir:19",
        ]
        if executable == "docker"
        else [tool or executable]
    )


def version(executable):
    return subprocess.run(
        [*command(executable), "--version"],
        text=True,
        stdout=subprocess.PIPE,
        timeout=120,
        check=True,
    ).stdout.strip()


def run(task, functions, passes, executable):
    """Keep modules independent so affine maps retain their local definitions."""
    if set(passes).difference(PASSES[task]):
        raise ValueError(f"illegal pipeline for {task}")
    return _execute(functions, passes, executable)


def verify(functions, executable):
    """Check independent modules and their public entry symbols without rewrites."""
    return _execute(functions, (), executable)


def _execute(functions, passes, executable):
    if not functions:
        return {}, 0
    argv = command(executable)
    if passes:
        argv.append(f"--pass-pipeline=builtin.module(func.func({','.join(passes)}))")
    marker = "// -----"
    start = perf_counter_ns()
    result = subprocess.run(
        [*argv, "--split-input-file"],
        input=("\n" + marker + "\n").join(functions.values()) + "\n",
        text=True,
        check=True,
        stdout=subprocess.PIPE,
        timeout=120,
    )
    elapsed = perf_counter_ns() - start
    outputs = {}
    for text in result.stdout.split(marker):
        symbols = re.findall(r"func\.func @(\w+)\(", text)
        if len(symbols) != 1 or symbols[0] in outputs:
            raise ValueError("invalid MLIR output")
        outputs[symbols[0]] = text.strip()
    if outputs.keys() != functions.keys():
        raise ValueError("MLIR lost or added functions")
    return outputs, elapsed


def digest(functions):
    return sha256(
        b"\0".join(functions[k].encode() for k in sorted(functions))
    ).hexdigest()
