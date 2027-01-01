"""Run bounded, typed MLIR experiments in a separate process."""

from hashlib import sha256

from llvm_irbridge import MLIR, execute, split_input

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
    return execute([*command(executable), "--version"]).stdout.strip()


def run(task, functions, passes, executable):
    """Keep modules independent so affine maps retain their local definitions."""
    if set(passes).difference(PASSES[task]):
        raise ValueError(f"illegal pipeline for {task}")
    return _execute(functions, passes, executable)


def verify(functions, executable):
    """Check independent modules and their public entry symbols without rewrites."""
    return _execute(functions, (), executable)


def function_steps(passes):
    """Use one function manager for the entire ordered lab sequence."""
    return (MLIR.function(*passes).render(),) if passes else ()


def _execute(functions, passes, executable):
    if not functions:
        return {}, 0
    argv = command(executable)
    if passes:
        argv.append(MLIR.module(*function_steps(passes)).flag())
    modules, elapsed = split_input(argv, functions.values())
    outputs = {}
    for text in modules:
        symbols = [s.partition("(")[0] for s in text.split("func.func @")[1:]]
        if len(symbols) != 1 or symbols[0] in outputs:
            raise ValueError("invalid MLIR output")
        outputs[symbols[0]] = text
    if outputs.keys() != functions.keys():
        raise ValueError("MLIR lost or added functions")
    return outputs, elapsed


def digest(functions):
    return sha256(
        b"\0".join(functions[k].encode() for k in sorted(functions))
    ).hexdigest()
