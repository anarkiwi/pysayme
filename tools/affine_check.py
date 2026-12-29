"""Batch the evaluation models in a single upstream MLIR process."""

import json
import subprocess

RESULTS = ("dependent", "independent", "unknown")


def module(models):
    return (
        "module {\n"
        + "\n".join(model.mlir(name) for name, model in models.items())
        + "\n}\n"
    )


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate MLIR result")
    return result


def check(models, oracle):
    """Fail closed on verifier errors, truncated output and protocol drift."""
    command = (
        ["docker", "run", "--rm", "--network=none", "-i", "pysayme-mlir:19"]
        if oracle == "docker"
        else [oracle]
    )
    process = subprocess.run(
        command,
        input=module(models),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=120,
    )
    result = json.loads(process.stdout, object_pairs_hook=_unique)
    if (
        not isinstance(result, dict)
        or result.keys() != models.keys()
        or any(answer not in RESULTS for answer in result.values())
    ):
        raise ValueError("expected one MLIR dependence result per function")
    return result
