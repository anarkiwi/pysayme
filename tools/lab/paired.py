"""Paired Stoneburner judgments on cached training observations."""

from .pipeline import function_steps


def observations(graph, steps):
    """Follow recorded pass transitions from the empty pipeline."""
    state = graph["states"][graph["root"]]
    for step in steps:
        state = graph["states"][state["edges"][step]["to"]]
    return state["observed"]


def compare(directory, task, graph, steps, context):
    """Compare the selected pipeline against the empty pipeline case by case."""
    # pylint: disable=import-outside-toplevel,import-error
    from stoneburner_mlir import Rejected, Study, pipeline

    expected = graph["expected"]
    baseline = pipeline(())
    arm = function_steps(steps)
    challenger = pipeline(arm)
    outcomes = {
        baseline: observations(graph, ()),
        challenger: observations(graph, steps),
    }

    def evaluate(text, _unit, case):
        value = outcomes[text][case]
        if expected[case] is False and value is True:
            raise Rejected("forbidden parallelization")
        return {"matched": int(value == expected[case]), "observed": value}

    study = Study(
        "pysayme", {"matched": "max"}, {task: sorted(expected)}, context, budget=1
    )
    view = study.run_cases(directory, (), [arm], evaluate)
    if view["failures"]:
        raise ValueError(next(iter(view["failures"].values())))
    measurements = view["measurements"]
    before = measurements[baseline][task]
    after = measurements[challenger][task]
    return {
        "improved": sorted(
            k for k in expected if after[k]["matched"] > before[k]["matched"]
        ),
        "regressed": sorted(view["regressions"].get(challenger, {}).get(task, {})),
        "recommended": challenger in view["recommended"],
    }
