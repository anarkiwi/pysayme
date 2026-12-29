"""Exact cost/coverage frontier for alternative sets of prerequisites."""

from collections import Counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from tqdm import tqdm


def _model(patterns, costs):
    bundles = sorted(set().union(*patterns))
    names = sorted(set().union(*bundles))
    if (
        not isinstance(costs, dict)
        or costs.keys() - set(names)
        or any(
            not isinstance(v, int) or isinstance(v, bool) or v <= 0
            for v in costs.values()
        )
    ):
        raise ValueError("expected positive integer costs for candidate capabilities")
    variables = {key: i for i, key in enumerate([*names, *bundles, *patterns])}
    price = np.zeros(len(variables))
    gain = np.zeros_like(price)
    price[: len(names)] = [costs.get(name, 1) for name in names]
    rows, columns, entries = [], [], []
    row_count = 0

    def implies(key, alternatives):
        nonlocal row_count
        for variable in (key, *alternatives):
            rows.append(row_count)
            columns.append(variables[variable])
            entries.append(1 if variable == key else -1)
        row_count += 1

    for bundle in bundles:
        for name in bundle:
            implies(bundle, [name])
    for pattern, count in patterns.items():
        gain[variables[pattern]] = count
        implies(pattern, pattern)
    matrix = coo_matrix((entries, (rows, columns)), shape=(row_count, len(price)))
    return names, price, gain, LinearConstraint(matrix, ub=0)


def solve(alternatives, costs):
    """Each loop counts once if any one of its bundles can be satisfied."""
    patterns = Counter(tuple(sorted(set(options))) for options in alternatives)
    names, price, gain, rules = _model(patterns, costs)
    points = []
    budget = int(price.sum())

    def optimize(objective, constraint):
        result = milp(
            objective,
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=[rules, constraint],
            options={"mip_rel_gap": 0},
        )
        if not result.success:
            raise RuntimeError(result.message)
        return result.x.round()

    with tqdm(total=sum(patterns.values()), desc="frontier", unit="loop") as progress:
        while budget > 0:
            count = int(gain @ optimize(-gain, LinearConstraint(price, ub=budget)))
            if not count:
                break
            choice = optimize(price, LinearConstraint(gain, lb=count))
            cost = int(price @ choice)
            chosen = [name for name, flag in zip(names, choice) if flag]
            if cost > budget:
                raise ValueError("optimizer exceeded integer budget")
            points.append({"cost": cost, "additional": count, "capabilities": chosen})
            progress.update(progress.total - count - progress.n)
            budget = cost - 1
        progress.update(progress.total - progress.n)
    return points[::-1]
