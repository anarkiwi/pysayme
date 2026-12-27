"""Every loop form vectorize mode rewrites, and the inputs to run each on.

`FORMS` holds one function per form; `arguments` and `lengths` make its arrays over
dtypes and lengths, equal and not. `KNOWN` names where a rewrite is known to differ.
"""

import numpy as np

DTYPES = ("float64", "int64", "int32", "int8", "uint8", "bool", "complex128")

# name -> (source of `f`, its arguments: x, y, z arrays; o an output array; t a scalar)
FORMS = {
    "map_append": (
        """
        def f(x: np.ndarray, t):
            out = [9.0]
            for v in x:
                out.append(v * 2 + t)
            return out
        """,
        "xt",
    ),
    "map_store": (
        """
        def f(x: np.ndarray, t):
            out = np.full(len(x) + 1, -1.0)
            for i in range(len(x)):
                out[i] = x[i] / 2 - t
            return out
        """,
        "xt",
    ),
    "map_store_into_a_list": (
        """
        def f(x: np.ndarray):
            out = [None] * len(x)
            for i in range(len(x)):
                out[i] = x[i] * 3
            return out
        """,
        "x",
    ),
    "map_store_into_a_parameter": (
        """
        def f(x: np.ndarray, o: np.ndarray):
            for i in range(1, len(x)):
                o[i] = x[i] * x[i - 1]
            return o
        """,
        "xo",
    ),
    "map_two_arrays": (
        """
        def f(x: np.ndarray, y: np.ndarray):
            out = []
            for i in range(len(x)):
                out.append(x[i] * y[i] + i)
            return out
        """,
        "xy",
    ),
    "stencil": (
        """
        def f(x: np.ndarray):
            out = []
            for i in range(len(x) - 1):
                out.append(x[i + 1] - x[i])
            return out, len(out)
        """,
        "x",
    ),
    "stencil_in_place": (
        """
        def f(x: np.ndarray):
            for i in range(len(x) - 2):
                x[i] = x[i] + x[i + 2]
            return x
        """,
        "x",
    ),
    "where": (
        """
        def f(x: np.ndarray, t):
            return [v if v > t else -v for v in x]
        """,
        "xt",
    ),
    "and_or_not": (
        """
        def f(x: np.ndarray, t):
            return [(v > -t and v < t) or not v != 2 for v in x]
        """,
        "xt",
    ),
    "not_of_a_value": (
        """
        def f(x: np.ndarray):
            return [not v for v in x]
        """,
        "x",
    ),
    "casts": (
        """
        def f(x: np.ndarray):
            return [int(v) + float(v) * bool(v) for v in x]
        """,
        "x",
    ),
    "cast_into_a_list": (
        """
        def f(x: np.ndarray):
            return [int(v) for v in x], [float(v) for v in x.tolist()]
        """,
        "x",
    ),
    "math_of_one": (
        """
        def f(x: np.ndarray):
            return [math.sin(v) + math.exp(v) + math.fabs(v) for v in x]
        """,
        "x",
    ),
    "math_of_two": (
        """
        def f(x: np.ndarray, y: np.ndarray):
            out = []
            for a, b in zip(x, y, strict=True):
                out.append(math.atan2(a, b) + math.hypot(a, b) + math.copysign(a, b))
            return out
        """,
        "xy",
    ),
    "math_pow": (
        """
        def f(x: np.ndarray):
            return [math.pow(v, 3) + math.pow(2, v) for v in x]
        """,
        "x",
    ),
    "math_rounding": (
        """
        def f(x: np.ndarray):
            return [(math.floor(v / 2) << 1) + math.ceil(v / 3) % 2 for v in x]
        """,
        "x",
    ),
    "cmath": (
        """
        def f(x: np.ndarray):
            return [cmath.sqrt(v) + cmath.exp(v) + cmath.phase(v) for v in x]
        """,
        "x",
    ),
    "min_max_of_two": (
        """
        def f(x: np.ndarray, t):
            return [min(v, t) + max(v, 1) - max(1, v) for v in x]
        """,
        "xt",
    ),
    "pow_abs": (
        """
        def f(x: np.ndarray):
            return [pow(v, 2) + abs(v) for v in x]
        """,
        "x",
    ),
    "real_imag": (
        """
        def f(x: np.ndarray):
            return [v.real - v.imag for v in x]
        """,
        "x",
    ),
    "index_as_value": (
        """
        def f(x: np.ndarray):
            return [x[i] * i + i // 2 for i in range(1, len(x))]
        """,
        "x",
    ),
    "enumerate": (
        """
        def f(x: np.ndarray, y: np.ndarray):
            out = []
            for i, v in enumerate(x):
                out.append(v * y[i] + i)
            return out
        """,
        "xy",
    ),
    "over_a_list_of_the_array": (
        """
        def f(x: np.ndarray):
            xs = x.tolist()
            out = []
            for v in xs:
                out.append(v * 2)
            return out
        """,
        "x",
    ),
    "over_tolist": (
        """
        def f(x: np.ndarray):
            return [v * 2 + 1 for v in x.tolist()]
        """,
        "x",
    ),
    "over_sorted": (
        """
        def f(x: np.ndarray):
            xs = sorted(x)
            return sum(v * 2 for v in xs), [v + 1 for v in xs]
        """,
        "x",
    ),
    "comprehension_into_an_array": (
        """
        def f(x: np.ndarray):
            return np.array([v * v - 1 for v in x])
        """,
        "x",
    ),
    "filtered": (
        """
        def f(x: np.ndarray, t):
            return [v * 2 for v in x if v > t]
        """,
        "xt",
    ),
    "filtered_by_truth": (
        """
        def f(x: np.ndarray):
            return [v for v in x if v], len([v for v in x if v])
        """,
        "x",
    ),
    "positions": (
        """
        def f(x: np.ndarray, t):
            return [i for i in range(1, len(x)) if x[i] > t]
        """,
        "xt",
    ),
    "positions_appended": (
        """
        def f(x: np.ndarray, y: np.ndarray):
            out = [5]
            for i in range(len(x)):
                if x[i] > y[i]:
                    out.append(i)
            return out
        """,
        "xy",
    ),
    "select_appended": (
        """
        def f(x: np.ndarray, t):
            out = []
            for v in x:
                if v > t:
                    out.append(v - t)
            return out
        """,
        "xt",
    ),
    "sum": (
        """
        def f(x: np.ndarray, t):
            acc = t
            for v in x:
                acc += v
            return acc
        """,
        "xt",
    ),
    "sum_scaled": (
        """
        def f(x: np.ndarray, t):
            acc = 0
            for i in range(len(x)):
                acc += t * x[i]
            return acc, sum(t * v for v in x)
        """,
        "xt",
    ),
    "dot": (
        """
        def f(x: np.ndarray, y: np.ndarray):
            acc = 0
            for i in range(len(x)):
                acc += x[i] * y[i]
            return acc
        """,
        "xy",
    ),
    "dot_of_a_comprehension": (
        """
        def f(x: np.ndarray, y: np.ndarray):
            return sum(a * b for a, b in zip(x, y))
        """,
        "xy",
    ),
    "dot_of_a_cast": (
        """
        def f(x: np.ndarray, y: np.ndarray):
            acc = 0
            for i in range(len(x)):
                acc += float(x[i]) * y[i]
            return acc
        """,
        "xy",
    ),
    "dot_of_a_division": (
        """
        def f(x: np.ndarray, y: np.ndarray):
            return sum(a * (b / 2) for a, b in zip(x, y))
        """,
        "xy",
    ),
    "dot_of_an_array_made_with_a_dtype": (
        """
        def f(x: np.ndarray, y: np.ndarray):
            wide = np.asarray(x, dtype=complex)
            acc = 0
            for i in range(1, len(y)):
                acc += y[i] * wide[i - 1]
            return acc
        """,
        "xy",
    ),
    "product": (
        """
        def f(x: np.ndarray):
            acc = 1
            for v in x:
                acc *= v
            return acc
        """,
        "x",
    ),
    "bitwise": (
        """
        def f(x: np.ndarray):
            a, b, c = 1, 2, 7
            for v in x:
                a |= v
            for v in x:
                b ^= v
            for v in x:
                c &= v
            return a, b, c
        """,
        "x",
    ),
    "guarded_count": (
        """
        def f(x: np.ndarray, t):
            n, k = 3, 0.5
            for v in x:
                if v > t:
                    n += 1
            for v in x:
                if v < t:
                    k += t
            return n, k
        """,
        "xt",
    ),
    "guarded_sum": (
        """
        def f(x: np.ndarray, y: np.ndarray):
            acc = 0
            for i in range(len(x)):
                if y[i]:
                    acc += x[i]
            return acc
        """,
        "xy",
    ),
    "reducers_of_a_comprehension": (
        """
        def f(x: np.ndarray, t):
            return (
                sum(v * 2 for v in x),
                any(v > t for v in x),
                all(v > t for v in x),
                sum(v for v in x if v > t),
            )
        """,
        "xt",
    ),
    "extremes_of_a_comprehension": (
        """
        def f(x: np.ndarray):
            return min(v * 2 for v in x), max(v - 1 for v in x)
        """,
        "x",
    ),
    "builtin_reducers": (
        """
        def f(x: np.ndarray):
            return sum(x), any(x), all(x), sorted(x)
        """,
        "x",
    ),
    "builtin_extremes": (
        """
        def f(x: np.ndarray):
            return max(x), min(x)
        """,
        "x",
    ),
    "running_sum_appended": (
        """
        def f(x: np.ndarray, t):
            acc = t
            out = [1.0]
            for v in x:
                acc += v * 2
                out.append(acc)
            return out, acc
        """,
        "xt",
    ),
    "running_sum_stored": (
        """
        def f(x: np.ndarray, t):
            acc = t
            out = np.full(len(x), -1.0)
            for i in range(1, len(x)):
                acc += x[i]
                out[i] = acc
            return out, acc
        """,
        "xt",
    ),
    "running_product": (
        """
        def f(x: np.ndarray):
            acc = 1
            out = []
            for v in x:
                acc *= v
                out.append(acc)
            return out, acc
        """,
        "x",
    ),
    "recurrence": (
        """
        def f(x: np.ndarray):
            out = np.full(len(x), 2.0)
            for i in range(1, len(x)):
                out[i] = out[i - 1] + x[i]
            return out
        """,
        "x",
    ),
    "recurrence_from_the_last_element": (
        """
        def f(x: np.ndarray):
            out = np.full(len(x), 2.0)
            for i in range(len(x) - 1):
                out[i] = x[i] * out[i - 1]
            return out
        """,
        "x",
    ),
    "recurrence_in_place": (
        """
        def f(x: np.ndarray):
            for i in range(1, len(x)):
                x[i] = x[i - 1] + x[i]
            return x
        """,
        "x",
    ),
    "zip": (
        """
        def f(x: np.ndarray, y: np.ndarray):
            out = []
            for a, b in zip(x, y):
                out.append(a * b)
            return out, sum(a + b for a, b in zip(x, y))
        """,
        "xy",
    ),
    "zip_of_three": (
        """
        def f(x: np.ndarray, y: np.ndarray, z: np.ndarray):
            return [a * b + c for a, b, c in zip(x, y, z)]
        """,
        "xyz",
    ),
    "zip_with_a_tail": (
        """
        def f(x: np.ndarray, y: np.ndarray):
            return [a - b for a, b in zip(x, y[1:])]
        """,
        "xy",
    ),
    "zip_with_its_own_tail": (
        """
        def f(x: np.ndarray):
            return [b - a for a, b in zip(x, x[1:])]
        """,
        "x",
    ),
    "zip_of_own_slices_and_another": (
        """
        def f(x: np.ndarray, y: np.ndarray):
            return [a + b * c for a, b, c in zip(x[:-2], x[1:], y)]
        """,
        "xy",
    ),
    "zip_of_a_list": (
        """
        def f(x: np.ndarray, y: np.ndarray):
            return [a + b for a, b in zip(x.tolist(), y)]
        """,
        "xy",
    ),
    "zip_strict": (
        """
        def f(x: np.ndarray, y: np.ndarray):
            return [a * b for a, b in zip(x, y[1:], strict=True)]
        """,
        "xy",
    ),
    "argmax": (
        """
        def f(x: np.ndarray, t):
            best, at = t, -1
            for i in range(len(x)):
                if x[i] > best:
                    best = x[i]
                    at = i
            return best, at
        """,
        "xt",
    ),
    "argmax_last": (
        """
        def f(x: np.ndarray, t):
            best, at = t, -1
            for i in range(1, len(x)):
                if x[i] >= best:
                    at = i
                    best = x[i]
            return best, at
        """,
        "xt",
    ),
    "argmin": (
        """
        def f(x: np.ndarray, t):
            low, at = t, -1
            for i, v in enumerate(x):
                if low > v:
                    low = v
                    at = i
            return low, at
        """,
        "xt",
    ),
    "argmin_last": (
        """
        def f(x: np.ndarray, t):
            low, at = t, -1
            for i in range(len(x) - 1):
                if x[i] * 2 <= low:
                    low = x[i] * 2
                    at = i
            return low, at
        """,
        "xt",
    ),
    "running_extreme": (
        """
        def f(x: np.ndarray, t):
            high = low = t
            for v in x:
                if v > high:
                    high = v
            for v in x:
                if v <= low:
                    low = v
            return high, low
        """,
        "xt",
    ),
    "nest_store": (
        """
        def f(x: np.ndarray, y: np.ndarray):
            out = np.full((len(x) + 1, len(y)), -1.0)
            for i in range(len(x)):
                for j in range(1, len(y)):
                    out[i, j] = x[i] * y[j - 1] + i + j
            return out
        """,
        "xy",
    ),
    "nest_sum_stored": (
        """
        def f(x: np.ndarray, y: np.ndarray):
            out = np.full(len(x), -1.0)
            for i in range(len(x)):
                acc = 0.5
                for j in range(len(y)):
                    acc += x[i] * y[j]
                out[i] = acc
            return out
        """,
        "xy",
    ),
    "nest_product_appended": (
        """
        def f(x: np.ndarray, y: np.ndarray):
            out = [3.0]
            for v in x:
                acc = 1.0
                for w in y:
                    acc *= v + w
                out.append(acc)
            return out
        """,
        "xy",
    ),
}

#: form -> the dtypes its rewrite is known not to match its loop on, and why; each is
#: pinned by a test below
KNOWN = {
    "min_max_of_two": {"bool": "each element keeps its own type; an array has one"},
    "recurrence_from_the_last_element": {
        "complex128": "the loop narrows each sum to the output's dtype before the next"
    },
}


def values(rng, n, dtype):
    raw = rng.integers(-2, 3, size=n)
    if dtype == "complex128":
        return raw + 1j * rng.integers(-2, 3, size=n)
    return raw.astype(dtype) if dtype != "uint8" else np.abs(raw).astype(dtype)


def arguments(kinds, dtype, sizes, seed=0):
    """A maker of the arguments `kinds` names: arrays of `dtype`, as long as `sizes`
    says in turn."""

    def make():
        rng = np.random.default_rng(seed)
        size = iter(sizes)
        return [
            (
                1.5
                if k == "t"
                else values(rng, next(size), dtype if k != "o" else "float64")
            )
            for k in kinds
        ]

    return make


def lengths(kinds):
    """The array lengths to run a form of `kinds` on: equal ones down to empty, then
    each array in turn shorter or longer than the rest."""
    count = sum(k != "t" for k in kinds)
    yield from ((n,) * count for n in (0, 1, 2, 3, 6))
    for k in range(count if count > 1 else 0):
        for n, other in ((0, 2), (1, 4), (2, 3), (3, 2), (5, 1), (6, 0)):
            yield tuple(n if j == k else other for j in range(count))
