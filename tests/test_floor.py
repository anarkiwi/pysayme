"""Which functions would lower through XLA for a memory floor."""

import pytest

from pysayme import Config, floor

MODULE = "import numpy as np\nimport scipy.fft\n"


def check(source):
    return floor.check(source, MODULE, Config())


def test_a_numpy_only_kernel_lowers():
    assert (
        check(
            "def energy(x: np.ndarray):\n"
            "    centered = x - x.mean()\n"
            "    sq = centered * centered\n"
            "    return (sq / x.shape[0]).sum() + np.abs(scipy.fft.rfft(x)).max()\n"
        )
        == ""
    )


@pytest.mark.parametrize(
    "body, why",
    [
        ("y = x * 2\n    y[0] = 1\n    return y", "writes in place"),
        ("x[0] += 1\n    return x", "writes in place"),
        ("if x.max() > 0:\n        return x\n    return -x", "branches on an array"),
        ("return helper(x)", "calls `helper`"),
        ("return self.scale(x)", "calls `self.scale`"),
        ("return np.lib.stride_tricks.sliding_window_view(x, 4)", "jax.numpy lacks"),
        ("return x.tofile('f')", "array method `.tofile`"),
        ("self.y = x\n    return x", "stores an attribute"),
    ],
)
def test_what_jit_cannot_trace_is_refused_with_a_reason(body, why):
    got = check(f"def f(self, x: np.ndarray, helper):\n    {body}\n")
    assert why in got, got


def test_a_branch_on_a_shape_or_a_parameter_is_fine():
    assert (
        check(
            "def f(x: np.ndarray, flip):\n"
            "    if flip and x.shape[0] > 2 and len(x) > 1:\n"
            "        return x[::-1]\n"
            "    return x\n"
        )
        == ""
    )


def test_an_augmented_name_rebinds_and_lowers():
    assert check("def f(x: np.ndarray):\n    x += 1.0\n    return x * x\n") == ""
