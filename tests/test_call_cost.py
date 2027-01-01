"""cProfile attribution for extension edges and unscanned sources."""

import marshal

from pysayme import cli


def _args(tmp_path, stats):
    config = tmp_path / "pyproject.toml"
    config.write_text('[tool.pysayme]\nroots = ["app.py"]\n')
    profile = tmp_path / "calls.prof"
    profile.write_bytes(marshal.dumps(stats))
    return ["advise", "--config", str(config), "--profile", str(profile)]


def test_direct_native_time_is_caller_specific_and_includes_wrapped_reductions(
    tmp_path, capsys
):
    app = tmp_path / "app.py"
    app.write_text("def scan(x): return x.sum()\ndef helper(x): return x.sum()\n")
    scan, helper = (str(app), 1, "scan"), (str(app), 2, "helper")
    args = _args(
        tmp_path,
        {
            scan: (1, 1, 10, 24, {}),
            helper: (1, 1, 1, 2, {}),
            ("~", 0, "<method 'sum' of 'numpy.ndarray' objects>"): (
                9,
                9,
                1.1,
                15,
                {scan: (8, 8, 0.1, 14), helper: (1, 1, 1, 1)},
            ),
        },
    )
    assert cli.main(args + ["--entry-point", "scan"]) == 0
    out = capsys.readouterr().out
    assert "24s  app.py scan" in out and "2s  app.py helper" in out
    assert "no profiled path" in out
    assert out.count("CALL_COST") == 1
    assert "measured 14s" in out and "numpy.ndarray" in out


def test_included_extension_and_numpy_wrapper_remain_visible(tmp_path, capsys):
    app = tmp_path / "app.py"
    app.write_text(
        "def run(x): return transform(x)\ndef bounds(x): return rotate(x)[:3]\n"
    )
    package = tmp_path / "site-packages" / "imaging"
    package.mkdir(parents=True)
    dep = package / "ops.py"
    dep.write_text("def transform(x): return cv2.resize(x)\n")
    run, bounds = (str(app), 1, "run"), (str(app), 2, "bounds")
    transform = str(dep), 1, "transform"
    args = _args(
        tmp_path,
        {
            run: (1, 1, 0.1, 19.5, {}),
            bounds: (1, 1, 0.4, 0.73, {}),
            transform: (1, 1, 0.4, 19.4, {run: (1, 1, 0.4, 19.4)}),
            ("~", 0, "<built-in function resize>"): (
                2,
                2,
                15,
                15,
                {transform: (2, 2, 15, 15)},
            ),
            ("/site-packages/numpy/core.py", 1, "sum"): (
                1,
                1,
                4,
                4,
                {transform: (1, 1, 4, 4)},
            ),
            ("/site-packages/scipy/rotate.py", 1, "rotate"): (
                1,
                1,
                0.33,
                0.33,
                {bounds: (1, 1, 0.33, 0.33)},
            ),
        },
    )
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert out.index("19.4s ops.py:transform") < out.index("SLICED_RESULT")
    assert "DEPENDENCY" in out
    assert cli.main(args + ["--include-dependency", str(package)]) == 0
    out = capsys.readouterr().out
    assert "19.4s  site-packages/imaging/ops.py transform" in out
    assert "0.1s  app.py run" in out
    assert "Largest included call (inclusive): 19.4s  app.py run ->" in out
    assert "CALL_COST" in out and "measured 19s" in out and "resize" in out
    assert "DEPENDENCY" not in out


def test_combined_external_time_separates_jit(tmp_path, capsys):
    app = tmp_path / "app.py"
    app.write_text("def run(x): return solve(kernel(x))\n")
    key = (str(app), 1, "run")
    stats = {key: (1, 1, 0.2, 4, {})}
    for path, name, seconds in [
        ("/site-packages/numba/core/dispatcher.py", "_compile_for_args", 1.4),
        ("~", "<kernel>", 1.3),
        ("/site-packages/scipy/solver.py", "solve", 1.1),
    ]:
        stats[path, 1, name] = (1, 1, seconds, seconds, {key: (1, 1, seconds, seconds)})
    assert cli.main(_args(tmp_path, stats)) == 0
    out = capsys.readouterr().out
    assert "JIT_COMPILE" in out and "measured 1.4s in JIT compilation" in out
    assert "CALL_COST" in out and "measured 2.4s in external calls" in out
    assert "scipy 1.1s" in out and "<kernel> 1.3s" in out


def test_growth_charges_measured_concat(tmp_path, capsys):
    app = tmp_path / "app.py"
    app.write_text(
        "import pandas as pd\ndef stack(rows, x):\n"
        "    for row in rows:\n        x = pd.concat([x, row])\n    return x\n"
    )
    key = (str(app), 2, "stack")
    stats = {
        key: (1, 1, 0.002, 0.102, {}),
        ("/site-packages/pandas/core/reshape/concat.py", 1, "concat"): (
            100,
            100,
            0.1,
            0.1,
            {key: (100, 100, 0.1, 0.1)},
        ),
    }
    assert cli.main(_args(tmp_path, stats)) == 0
    out = capsys.readouterr().out
    assert "GROW" in out and "measured 0.1s over 100 calls to concat" in out
    assert "DEPENDENCY" not in out
