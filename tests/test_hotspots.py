"""Function advice grounded in caller-specific cProfile and Memray records."""

import marshal

import pytest

from pysayme import advise, churn, cli, load_config

NUMPY = "/venv/site-packages/numpy"
ROTATE = "/venv/site-packages/scipy/ndimage/_interpolation.py"


def _profile(tmp_path, source, edges, own=0.1):
    module = tmp_path / "work.py"
    module.write_text(source)
    config = tmp_path / "pyproject.toml"
    config.write_text('[tool.pysayme]\nroots = ["work.py"]\n')
    key = (str(module), 1, "f")
    stats = {key: (1, 1, own, 1.0, {})}
    for path, name, elapsed in edges:
        stats[(path, 20, name)] = (10, 10, 5.0, 5.0, {key: (2, 2, elapsed, elapsed)})
    output = tmp_path / "out.prof"
    with output.open("wb") as stream:
        marshal.dump(stats, stream)
    return config, output


def _run(tmp_path, body, edges):
    source = "def f(x):\n    " + body.replace("\n", "\n    ")
    config, output = _profile(tmp_path, source, edges)
    return advise.scan(
        source, "work.py", load_config(config), profile=advise.Profile(output)
    )


def test_numpy_dominates_without_a_loop(tmp_path):
    items = _run(
        tmp_path,
        "return nanmean(masked_array(x))",
        [
            (NUMPY + "/ma/core.py", "masked_array", 0.35),
            (NUMPY + "/lib/_nanfunctions_impl.py", "nanmean", 0.4),
            ("~", "<built-in method builtins.len>", 0.1),
        ],
    )
    assert {i.kind for i in items} == {"MASKED_ARRAY"}
    assert all("0.75s" in i.why and "of 1s" in i.why for i in items)
    assert "validity mask" in items[0].action


@pytest.mark.parametrize(
    "body",
    [
        "return rotate(x)[:, :3]",
        "img = rotate(x)\nreturn img[5:8, :]",
        "return rotate(x)[::4]",
        "return rotate(x)[..., 1]",
    ],
)
def test_only_a_window(tmp_path, body):
    items = _run(tmp_path, body, [(ROTATE, "rotate", 0.4)])
    assert len(items) == 1 and items[0].kind == "SLICED_RESULT"
    assert "0.4s" in items[0].why and "rotate(x)" in items[0].source


@pytest.mark.parametrize(
    "body",
    [
        "return rotate(x)[:]",
        "img = rotate(x)\nreturn img[0:img.shape[0]]",
        "return rotate(x)[::-1]",
        "return rotate(x)[:-1]",
        "img = rotate(x)\nreturn img, img[:3]",
        "global img\nimg = rotate(x)\nreturn img[:3]",
        "return rotate(x)[...]",
        "return rotate(x)[mask]",
    ],
)
def test_ambiguous_or_full_use(tmp_path, body):
    assert not _run(tmp_path, body, [(ROTATE, "rotate", 0.4)])


def test_advice_joins_churn_by_function(tmp_path, capsys):
    config, output = _profile(tmp_path, "def f(x): return x", [])
    path = tmp_path / "churn"
    args = ["advise", "--config", str(config), "--churn", str(path)]
    assert cli.main(args) == 2
    args += ["--profile", str(output)]
    assert cli.main(args) == 2
    assert "no Memray volume" in capsys.readouterr().err
    churn.append(
        path,
        [
            {
                "kind": "volume",
                "func": "work.py:" + name,
                "inclusive": size,
                "self": 1,
                "inclusive_allocations": 1,
                "self_allocations": 1,
            }
            for name, size in [("f", 5000000), ("other", 3000000), ("f", 2000000)]
        ],
    )
    assert cli.main(args) == 0
    report = capsys.readouterr().out
    assert "ALLOCATION" in report and "7.0 MB allocated" in report and "1s" in report


def test_external_module_and_ambiguous_callee(tmp_path):
    items = _run(
        tmp_path,
        "return rotate(x)[:5]",
        [("/outside/transform.py", "rotate", 0.7), (ROTATE, "rotate", 0.1)],
    )
    assert [i.kind for i in items] == ["DEPENDENCY"]
    assert "/outside/transform.py" in items[0].action


def test_include_profiled_dependency(tmp_path, capsys):
    package = tmp_path / ".venv/site-packages/imaging"
    package.mkdir(parents=True)
    dependency = package / "transform.py"
    dependency.write_text("\n" * 19 + "def rotate(xs):\n    for x in xs: print(x)\n")
    config, prof = _profile(
        tmp_path, "def f(x): return rotate(x)", [(str(dependency), "rotate", 0.8)]
    )
    args = ["advise", "--profile", str(prof), "--config", str(config)]
    assert cli.main(args) == 0
    assert f"--include-dependency {package}" in capsys.readouterr().out
    assert cli.main([*args, "--include-dependency", str(package)]) == 0
    result = capsys.readouterr().out
    assert "transform.py:21 rotate" in result and "DEPENDENCY" not in result
    assert cli.main([*args, "--include-dependency", str(package / "missing")]) == 2
    assert "no profiled Python sources" in capsys.readouterr().err


def test_strip_located_by_image_dimensions(tmp_path):
    body = """image = rotate(x)
mid = image.shape[0] // 2
return image[mid-1:mid+1, :]"""
    items = _run(tmp_path, body, [(ROTATE, "rotate", 0.7)])
    assert any(item.kind == "SLICED_RESULT" for item in items)
    assert not _run(
        tmp_path,
        body.replace("return", "consume(image)\nreturn"),
        [(ROTATE, "rotate", 0.4)],
    )


def test_relative_dependency_keeps_slice_advice(tmp_path, capsys):
    source = tmp_path / "image tools.py"
    source.write_text("\n" * 19 + "def rotate(x): return x\n")
    config, output = _profile(
        tmp_path, "def f(x): return rotate(x)[:3]", [(source.name, "rotate", 0.7)]
    )
    args = ["advise", "--config", str(config), "--profile", str(output)]
    assert cli.main(args) == 0
    result = capsys.readouterr().out
    assert "SLICED_RESULT" in result and "DEPENDENCY" not in result
    assert cli.main([*args, "--include-dependency", str(source)]) == 0
    result = capsys.readouterr().out
    assert "SLICED_RESULT" in result and "DEPENDENCY" not in result


def test_join_reports_majority_allocation_source(tmp_path, capsys):
    config, output = _profile(
        tmp_path,
        "def f(x): return nanmean(x)",
        [(NUMPY + "/lib/_nanfunctions_impl.py", "nanmean", 0.8)],
    )
    path = tmp_path / "heap"
    churn.append(
        path,
        [
            {
                "kind": "volume",
                "func": "work.py:f",
                "inclusive": 10000000,
                "self": 0,
                "self_allocations": 0,
                "inclusive_allocations": 3,
            },
            *[
                {
                    "kind": "site",
                    "func": "work.py:f",
                    "within": f"numpy/ma/core.py:{line}",
                    "volume": 3000000,
                }
                for line in (10, 20)
            ],
            {
                "kind": "site",
                "func": "work.py:other",
                "within": "other.py:30",
                "volume": 9000000,
            },
        ],
    )
    args = [
        "advise",
        "--config",
        str(config),
        "--profile",
        str(output),
        "--churn",
        str(path),
        "--kind",
        "MASKED_ARRAY",
    ]
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert "10.0 MB allocated (inclusive), including 6.0 MB in numpy/ma/core.py" in text
    assert "0.8s" in text and "other.py" not in text


def test_including_numpy_preserves_masked_call_evidence(tmp_path, capsys):
    package = tmp_path / "site-packages/numpy"
    core = package / "ma/core.py"
    core.parent.mkdir(parents=True)
    core.write_text("\n" * 19 + "def masked_array(x): return x\n")
    config, prof = _profile(
        tmp_path, "def f(x): return masked_array(x)", [(str(core), "masked_array", 0.9)]
    )
    args = ["advise", "--config", str(config), "--profile", str(prof)]
    assert cli.main([*args, "--include-dependency", str(package)]) == 0
    result = capsys.readouterr().out
    assert "MASKED_ARRAY" in result and "DEPENDENCY" not in result


def test_external_project_root_and_wrapper_ranking(tmp_path):
    base = tmp_path / "tool"
    base.mkdir()
    root = tmp_path / "lib/core"
    root.mkdir(parents=True)
    config = base / "pyproject.toml"
    config.write_text('[tool.pysayme]\nroots = ["../lib/core"]\n')
    path = root / "work.py"
    path.write_text(
        "def main(x): return middle(x)\ndef middle(x): return work(x)\n"
        "def work(x): return nanmean(x)\ndef other(x): return slow(x)\n"
    )
    outer, middle, work, other = [
        (str(path), i, name)
        for i, name in enumerate(("main", "middle", "work", "other"), 1)
    ]
    stats = {
        outer: (1, 1, 0, 1, {}),
        middle: (1, 1, 0, 1, {outer: (1, 1, 0, 1)}),
        work: (1, 1, 0.1, 1, {middle: (1, 1, 0.1, 1)}),
        (NUMPY + "/lib/_nanfunctions_impl.py", 20, "nanmean"): (
            1,
            1,
            0.9,
            0.9,
            {work: (1, 1, 0.9, 0.9)},
        ),
        other: (1, 1, 0.1, 10, {}),
        (ROTATE, 20, "slow"): (1, 1, 9.9, 9.9, {other: (1, 1, 9.9, 9.9)}),
    }
    output = tmp_path / "out.prof"
    output.write_bytes(marshal.dumps(stats))
    prof = advise.Profile(output)
    rel = "../lib/core/work.py"
    prof.volumes = {f"{rel}:{name}": 10000000 for name in ("main", "middle", "work")}
    items = advise.advise([(path, rel, "")], load_config(config), profile=prof)
    assert [(i.qualname, i.kind) for i in items] == [
        ("work", "MASKED_ARRAY"),
        ("other", "DEPENDENCY"),
    ]
    assert "10.0 MB" in items[0].why
    wrappers = advise.advise(
        [(path, rel, "")], load_config(config), profile=prof, kinds=("ALLOCATION",)
    )
    assert [item.qualname for item in wrappers] == ["middle"]


def test_numba_is_not_an_include_suggestion(tmp_path):
    assert not _run(
        tmp_path, "return jit(x)", [("/venv/site-packages/numba/core.py", "jit", 0.9)]
    )


def test_cli_combines_project_profiles(tmp_path, capsys):
    config = tmp_path / "pyproject.toml"
    config.write_text('[tool.pysayme]\nroots = ["a", "b"]\n')
    args = ["advise", "--config", str(config)]
    for name in ("a", "b"):
        folder = tmp_path / name
        folder.mkdir()
        _, path = _profile(
            folder, "def f(x): return nanmean(x)", [(NUMPY + "/lib.py", "nanmean", 0.8)]
        )
        args.extend(["--profile", str(path)])
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert "a/work.py:1" in text and "b/work.py:1" in text
    assert text.count("measured 0.8s") == 2
    assert cli.main(args + ["--entry-point", "f"]) == 2
    assert "ambiguous entry point" in capsys.readouterr().err


def test_allocation_names_top_site_across_records(tmp_path, capsys):
    config, output = _profile(tmp_path, "def f(x): return x", [])
    path = tmp_path / "churn"
    churn.append(
        path,
        [
            {"kind": "volume", "func": "work.py:f", "inclusive": 10_000_000},
            *[
                {
                    "kind": "site",
                    "func": "work.py:f",
                    "line": f"work.py:{line}",
                    "within": dependency,
                    "volume": size,
                }
                for line, dependency, size in [
                    (5, "", 3_000_000),
                    (2, "lib.py:15", 2_000_000),
                    (2, "lib.py:15", 2_000_000),
                ]
            ],
        ],
    )
    args = [
        "advise",
        "--config",
        str(config),
        "--profile",
        str(output),
        "--churn",
        str(path),
    ]
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert "work.py:2 via lib.py:15 (4.0 MB)" in text
    assert "10.0 MB allocated" in text and "work.py:5" not in text


@pytest.mark.parametrize(
    "body",
    [
        "return np.mean(rotate(x))",
        "a = rotate(x)\nreturn a.min(), a.max()",
        "p = np.argwhere(rotate(x) > 0)\nreturn p.min(axis=0), p.max(axis=0)",
        "y, z = np.nonzero(rotate(x))\nreturn y.min(), y.max(), z.min(), z.max()",
        "def bounds(a):\n    y, z = np.where(a > 0)\n"
        "    return y.min(), y.max(), z.min(), z.max()\nreturn bounds(rotate(x))",
        "def bounds(a): return a.min(), a.max()\nreturn bounds(rotate(x))",
    ],
)
def test_transform_used_only_for_summary(tmp_path, body):
    (item,) = _run(tmp_path, "import numpy as np\n" + body, [(ROTATE, "rotate", 0.4)])
    assert item.kind == "REDUCED_RESULT"
    assert "scipy.rotate (2 calls)" in item.why and "bounds" in item.action


@pytest.mark.parametrize(
    "body",
    [
        "a = rotate(x)\nreturn a, a.min()",
        "a = rotate(x)\nreturn a.max(axis=1)",
        "a = rotate(x)\nreturn np.max(a, 0)",
        "y, z = np.nonzero(rotate(x))\nreturn y.min(), z",
        "return np.where(rotate(x), x, 0).min()",
        "return rotate(x).min(**options)",
    ],
)
def test_summary_requires_only_scalar_uses(tmp_path, body):
    assert not _run(tmp_path, "import numpy as np\n" + body, [(ROTATE, "rotate", 0.4)])


def test_small_measured_calls_recommend_comparing_batches(tmp_path):
    source = """def f(x):
    for col in x:
        fit(col)

def fit(col):
    for v in col:
        consume(v)
"""
    config, output = _profile(tmp_path, source, [])
    path = str(tmp_path / "work.py")
    f, fit = (path, 1, "f"), (path, 5, "fit")
    stats = {f: (1, 1, 0.1, 2.1, {}), fit: (100, 100, 2, 2, {f: (100, 100, 2, 2)})}
    output.write_bytes(marshal.dumps(stats))
    items = advise.scan(
        source, "work.py", load_config(config), profile=advise.Profile(output)
    )
    item = next(a for a in items if a.qualname == "f")
    assert item.kind == "PARALLEL" and "20 ms per fit call" in item.why
    assert "batched" in item.action and "data transfer" in item.action


def test_entry_point_marks_missing_profile_paths(tmp_path, capsys):
    source = """def f(x): return bridge(x)
def covered(x): return rotate(x)[:3]
def isolated(x): return rotate(x)[:3]
"""
    config, output = _profile(tmp_path, source, [])
    module = str(tmp_path / "work.py")
    f, covered, isolated = [
        (module, n, name) for n, name in enumerate(("f", "covered", "isolated"), 1)
    ]
    bridge = ("/outside/module.py", 5, "bridge")
    edge = (1, 1, 0.4, 0.4)
    stats = {
        f: (1, 1, 0.1, 1, {}),
        bridge: (1, 1, 0.1, 0.4, {f: edge}),
        covered: (1, 1, 0.1, 0.4, {bridge: edge}),
        isolated: (1, 1, 0.1, 0.4, {}),
        (ROTATE, 20, "rotate"): (2, 2, 0.8, 0.8, {covered: edge, isolated: edge}),
    }
    output.write_bytes(marshal.dumps(stats))
    args = ["advise", "--config", str(config), "--entry-point", "work.py:f"]
    assert cli.main(args) == 2
    args.extend(["--profile", str(output), "--kind", "SLICED_RESULT"])
    assert cli.main(args) == 0
    text, err = capsys.readouterr()
    assert "Specific findings rank before" in err
    assert (
        text.count("no profiled path") == 1
        and "isolated\n          no profiled path" in text
    )
    assert cli.main(args + ["--entry-point", "isolated"]) == 0
    assert "no profiled path" not in capsys.readouterr().out
    assert cli.main(args + ["--entry-point", "unknown"]) == 2
    assert "no profiled entry point" in capsys.readouterr().err


@pytest.mark.parametrize(
    "own, elapsed, reason", [(2.0, 0.01, "own"), (0.1, 2.0, "callee"), (0.1, 0.9, None)]
)
def test_threaded_profile_warning(tmp_path, capsys, own, elapsed, reason):
    config, output = _profile(
        tmp_path,
        "def f(x): return x",
        [("/lib/concurrent/futures/thread.py", "submit", elapsed)],
        own=own,
    )
    assert cli.main(["advise", "--config", str(config), "--profile", str(output)]) == 0
    report = capsys.readouterr()
    if reason:
        assert f"work.py:1 f: {reason} time 2s exceeds cumulative time 1s" in report.err
        assert "single-threaded profile" in report.err
        assert "THREAD_POOL" not in report.out
    else:
        assert "warning" not in report.err
        assert "THREAD_POOL" in report.out


@pytest.mark.parametrize("elapsed, generic", [(0.3, False), (0.4, True)])
def test_generic_cost_counts_each_covered_edge_once(tmp_path, elapsed, generic):
    items = _run(
        tmp_path,
        "return rotate(x)[:2], rotate(x).sum(), resize(x)",
        [("~", "<built-in function rotate>", 0.4), ("~", "resize", elapsed)],
    )
    kinds = {item.kind for item in items}
    assert {"SLICED_RESULT", "REDUCED_RESULT"} <= kinds
    assert ("CALL_COST" in kinds) == generic
