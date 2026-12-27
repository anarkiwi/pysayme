"""Requirements parsing, dependency discovery and ``[tool.pysayme]`` loading."""

from textwrap import dedent

import pytest

from conftest import install, write_tree
from pysayme import config, load_config


def test_requirement_names(tmp_path):
    write_tree(
        tmp_path,
        {
            "requirements.txt": """
                # comment
                Alpha>=1.0  # trailing
                beta[extra]; python_version > "3.8"
                --index-url https://example.invalid/simple
                -e ./local
                gamma==2.0 \\
                    --hash=sha256:abc
                -r sub/more.txt
                not a requirement !!
            """,
            "sub/more.txt": "--requirement ../base.txt\ndelta\n",
            "base.txt": "epsilon\n",
        },
    )
    assert config.requirement_names(tmp_path / "requirements.txt") == [
        "Alpha",
        "beta",
        "gamma",
        "epsilon",
        "delta",
    ]


def pyproject(tmp_path, text):
    path = tmp_path / "pyproject.toml"
    path.write_text(dedent(text))
    return path


@pytest.mark.parametrize(
    "text, files, want",
    [
        (
            """
            [project]
            name = "Me"
            dependencies = ["fakelib"]
            [tool.pysayme]
            dists = ["x", "me", "Y_z", "y-z"]
            requirements = "r.txt"
            extra-dists = ["w"]
            ignore-dists = ["W"]
            """,
            {"r.txt": "rr\n"},
            ["x", "Y_z"],
        ),
        (
            """
            [project]
            dependencies = ["fakelib"]
            [tool.pysayme]
            requirements = ["r.txt", "s.txt"]
            extra-dists = ["w"]
            """,
            {"r.txt": "rr\n", "s.txt": "ss\nrr\n"},
            ["rr", "ss", "w"],
        ),
        (
            """
            [project]
            dependencies = ["fakelib>=1", "not-installed-pysayme"]
            optional-dependencies = {x = ["pytest"]}
            [tool.pysayme]
            """,
            {"requirements.txt": "rr\n"},
            ["fakelib"],
        ),
        (
            """
            [project]
            dependencies = ["not-installed-pysayme"]
            [tool.pysayme]
            """,
            {"requirements.txt": "rr\n"},
            ["rr"],
        ),
        ("[tool.pysayme]\n", {}, []),
    ],
)
@pytest.mark.usefixtures("site")
def test_discover_dists(tmp_path, text, files, want):
    write_tree(tmp_path, files)
    assert load_config(pyproject(tmp_path, text)).dists == want


def test_load_config_keys_and_overrides(tmp_path):
    path = pyproject(
        tmp_path,
        """
        [tool.pysayme]
        dists = ["a"]
        roots = ["src"]
        copy = 0.5
        min-shingles = 20
        self = false
        introspect = false
        [tool.pysayme.allow]
        "k -> v" = "reason"
        """,
    )
    cfg = load_config(path, copy=None, inlined=0.9, dists=["b"])
    assert (cfg.base, cfg.roots, cfg.dists) == (tmp_path, ["src"], ["b"])
    assert (cfg.copy, cfg.inlined, cfg.min_shingles) == (0.5, 0.9, 20)
    assert not cfg.self_join and load_config(path, self_join=True).self_join
    assert not cfg.introspect and load_config(path, introspect=True).introspect
    assert cfg.allow == {"k -> v": "reason"}
    assert config.has_section(path)
    assert not config.has_section(tmp_path / "missing.toml")
    pyproject(tmp_path, "[tool.other]\n")
    assert not config.has_section(path)
    assert load_config(tmp_path / "missing.toml").roots == ["."]


@pytest.mark.parametrize("key", ["bogus", "progress", "base"])
def test_unknown_keys(tmp_path, key):
    path = pyproject(tmp_path, f"[tool.pysayme]\n{key} = 1\n")
    with pytest.raises(ValueError, match=key):
        load_config(path)


@pytest.fixture(name="env")
def fixture_env(site):
    """Installed: fakelib, down (requires proj), further (requires down), extra-only
    (requires proj only in an extra), pytest-fake, and a copy named pysayme."""
    install(site, "down", {"down/__init__.py": ""}, ["proj>=1"])
    install(site, "further", {"further/__init__.py": ""}, ["down"])
    install(site, "extra-only", {"extra_only/__init__.py": ""}, ['proj; extra == "x"'])
    install(site, "pytest-fake", {"pytest_fake/__init__.py": ""})
    install(site, "pysayme-fake", {"pysayme_fake/__init__.py": ""})
    return site


def test_dependents(env):
    assert config.dependents("proj") == {"down", "further"}
    assert config.dependents("Down") == {"further"}
    assert config.dependents(None) == set() and config.dependents("fakelib") == set()
    assert env.is_dir()


SCOPED = """
    [project]
    name = "proj"
    dependencies = ["fakelib>=1"]
    [project.optional-dependencies]
    dev = ["pytest-fake", "down", "further", "extra-only", "missing-pysayme"]
    plot = ["pysayme-fake"]
    [tool.pysayme]
    """


@pytest.mark.usefixtures("env")
@pytest.mark.parametrize(
    "extra, dists, runtime, optional",
    [
        (
            "",
            ["fakelib", "extra-only", "pysayme-fake"],
            ["fakelib"],
            ["extra-only", "pysayme-fake"],
        ),
        (
            'tool-dists = []\nextra-dists = ["down"]',
            ["fakelib", "pytest-fake", "extra-only", "pysayme-fake", "down"],
            ["fakelib"],
            ["pytest-fake", "down", "extra-only", "pysayme-fake"],
        ),
        (
            'ignore-dists = ["fakelib"]',
            ["extra-only", "pysayme-fake"],
            [],
            ["extra-only", "pysayme-fake"],
        ),
        (
            'dists = ["fakelib", "down", "pytest-fake"]',
            ["fakelib", "pytest-fake"],
            None,
            [],
        ),
        (
            'tool-dists = ["pysayme-*"]',
            ["fakelib", "pytest-fake", "extra-only"],
            ["fakelib"],
            ["pytest-fake", "extra-only"],
        ),
    ],
)
def test_scoped_discovery(tmp_path, extra, dists, runtime, optional):
    cfg = load_config(pyproject(tmp_path, SCOPED + extra))
    assert (cfg.dists, cfg.runtime, cfg.optional) == (dists, runtime, optional)
    assert cfg.project["name"] == "proj"


@pytest.mark.usefixtures("env")
def test_tool_dist_kept_when_runtime(tmp_path):
    text = '[project]\ndependencies = ["pytest-fake", "pysayme"]\n[tool.pysayme]\n'
    cfg = load_config(pyproject(tmp_path, text))
    assert (cfg.dists, cfg.runtime) == (["pytest-fake"], ["pytest-fake"])
    text = '[tool.pysayme]\nrequirements = "r.txt"\n'
    (tmp_path / "r.txt").write_text("pytest-fake\nfakelib\n")
    cfg = load_config(pyproject(tmp_path, text))
    assert (cfg.dists, cfg.runtime) == (["fakelib"], None)


@pytest.mark.parametrize(
    "rel, wide",
    [
        ("tests/test_a.py", True),
        ("src/pkg/tests/helpers.py", True),
        ("test_top.py", True),
        ("src/pkg/test_util.py", True),
        ("conftest.py", True),
        ("src/pkg/conftest.py", True),
        ("tools/trace.py", True),
        ("scripts/run.py", True),
        ("src/pkg/tools/x.py", False),
        ("src/pkg/core.py", False),
        ("pkg/contest.py", False),
    ],
)
def test_wide_paths(rel, wide):
    assert config.Config().wide(rel) is wide


def test_test_paths_key_and_package_scope(tmp_path):
    path = pyproject(tmp_path, '[tool.pysayme]\ntest-paths = ["bench/*"]\n')
    cfg = load_config(path)
    assert cfg.wide("bench/b.py") and not cfg.wide("tests/test_a.py")
    assert cfg.package_scope({"x"}, {}) is None
    cfg.runtime, cfg.optional = ["Fake_Lib"], ["plot-lib", "dev-lib"]
    tops = {"plot-lib": {"plotlib"}, "dev-lib": {"devlib"}}
    assert cfg.package_scope({"plotlib", "os"}, tops) == {"fake-lib", "plot-lib"}
    assert cfg.package_scope(set(), tops) == {"fake-lib"}


@pytest.mark.usefixtures("env")
def test_runtime_dependency_in_a_cycle_is_kept(tmp_path):
    text = '[project]\nname = "proj"\ndependencies = ["down"]\n'
    text += 'optional-dependencies = {dev = ["further"]}\n[tool.pysayme]\n'
    cfg = load_config(pyproject(tmp_path, text))
    assert (cfg.dists, cfg.runtime, cfg.optional) == (["down"], ["down"], [])


def test_narrowings_take_reasons(tmp_path):
    path = pyproject(
        tmp_path,
        """
        [tool.pysayme]
        dists = ["a", "b"]
        exclude = ["gen/*"]
        strict-reasons = true
        strict-roots = true
        [tool.pysayme.ignore-dists]
        b = "the test oracle, never a dependency"
        """,
    )
    cfg = load_config(path)
    assert cfg.exclude == {"gen/*": ""}
    assert cfg.ignore_dists == {"b": "the test oracle, never a dependency"}
    assert cfg.dists == ["a"]
    assert cfg.strict_reasons and cfg.strict_roots
    assert not load_config(pyproject(tmp_path, "[tool.pysayme]\n")).strict_roots
    pyproject(tmp_path, '[tool.pysayme]\nexclude = "gen/*"\n')
    with pytest.raises(ValueError, match="exclude must be a list or a table"):
        load_config(path)


def test_test_thresholds(tmp_path):
    cfg = load_config(pyproject(tmp_path, "[tool.pysayme]\n"))
    assert cfg.test_thresholds() == (0.6, 0.8, 16, 40)
    path = pyproject(tmp_path, "[tool.pysayme.tests]\ncopy = 0.7\nmin-shingles = 20\n")
    assert load_config(path).test_thresholds() == (0.7, 0.8, 20, 40)
    pyproject(tmp_path, "[tool.pysayme.tests]\nbogus = 1\n")
    with pytest.raises(ValueError, match="bogus"):
        load_config(path)
    pyproject(tmp_path, "[tool.pysayme]\ntests = 1\n")
    with pytest.raises(ValueError, match="must be a table"):
        load_config(path)


def test_trace_keys(tmp_path):
    path = pyproject(
        tmp_path,
        """
        [tool.pysayme]
        trace = true
        trace-pure = ["pkg.mod:taps"]
        trace-primitives = ["pkg.mod:slow"]
        trace-forwarders = ["backend.py"]
        trace-ignore = ["verbose"]
        trace-children = false
        trace-output = "out/t.jsonl"
        trace-min-bytes = 64
        trace-pytest-args = ["-x", "tests"]
        trace-tests = true
        """,
    )
    cfg = load_config(path, discover=False)
    assert cfg.trace and not cfg.trace_children and not cfg.dists
    assert (cfg.trace_pure, cfg.trace_primitives) == (
        ["pkg.mod:taps"],
        ["pkg.mod:slow"],
    )
    assert (cfg.trace_forwarders, cfg.trace_ignore) == (["backend.py"], ["verbose"])
    assert (cfg.trace_output, cfg.trace_min_bytes) == ("out/t.jsonl", 64)
    assert cfg.trace_pytest_args == ["-x", "tests"] and cfg.trace_tests
    default = load_config(pyproject(tmp_path, "[tool.pysayme]\n"), discover=False)
    assert not default.trace and default.trace_children and not default.trace_tests
    assert (default.trace_output, default.trace_min_bytes) == (
        ".pysayme/trace.jsonl",
        4096,
    )
    assert not default.trace_pytest_args
    pyproject(tmp_path, "[tool.pysayme]\ntrace-outptu = 'x'\n")
    with pytest.raises(ValueError, match="trace-outptu"):
        load_config(path, discover=False)


@pytest.mark.parametrize(
    "table, project, want",
    [
        ({"ignore-dists": {"pytest": "r", "PySayMe": "r", "numpy": "r"}}, {}, 2),
        ({"ignore-dists": ["pytest-cov", "black"], "tool-dists": ["black"]}, {}, 1),
        ({"ignore-dists": ["pytest"], "dists": ["pytest"]}, {}, 0),
        ({"ignore-dists": ["pytest"]}, {"dependencies": ["pytest>=8"]}, 0),
        ({}, {}, 0),
    ],
)
def test_redundant_ignores(table, project, want):
    got = config.redundant_ignores(table, project)
    assert len(got) == want and "numpy" not in got


@pytest.mark.usefixtures("site")
def test_stdlib_joins_dists_and_runtime(tmp_path):
    text = """
        [project]
        dependencies = ["fakelib"]
        [tool.pysayme]
        stdlib = true
        ignore-dists = {pylint = "linter"}
        """
    cfg = load_config(pyproject(tmp_path, text))
    assert cfg.dists == ["fakelib", "stdlib"] == cfg.runtime
    assert cfg.redundant == ["pylint"]
    assert "stdlib" in cfg.package_scope(set(), {})
    off = load_config(pyproject(tmp_path, text.replace("stdlib = true", "")))
    assert off.dists == ["fakelib"] and not off.stdlib
    listed = pyproject(tmp_path, '[tool.pysayme]\ndists = ["fakelib"]\n')
    assert load_config(listed, stdlib=True).dists == ["fakelib", "stdlib"]
    assert load_config(listed, stdlib=True).runtime is None
