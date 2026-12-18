"""The policy's verdicts: findings a gate fails on, keyed for the allowlist, from facts."""

import numpy as np
import pytest

from pysayme import arrays, churn, gate, gil, policy, probes
from pysayme.cli import main
from pysayme.config import Config


def _facts(*recorders, probed=()) -> churn.Facts:
    """`churn.Facts` of arrays recorders (each its own process) and probe records."""
    facts = churn.Facts()
    for worker, recorder in enumerate(recorders):
        for line in recorder.lines("test"):
            facts.add(line, worker)
    if probed:
        for line in (probes.header("test"), *probed):
            facts.add(line, len(recorders))
    return facts


def _recorder(scope="t1") -> arrays.Recorder:
    out = arrays.Recorder(floor=64)
    out.scope = scope
    return out


def test_an_integer_range_fixed_across_sizes_is_a_finding_and_a_growing_one_a_note():
    rec = _recorder()
    rec.add("p.py:labels", np.arange(4096, dtype=np.int64) % 7 - 3)
    rec.add("p.py:labels", np.arange(8192, dtype=np.int64) % 5 - 2)
    rec.add("p.py:mask", np.arange(4096) % 2)
    rec.add("p.py:index", np.arange(4096, dtype=np.int64))
    rec.add("p.py:index", np.arange(8192, dtype=np.int64))
    found, occurred, notes = policy.memory_verdict(_facts(rec))
    key = "narrow:p.py:labels -> int64:int8"
    assert set(found) == {key}
    assert "fit int8 exactly in every traced call (fixed range at 2 sizes; 2 calls" in (
        found[key]
    )
    assert occurred == {
        key, "narrow:p.py:mask -> int64:bool", "narrow:p.py:index -> int64:uint16"
    }  # fmt: skip
    assert "p.py:mask int64:bool: seen at one size" in notes
    assert "p.py:index int64:uint16: range grows with size" in notes
    rules = policy.Policy(narrow_sizes=3)
    found, _, notes = policy.memory_verdict(_facts(rec), rules)
    assert not found
    assert "p.py:labels int64:int8: seen at 2 sizes, fewer than 3" in notes


def test_older_facts_without_ranges_leave_integer_narrowings_notes():
    rec = _recorder()
    rec.add("p.py:labels", np.arange(4096, dtype=np.int64) % 7)
    rec.add("p.py:labels", np.arange(8192, dtype=np.int64) % 7)
    rec.add("p.py:mask", np.arange(4096) % 2)
    facts = churn.Facts()
    for line in rec.lines("test"):
        line.pop("ranges", None)
        line.pop("ranges_dropped", None)
        facts.add(line, 0)
    assert all(r["ranges"] == {} for r in facts.returned())
    found, occurred, notes = policy.memory_verdict(facts)
    assert found == {}
    assert occurred == {
        "narrow:p.py:labels -> int64:uint8", "narrow:p.py:mask -> int64:bool"
    }  # fmt: skip
    assert "p.py:labels int64:uint8: no range per size in the facts" in notes
    assert "p.py:mask int64:bool: seen at one size" in notes


def test_ranges_merge_exactly_over_workers_and_runs(tmp_path):
    one, two = _recorder(), _recorder("t2")
    one.add("p.py:labels", np.arange(4096, dtype=np.int64) % 7)
    one.add("p.py:labels", np.arange(8192, dtype=np.int64) % 5 + 1)
    two.add("p.py:labels", np.arange(8192, dtype=np.int64) % 9 - 2)
    two.add("p.py:labels", np.arange(1024, dtype=np.int64) % 3)
    want = {1024: [0, 2], 4096: [0, 6], 8192: [-2, 6]}
    for pair in ((one, two), (two, one)):
        rows = _facts(*pair).returned()
        assert len(rows) == 1
        row = rows[0]
        assert row["ranges"] == want and row["ranges_dropped"] == 0
        assert (row["min"], row["max"]) == (-2, 6)
    paths = []
    for at, rec in enumerate((one, two)):
        paths.append(tmp_path / f"run{at}.jsonl")
        churn.append(paths[-1], rec.lines("test"))
    assert [r["ranges"] for r in churn.load(paths).returned()] == [want]


def test_ranges_are_kept_for_the_first_sizes_and_the_rest_counted(monkeypatch):
    monkeypatch.setattr(arrays, "SIZES", 2)
    rec = _recorder()
    for size in (1024, 2048, 4096, 4096):
        rec.add("p.py:labels", np.arange(size, dtype=np.int64) % 7)
    [line] = [r for r in rec.lines("test") if r["kind"] == "array"]
    assert line["ranges"] == {"1024": [0, 6], "2048": [0, 6]}
    assert line["ranges_dropped"] == 2
    assert arrays.header("test")["caps"]["sizes"] == 2
    found, _, _ = policy.memory_verdict(_facts(rec))
    assert "fixed range at 2 sizes" in found["narrow:p.py:labels -> int64:uint8"]
    rec.add("p.py:labels", np.arange(8192, dtype=np.int64) % 100)
    found, _, notes = policy.memory_verdict(_facts(rec))
    assert not found
    assert "p.py:labels int64:uint8: range grows past the sizes kept" in notes


def test_float_levels_are_a_finding_and_a_grid_a_note():
    rec = _recorder()
    rec.add("p.py:levels", (np.arange(1 << 14) % 4) * 0.25)
    rec.add("p.py:grid", np.arange(4096) * 0.5)
    rec.add("p.py:short", np.arange(512) % 200 * 0.5)
    found, _, notes = policy.memory_verdict(_facts(rec))
    assert set(found) == {"narrow:p.py:levels -> float64:float32"}
    assert (
        "(alphabet; 1 call in 1 test" in found["narrow:p.py:levels -> float64:float32"]
    )
    assert "p.py:grid float64:float32: many distinct values" in notes
    assert "p.py:short float64:float32: few values, but few repeats: a grid" in notes
    rules = policy.Policy(alphabet_reuse=1 << 13)
    assert not policy.memory_verdict(_facts(rec), rules).found


def test_complex_narrowings_are_structural():
    rng = np.random.default_rng(0)
    rec = _recorder()
    rec.add(
        "p.py:samples",
        (rng.standard_normal(4096) * 1.0j).astype(np.complex64).astype(complex),
    )
    rec.add("p.py:real", np.arange(4096) + 0j)
    found, _, notes = policy.memory_verdict(_facts(rec))
    assert "structural" in found["narrow:p.py:samples -> complex128:complex64"]
    assert "p.py:real complex128:float32: no imaginary part in one test" in notes
    rec.scope = "t2"
    rec.add("p.py:real", np.arange(4096) + 0j)
    assert "narrow:p.py:real -> complex128:float32" in (
        policy.memory_verdict(_facts(rec)).found
    )


def test_the_narrowest_is_the_join_and_a_handed_width_is_the_callers():
    rec = _recorder()
    rec.add("p.py:labels", np.arange(4096, dtype=np.int64) % 7)
    rec.add("p.py:labels", np.arange(4096, dtype=np.int64) - 2000)
    rec.add("p.py:view", np.arange(4096, dtype=np.int64), {"<i8"})
    _, occurred, notes = policy.memory_verdict(_facts(rec))
    assert "p.py:labels int64:int16" in notes
    assert not any("view" in k for k in occurred)


def test_replicas_are_findings_and_one_function_s_twice_a_note():
    rng = np.random.default_rng(1)
    rec = _recorder()
    x = rng.standard_normal(4096)
    rec.add("p.py:signal", x)
    y = x.copy()
    rec.add("p.py:snapshot", y)
    a = x * 2
    rec.add("p.py:doubled", a)
    b = x * 2
    rec.add("p.py:doubled", b)
    found, occurred, notes = policy.memory_verdict(_facts(rec))
    key = "replica:p.py:snapshot -> p.py:signal"
    assert set(found) == {key} and occurred == {key}
    assert "(1 time, up to 33 kB held twice)" in found[key]
    assert "p.py:doubled: 1 time, up to 33 kB" in notes
    small = policy.Policy(memory_min_bytes=1 << 20)
    assert policy.memory_verdict(_facts(rec), small)[:2] == ({}, {key})
    del x, y, a, b


def test_a_materialized_broadcast_is_a_finding_and_a_constant_a_note():
    rng = np.random.default_rng(0)
    rec = _recorder()
    for n in (1, 2):
        row = rng.standard_normal(512)
        rec.add("p.py:tiled", np.tile(row, (8, 1)))
        rec.add("p.py:varied", rng.standard_normal((8, 512)))
        rec.add("p.py:filled", np.full(4096, float(n)))
    rec.add("p.py:once", np.tile(row, (8, 1)))
    found, occurred, notes = policy.memory_verdict(_facts(rec))
    key = "broadcast:p.py:tiled -> axis 0"
    assert key in found and "np.broadcast_to" in found[key]
    assert not any("varied" in k or "once" in k for k in occurred)
    assert "p.py:filled: 2 calls in 1 test" in notes
    assert (
        key
        not in policy.memory_verdict(_facts(rec), policy.Policy(broadcast_calls=3))[1]
    )


def test_retention_is_gated_on_the_ratio_not_the_bytes():
    rec = _recorder()
    small = [np.zeros(512)[:8], np.zeros(3 << 12)[: 1 << 12]]
    rec.add("p.py:small_head", small[0])
    rec.add("p.py:third", small[1])
    held = np.zeros(1 << 16)
    rec.add("p.py:shared", held[:16])
    rec.check()
    facts = _facts(rec)
    rules = policy.Policy(memory_min_bytes=1 << 20)
    found, occurred, notes = policy.memory_verdict(facts, rules)
    assert set(found) == {"retain:p.py:small_head"}
    assert "64x the views" in found["retain:p.py:small_head"]
    assert {k for k in occurred if k.startswith("retain:")} == {
        "retain:p.py:small_head", "retain:p.py:third"
    }  # fmt: skip
    assert "p.py:shared: 128 B" not in notes and "  p.py:shared: " in notes
    assert "third" not in notes  # confirmed, under the ratio: neither
    found = policy.memory_verdict(facts, rules.but(arrays_retain_ratio=2)).found
    assert set(found) == {"retain:p.py:small_head", "retain:p.py:third"}
    del small, held


def _probe(func, test, **outcome):
    return {
        "kind": "probe", "test": test, "func": func, "index": -1, "bytes": 1 << 17,
        "dtype": "<f8", "shape": [1 << 14], "downstream": 3, "decisions": 1,
        "unstable": [], "applied": True, "void": False, "halves": {}, "round": False,
        **outcome,
    }  # fmt: skip


def test_the_sensitivity_verdict_gates_void_and_partial_and_notes_precision():
    records = [
        _probe("p.py:unused", t, void=True) for t in ("a", "b")
    ] + [
        _probe("p.py:spectrum", t, halves={"0:lo": False, "0:hi": True})
        for t in ("a", "b")
    ] + [
        _probe("p.py:smooth", "a", round=True),
        _probe("p.py:smooth", "b", round=True, bytes=1 << 10),
        _probe("p.py:dead", "a", void=True, downstream=0),
        _probe("p.py:skipped", "a", applied=False, void=None),
        {"kind": "probe_skip", "test": "c", "why": "unstable"},
        {"kind": "probe_skip", "test": "d", "why": "failed"},
    ]  # fmt: skip
    facts = _facts(probed=records)
    found, occurred, notes = policy.sensitivity_verdict(facts)
    assert set(found) == {
        "void:p.py:unused", "partial:p.py:spectrum -> axis 0 second half"
    }  # fmt: skip
    assert occurred == set(found)
    assert "in 2 tests: its computation is dead there" in found["void:p.py:unused"]
    assert "1 tests left out: two observed runs differed" in notes
    assert "[precision:p.py:smooth -> float64:float32]" in notes
    assert "(1 in two or more tests" in notes
    found, occurred, notes = policy.sensitivity_verdict(
        facts, policy.Policy(probes_min_bytes=1 << 20)
    )
    assert found == {} and len(occurred) == 2 and "precision:" not in notes


def test_the_merged_verdict_and_the_keys_each_backend_judges():
    rec = _recorder()
    rec.add("p.py:levels", (np.arange(1 << 14) % 4) * 0.25)
    facts = _facts(rec, probed=[_probe("p.py:unused", "a", void=True)])
    found, occurred, notes = policy.verdict(facts)
    assert set(found) == {"narrow:p.py:levels -> float64:float32", "void:p.py:unused"}
    assert occurred == set(found) and notes == ""
    assert policy.judged_keys(facts) == policy.KEYS["arrays"] + policy.KEYS["probes"]
    assert policy.judged_keys(_facts(rec)) == policy.KEYS["arrays"]
    assert policy.verdict(churn.Facts()) == ({}, set(), "")


def test_check_facts_judges_the_allowlist_of_the_loaded_backends_only():
    rec = _recorder()
    rec.add("p.py:levels", (np.arange(1 << 14) % 4) * 0.25)
    rec.add("p.py:grid", np.arange(4096) * 0.5)
    facts = _facts(rec)
    found_key = "narrow:p.py:levels -> float64:float32"
    allow = {
        "narrow:p.py:gone -> float64:float32": "old",
        "void:p.py:unused": "not probed here",
        "repeat:x.py:f -> numpy:sort": "a traced run's",
        "p.py:f -> lib:f": "a duplicate",
    }
    res = gate.check_facts(Config(allow=allow), facts)
    assert set(res.new) == {found_key}
    assert res.stale == ["narrow:p.py:gone -> float64:float32"]
    assert "many distinct values" in res.info and "pysayme churn collect" in str(res)
    assert not res.ok
    allow = {found_key: "levels are the format", "void:p.py:unused": "elsewhere"}
    assert gate.check_facts(Config(allow=allow), facts).ok
    partial = gate.check_facts(Config(allow={"retain:p.py:x": "r"}), facts, None, 3)
    assert partial.unexercised == ["retain:p.py:x"] and partial.deselected == 3
    assert gate.check_facts(Config(allow={"void:x": "r"}), churn.Facts()).ok
    # The static gate leaves the facts' keys to check_facts.
    assert gate.check(Config(allow={found_key: "r"}), {}).ok
    claimed = {found_key: {"reason": "r", "claim": "parity"}}
    bad = gate.check_facts(Config(allow=claimed), facts)
    assert bad.invalid == [
        f"{found_key}: claim 'parity' cannot apply to a narrow: key; give only a reason"
    ]


@pytest.mark.parametrize("rows", [0, 1])
def test_the_report_prints_the_findings_and_notes(tmp_path, capsys, rows):
    rec = _recorder()
    rec.add("p.py:levels", (np.arange(1 << 14) % 4) * 0.25)
    rec.add("p.py:grid", np.arange(4096) * 0.5 + rows)
    out = tmp_path / "f.jsonl"
    churn.append(out, rec.lines("test"))
    rules = tmp_path / "p.toml"
    rules.write_text(f"notes-top = {rows}\nmemory-min-bytes = 4096\n")
    assert main(["churn", "report", "--policy", str(rules), str(out)]) == 0
    text = capsys.readouterr().out
    assert "pysayme: 1 findings a gate fails on (pysayme churn verdicts;" in text
    assert "  p.py:levels returns float64 arrays whose values fit float32" in text
    assert "[narrow:p.py:levels -> float64:float32]" in text
    assert "1 narrowings left out" in text
    assert "  p.py:grid float64:float32: many distinct values" in text


def test_a_policy_file_names_the_verdict_settings(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text(
        "memory-min-bytes = 1\nbroadcast-calls = 3\nalphabet-distinct = 16\n"
        "alphabet-reuse = 2\nnarrow-sizes = 3\nnotes-top = 0\n"
    )
    rules = policy.read_policy(path)
    assert (
        rules.memory_min_bytes, rules.broadcast_calls, rules.alphabet_distinct,
        rules.alphabet_reuse, rules.narrow_sizes, rules.notes_top,
    ) == (1, 3, 16, 2, 3, 0)  # fmt: skip
    defaults = policy.Policy()
    assert (defaults.memory_min_bytes, defaults.arrays_retain_ratio) == (4096, 4)
    assert (defaults.probes_min_bytes, defaults.broadcast_calls) == (1 << 16, 2)
    assert (defaults.alphabet_reuse, defaults.alphabet_distinct) == (8, 256)
    assert defaults.narrow_sizes == 2
    path.write_text("narrow-sizes = 1\n")
    with pytest.raises(ValueError, match="narrow-sizes = 1: at least 2"):
        policy.read_policy(path)


LEVELS = "narrow:p.py:levels -> float64:float32"


def _verdicts(tmp_path, capsys, allow, *options):
    """``pysayme churn verdicts`` of an arrays run with one finding (`LEVELS`), under a
    pyproject whose allowlist is `allow`: (exit code, stdout, stderr)."""
    rec = _recorder()
    rec.add("p.py:levels", (np.arange(1 << 14) % 4) * 0.25)
    rec.add("p.py:grid", np.arange(4096) * 0.5)
    facts = tmp_path / "f.jsonl"
    churn.append(facts, rec.lines("test"))
    config = tmp_path / "pyproject.toml"
    entries = "".join(f'"{k}" = "{v}"\n' for k, v in allow.items())
    config.write_text("[tool.pysayme.allow]\n" + entries)
    code = main(["churn", "verdicts", "--config", str(config), *options, str(facts)])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_verdicts_fails_on_a_new_finding_with_its_key_and_how_to_allow_it(
    tmp_path, capsys
):
    code, out, _ = _verdicts(tmp_path, capsys, {})
    assert code == 1
    assert "p.py:levels returns float64 arrays whose values fit float32" in out
    assert f"[{LEVELS}]" in out
    assert "add its key (in brackets) to\n[tool.pysayme.allow]" in out
    assert "p.py:grid float64:float32: many distinct values" in out


def test_verdicts_passes_an_allowlisted_finding_and_lists_it_with_all(tmp_path, capsys):
    allow = {LEVELS: "levels are the file format"}
    code, out, _ = _verdicts(tmp_path, capsys, allow)
    assert code == 0 and LEVELS not in out and "tool.pysayme.allow" not in out
    code, out, _ = _verdicts(tmp_path, capsys, allow, "--all")
    assert code == 0 and f"[{LEVELS}]" in out


@pytest.mark.parametrize(
    "allow, says",
    [
        (
            {LEVELS: "the format", "retain:p.py:gone": "old"},
            "remove from [tool.pysayme.allow], they no longer match:\n"
            "  retain:p.py:gone",
        ),
        ({LEVELS: ""}, f"[tool.pysayme.allow] entries need a reason:\n  {LEVELS}"),
    ],
)
def test_verdicts_fails_on_a_stale_or_unreasoned_entry(tmp_path, capsys, allow, says):
    code, out, _ = _verdicts(tmp_path, capsys, allow)
    assert code == 1 and says in out


def test_a_policy_file_flips_a_verdict(tmp_path, capsys):
    rules = tmp_path / "p.toml"
    rules.write_text(f"alphabet-reuse = {1 << 13}\n")
    assert _verdicts(tmp_path, capsys, {})[0] == 1
    code, out, _ = _verdicts(tmp_path, capsys, {}, "--policy", str(rules))
    assert code == 0 and LEVELS not in out


def test_verdicts_needs_arrays_or_probes_facts(tmp_path, capsys):
    none = tmp_path / "none.jsonl"
    none.write_text("")
    assert main(["churn", "verdicts", str(none)]) == 2
    assert f"no facts in {none}" in capsys.readouterr().err
    other = tmp_path / "gil.jsonl"
    churn.append(other, gil.Heartbeat(0.02, 0.001).lines("test")[:1])
    assert main(["churn", "verdicts", str(other)]) == 2
    assert "no arrays or probes facts in" in capsys.readouterr().err
