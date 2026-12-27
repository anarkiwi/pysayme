"""`veclive.live`: whether a name may be read once a loop is done."""

import ast
import textwrap

import pytest

from pysayme import veclive

LOOP = "for v in x:\n    acc += v"

# what follows (or surrounds, at `{loop}`) the loop -> whether `acc` may be read
AFTER = {
    "nothing": ("{loop}", False),
    "read": ("{loop}\nprint(acc)", True),
    "assigned": ("{loop}\nacc = 0\nprint(acc)", False),
    "augmented": ("{loop}\nacc += 1", True),
    "assigned_from_itself": ("{loop}\nacc = acc + 1", True),
    "unpacked": ("{loop}\nacc, b = 0, 1\nprint(acc)", False),
    "stored_through": ("{loop}\nout[acc] = 1", True),
    "item_stored": ("{loop}\nacc[0] = 1", True),
    "annotated_only": ("{loop}\nacc: int\nprint(acc)", True),
    "returned": ("{loop}\nreturn acc", True),
    "returns_first": ("{loop}\nreturn 0\nprint(acc)", False),
    "raises_first": ("{loop}\nraise ValueError(x)\nprint(acc)", False),
    "one_arm_assigns": ("{loop}\nif c:\n    acc = 0\nprint(acc)", True),
    "both_arms_assign": (
        "{loop}\nif c:\n    acc = 0\nelse:\n    acc = 1\nprint(acc)",
        False,
    ),
    "arm_reads": ("{loop}\nif c:\n    print(acc)\nacc = 0", True),
    "test_reads": ("{loop}\nif acc:\n    pass\nacc = 0", True),
    "loop_reads": ("{loop}\nfor k in y:\n    print(acc)", True),
    "loop_iterates_it": ("{loop}\nfor k in acc:\n    pass", True),
    "loop_assigns_then_read": ("{loop}\nfor k in y:\n    acc = k\nprint(acc)", True),
    "loop_binds_it": ("{loop}\nfor acc in y:\n    print(acc)", False),
    "loop_else_reads": ("{loop}\nfor k in y:\n    pass\nelse:\n    print(acc)", True),
    "while_tests_it": ("{loop}\nwhile acc:\n    pass", True),
    "with_binds_it": ("{loop}\nwith open(x) as acc:\n    print(acc)", False),
    "with_reads_it": ("{loop}\nwith open(acc):\n    pass", True),
    "with_body_reads": ("{loop}\nwith open(x):\n    print(acc)", True),
    "try_reads": ("{loop}\ntry:\n    acc = 0\nfinally:\n    print(acc)", True),
    "comprehension_binds_it": ("{loop}\nprint([acc for acc in y])", False),
    "comprehension_iterates_it": ("{loop}\nprint([acc for acc in acc])", True),
    "comprehension_reads_it": ("{loop}\nprint([k + acc for k in y])", True),
    "lambda_reads": ("{loop}\ng = lambda: acc", True),
    "def_reads": ("def g():\n    return acc\n{loop}", True),
    "def_binds_its_own": ("def g(acc):\n    return acc\n{loop}", False),
    "def_assigns_its_own": ("def g():\n    acc = 1\n    return acc\n{loop}", False),
    "def_declares_it": ("def g():\n    nonlocal acc\n    acc += 1\n{loop}", True),
    "def_inside_def_reads": (
        "def g():\n    def h():\n        return acc\n    return h\n{loop}",
        True,
    ),
    "class_reads": ("{loop}\nclass K:\n    total = acc", True),
    "inside_if_then_read": ("if c:\n{loop}\nprint(acc)", True),
    "inside_if_then_assigned": ("if c:\n{loop}\nacc = 0", False),
    "inside_with": ("with open(x):\n{loop}\nprint(acc)", True),
    "inside_try_handler_reads": (
        "try:\n{loop}\nexcept ValueError:\n    print(acc)",
        True,
    ),
    "inside_try_nothing_reads": ("try:\n{loop}\nexcept ValueError:\n    pass", False),
    "inside_loop_carried": ("for k in y:\n{loop}", True),
    "inside_loop_reset_first": ("for k in y:\n    acc = 0\n{loop}", False),
    "inside_loop_reset_after": ("for k in y:\n{loop}\n    acc = 0", False),
    "inside_loop_reset_after_break": (
        "for k in y:\n{loop}\n    if k:\n        break\n    acc = 0\nprint(acc)",
        True,
    ),
    "inside_loop_that_binds_it": ("for acc in y:\n{loop}", False),
    "inside_while_that_tests_it": ("while acc < 9:\n{loop}", True),
    "inside_while_else_reads": ("while c:\n{loop}\nelse:\n    print(acc)", True),
    "inside_match_case": ("match c:\n    case 1:\n    {loop}\nprint(acc)", True),
}


def parsed(text):
    """``(body, the loop)`` of `text` with `LOOP` at ``{loop}``, indented to fit
    where a line before it opens a block."""
    lines = []
    for line in text.split("\n"):
        if "{loop}" in line:
            opens = lines and lines[-1].rstrip().endswith(":")
            pad = len(lines[-1]) - len(lines[-1].lstrip()) + 4 if opens else 0
            pad = max(pad, len(line) - len(line.lstrip()))
            line = textwrap.indent(LOOP, " " * pad)
        lines.append(line)
    body = ast.parse("\n".join(lines)).body
    loops = [
        n
        for n in ast.walk(ast.Module(body, []))
        if isinstance(n, ast.For) and ast.unparse(n) == LOOP
    ]
    return body, loops[0]


@pytest.mark.parametrize("name", AFTER)
def test_live(name):
    text, want = AFTER[name]
    body, loop = parsed(text)
    assert veclive.live(body, loop, "acc") is want
    assert veclive.live(body, loop, "unused") is False


def test_end_of_the_body_answers_as_told():
    body, loop = parsed("{loop}")
    assert veclive.live(body, loop, "acc", at_end=True)
    body, loop = parsed("{loop}\nacc = 0")
    assert not veclive.live(body, loop, "acc", at_end=True)


def test_loop_that_is_not_in_the_body_may_be_read():
    body, _ = parsed("{loop}")
    assert veclive.live(body, ast.parse(LOOP).body[0], "acc")
