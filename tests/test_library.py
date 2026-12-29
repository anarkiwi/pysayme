"""Call-local effects on resolved standard-library symbols."""

import ast

import pytest

from pysayme.library import lookup


@pytest.mark.parametrize(
    "symbol,args,kind,effect",
    [
        ("len", "{f(): g()}", "int", "read"),
        ("len", "b'abc'", "int", "read"),
        ("range", "0, 8", "sequence", "allocate"),
        ("list", "", "sequence", "allocate"),
        ("set", "", "set", "allocate"),
        ("bool", "0", "bool", "pure"),
        ("bytes", "", "bytes", "allocate"),
    ],
)
def test_builtin_alias(symbol, args, kind, effect):
    call = ast.parse(f"alias({args})", mode="eval").body
    assert lookup(f"builtins.{symbol}", call) == (kind, effect, ())


@pytest.mark.parametrize(
    "expression,protocol",
    [
        ("builtins.len(items)", "len"),
        ("builtins.set(items)", "iter"),
        ("builtins.range(i, 5)", "index"),
        ("builtins.range(*[2])", "index"),
        ("builtins.int('10', base=2)", "int"),
        ("builtins.str(obj)", "str"),
        ("math.hypot(x, 2)", "number"),
        ("math.ceil(**options)", "number"),
    ],
)
def test_protocol_may_dispatch(expression, protocol):
    call = ast.parse(expression, mode="eval").body
    _, effect, tags = lookup(ast.unparse(call.func), call)
    assert (effect, tags) == ("unknown", (f"protocol.{protocol}",))


def test_math_kinds_and_unknown_symbols():
    call = ast.parse("alias(1.5)", mode="eval").body
    for name, kind in [("ceil", "int"), ("isnan", "bool"), ("sqrt", "float")]:
        assert lookup(f"math.{name}", call) == (kind, "pure", ())
    for name in ("ceil", "custom.ceil", "math.phase", "numpy.arange"):
        assert lookup(name, call) is None
