"""Effects apply to library dispatch only, independently of child evaluation."""

import ast

import pytest

from tools.lab.library import lookup


@pytest.mark.parametrize(
    "expression,kind,effect,protocol",
    [
        ("builtins.len([user()])", "int", "read", None),
        ("builtins.len('s')", "int", "read", None),
        ("builtins.range(1,5,2)", "sequence", "allocate", None),
        ("builtins.dict()", "mapping", "allocate", None),
        ("builtins.int('42')", "int", "pure", None),
        ("builtins.bytes(2)", "bytes", "allocate", None),
        ("math.isfinite(3)", "bool", "pure", None),
        ("math.log(8,2)", "float", "pure", None),
        ("math.floor(0.25)", "int", "pure", None),
        ("numpy.zeros((2,3))", "array", "allocate", None),
        ("numpy.ones(4)", "array", "allocate", None),
        ("numpy.arange(2.5)", "array", "allocate", None),
        ("builtins.len(x)", "int", "unknown", "len"),
        ("builtins.range(n)", "sequence", "unknown", "index"),
        ("builtins.range(*args)", "sequence", "unknown", "index"),
        ("builtins.list(values)", "sequence", "unknown", "iter"),
        ("builtins.float(obj)", "float", "unknown", "float"),
        ("builtins.isinstance(x, cls)", "bool", "unknown", "instancecheck"),
        ("math.sqrt(x)", "float", "unknown", "number"),
        ("numpy.empty((n,2))", "array", "unknown", "array"),
        ("numpy.zeros(2,dtype=custom)", "array", "unknown", "array"),
        ("numpy.ones(2,like=x)", "dynamic", "unknown", "array"),
        ("numpy.add(a,b,out=c)", "dynamic", "unknown", "array"),
        ("numpy.linspace(0,1)", "array", "unknown", "array"),
        ("numpy.linspace(0,1,retstep=True)", "sequence", "unknown", "array"),
        ("numpy.linspace(0,1,5,True,False)", "array", "unknown", "array"),
        ("numpy.linspace(*args)", "dynamic", "unknown", "array"),
        ("numpy.linspace(0,1,retstep=x)", "dynamic", "unknown", "array"),
    ],
)
def test_dispatch(expression, kind, effect, protocol):
    call = ast.parse(expression, mode="eval").body
    tags = (f"protocol.{protocol}",) if protocol else ()
    assert lookup(ast.unparse(call.func), call) == (kind, effect, tags)


def test_canonical_symbols_only():
    call = ast.parse("user.len([])", mode="eval").body
    assert lookup("user.len", call) is None
    assert lookup("len", call) is None
    assert lookup("math.phase", call) is None
