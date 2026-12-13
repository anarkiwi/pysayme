"""Whether a project function could be lowered through XLA: a coverage check, no floor.

A memory floor (not built: docs/churn.md, "Not built yet") would run a numpy-only function as
``jax.numpy`` under ``jit`` and read XLA's temporary bytes. This is the check that would
gate it: which functions translate at all, by rebinding numpy's names to ``jax.numpy`` with
nothing else changed. A function translates when every call its body makes is a numpy (or
``numpy.fft``/``scipy.fft``) function ``jax.numpy`` has, a method of an array, or a
harmless builtin; when it stores to no item, slice or attribute (``a[i] = v``,
``a[i] += v``, ``out.real, out.imag = ...``); and when no ``if`` or ``while`` tests a value
computed from an array (``jit`` traces values abstractly). Its decorators, defaults and
annotations are not read: they run when the function is defined. Anything else is refused
with the first reason found. It runs no code but the imports `resolve` makes.
"""

from __future__ import annotations

# pylint: disable=too-many-return-statements,too-many-branches

import ast
import functools
import importlib.util
import inspect
import textwrap

from .vecexpr import ARRAY, _aliases
from .vectorize import _Scope

#: Builtins a traced function may call on shapes and Python values.
BUILTINS = frozenset(
    "len range float int abs min max tuple list zip enumerate isinstance round".split()
)
#: Array methods ``jax.numpy`` arrays have.
METHODS = frozenset(
    """sum mean std var prod max min any all argmax argmin cumsum cumprod astype reshape
    ravel flatten transpose swapaxes squeeze conj conjugate dot clip round take repeat
    sort argsort nonzero copy item""".split()
)
FFT = ("numpy.fft.", "scipy.fft.")


@functools.cache
def _jnp_names() -> frozenset | None:
    """The names ``jax.numpy`` has, None without JAX."""
    if importlib.util.find_spec("jax") is None:
        return None
    import jax.numpy as jnp  # pylint: disable=import-outside-toplevel,import-error

    names = set(dir(jnp)) | {f"fft.{n}" for n in dir(jnp.fft)}
    return frozenset(names | {f"linalg.{n}" for n in dir(jnp.linalg)})


def _fallback_names() -> frozenset:
    import numpy as np  # pylint: disable=import-outside-toplevel

    return (
        frozenset(n for n in dir(np) if not n.startswith("_"))
        | {f"fft.{n}" for n in dir(np.fft)}
        | {f"linalg.{n}" for n in dir(np.linalg)}
    )


def check(source: str, module_source: str, cfg) -> str:
    """``""`` when the function in `source` translates, else why not."""
    tree = ast.parse(textwrap.dedent(source))
    func = tree.body[0]
    if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return "not a function"
    if isinstance(func, ast.AsyncFunctionDef):
        return "a coroutine"
    names = _jnp_names() or _fallback_names()
    aliases = _aliases(ast.parse(module_source))
    args = func.args.posonlyargs + func.args.args + func.args.kwonlyargs
    sc = _Scope(aliases, {}, cfg, args, func.body)
    # The body alone: decorators, defaults and annotations run when the function is
    # defined, not when ``jit`` traces it (`floor` runs the unwrapped function).
    for node in (n for statement in func.body for n in ast.walk(statement)):
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
        ):
            return "defines a function or class"
        if isinstance(node, (ast.Yield, ast.YieldFrom, ast.Await)):
            return "a generator"
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.Try, ast.With)):
            return f"uses `{type(node).__name__.lower()}`"
        why = _stores(node)
        if why:
            return why
        if isinstance(node, (ast.If, ast.While, ast.IfExp, ast.Assert)):
            if _valued(node.test, sc):
                return f"branches on an array's values (line {node.lineno})"
        if isinstance(node, ast.Call):
            why = _call(node, sc, names)
            if why:
                return why
    return ""


def _targets(node) -> list:
    """What `node` stores to: an assignment's targets, a loop's, ``with ... as``'s."""
    if isinstance(node, ast.Assign):
        return node.targets
    if isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor)):
        return [node.target]
    if isinstance(node, ast.NamedExpr):
        return [node.target]
    return []


def _stores(node) -> str:
    """Why storing to `node`'s targets cannot be traced: an item or slice written in place,
    an attribute set, inside a tuple or list target too (``out.real, out.imag = ...``);
    ``""`` when it only binds names."""
    todo = list(_targets(node))
    while todo:
        target = todo.pop()
        if isinstance(target, (ast.Tuple, ast.List)):
            todo.extend(target.elts)
        elif isinstance(target, ast.Starred):
            todo.append(target.value)
        elif isinstance(target, ast.Subscript):
            return f"writes in place (line {node.lineno})"
        elif isinstance(target, ast.Attribute):
            return f"stores an attribute (line {node.lineno})"
    return ""


#: What an array says about its layout, known while ``jit`` traces it.
STATIC = frozenset(("shape", "ndim", "size", "dtype"))


def _valued(e, sc) -> bool:
    """Whether `e` reads an array's values, not only its shape or dtype."""
    if isinstance(e, ast.Attribute) and e.attr in STATIC:
        return False
    if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == "len":
        return False
    if (
        isinstance(e, ast.expr)
        and not isinstance(e, ast.Constant)
        and sc.kind(e) == ARRAY
    ):
        return not isinstance(e, ast.Subscript) or _valued(e.value, sc)
    return any(_valued(child, sc) for child in ast.iter_child_nodes(e))


def _call(node, sc, names) -> str:
    full = sc.res(node.func) or ""
    if full.startswith(FFT):
        tail = "fft." + full.split(".", 2)[2]
        return "" if tail in names else f"calls `{full}`, which jax.numpy lacks"
    head, _, tail = full.partition(".")
    if head == "numpy":
        return "" if tail in names else f"calls `{full}`, which jax.numpy lacks"
    if isinstance(node.func, ast.Attribute):
        if sc.kind(node.func.value) == ARRAY:
            m = node.func.attr
            return "" if m in METHODS else f"calls the array method `.{m}`"
        return f"calls `{ast.unparse(node.func)}`"
    if full in BUILTINS:
        return ""
    return f"calls `{full or ast.unparse(node.func)}`"


def check_function(function, cfg) -> str:
    """`check` of a live function, with its module's source for the import aliases."""
    try:
        source = inspect.getsource(function)
        module = inspect.getsource(inspect.getmodule(function))
    except (OSError, TypeError):
        return "no source"
    return check(source, module, cfg)


def resolve(func: str):
    """The live function `path:qualname` names, importing its module; None if it cannot."""
    path, _, qualname = func.partition(":")
    module = path.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
    try:
        target = importlib.import_module(module)
        for part in qualname.split("."):
            target = getattr(target, part)
    except Exception:  # pylint: disable=broad-exception-caught
        return None
    return inspect.unwrap(target)


def coverage(funcs, cfg) -> dict:
    """`func -> "" or why not` for each function the floor might lower."""
    out = {}
    for func in funcs:
        function = resolve(func)
        out[func] = (
            "cannot import" if function is None else check_function(function, cfg)
        )
    return out
