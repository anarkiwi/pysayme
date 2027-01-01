"""Project straight-line integer expressions onto arith and scf.

Assume plain integers with no index overflow and a valid positive-step range.
Each assignment has a separate observable sink. This probe measures arithmetic
work, without claiming that Python dispatch or stores can be reordered.
"""

import ast

from pysayme.origins import propagate
from pysayme.vecexpr import _stores
from tools.affine_model import _domain

_OPS = {ast.Add: "addi", ast.Sub: "subi", ast.Mult: "muli"}


def _assignments(loop, written):
    """Accept scalar bindings and writes indexed by the induction variable."""
    unstable = written | {loop.target.id}
    for statement in loop.body:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            raise ValueError("unsupported scalar statement")
        target = statement.targets[0]
        if isinstance(target, ast.Name):
            yield target.id, statement.value
        elif (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and target.value.id not in unstable
            and isinstance(target.slice, ast.Name)
            and target.slice.id == loop.target.id
        ):
            yield None, statement.value
        else:
            raise ValueError("unsupported scalar target")


def _binary(node, expr, body, remainder):
    def emit(op, lhs, rhs):
        ref = f"%v{len(body)}"
        body.append(f"{ref} = arith.{op} {lhs}, {rhs} : index")
        return ref

    if type(node.op) in _OPS:
        return emit(_OPS[type(node.op)], expr(node.left), expr(node.right))
    if remainder and isinstance(node.op, ast.Mod):
        if not isinstance(node.right, ast.Constant) or node.right.value == 0:
            raise ValueError("unproved positive divisor")
        lhs, rhs = expr(node.left), expr(node.right)
        quotient = emit("floordivsi", lhs, rhs)
        return emit("subi", lhs, emit("muli", quotient, rhs))
    raise ValueError("unsupported scalar expression")


def lower(scope, loop, name, *, hints=True, copies=True, terms=None, remainder=True):
    """Return (function text, '') or (None, exclusion reason)."""
    try:
        form = scope.iterations()[loop]
        start, step, trips = _domain(scope, form) if terms is None else (0, 1, None)
        if trips is not None and trips < 2:
            raise ValueError("short range")
        written = _stores(loop.body)
        index, *items = form.targets
        written.update(items)
        if index in written:
            raise ValueError("rebound induction")
        inputs, constants, values = {}, {}, {index: "%i"}
        args, body = [], []
        literals = None

        def constant(value):
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or not 0 <= value < 1 << 63
            ):
                raise ValueError("non-index literal")
            return constants.setdefault(value, f"%c{len(constants)}")

        def expr(node):
            nonlocal literals
            if isinstance(node, ast.Constant):
                return constant(node.value)
            if isinstance(node, ast.Name):
                if node.id in values:
                    return values[node.id]
                if node.id in written:
                    raise ValueError("carried scalar")
                if terms is not None or (
                    hints and scope.scalar_hints().get(node) == "int"
                ):
                    if (
                        terms is None
                        and isinstance(form.stop, ast.Name)
                        and node.id == form.stop.id
                    ):
                        return "%upper"
                    return inputs.setdefault(node.id, f"%arg{len(inputs)}")
                if not copies:
                    raise ValueError("literal propagation disabled")
                if literals is None:
                    literals = propagate(scope, {}, (ast.Constant,))
                if node in literals:
                    return constant(literals[node].value)
                raise ValueError("unknown scalar")
            if isinstance(node, ast.BinOp):
                return _binary(node, expr, body, terms is not None and remainder)
            raise ValueError("unsupported scalar expression")

        lo, stride = constant(start), constant(step)
        if trips is None:
            hi = "%upper"
            args.append("%upper: index")
        else:
            hi = constant(form.stop.value)
        outputs = (
            _assignments(loop, written)
            if terms is None
            else ((None, term) for term in terms)
        )
        for number, (target, value) in enumerate(outputs):
            result = expr(value)
            if target is not None:
                values[target] = result
            args.append(f"%out{number}: memref<?xindex>")
            body.append(f"memref.store {result}, %out{number}[%i] : memref<?xindex>")
        args.extend(f"{ref}: index" for ref in inputs.values())
        lines = [
            f"func.func @{name}({', '.join(args)}) {{",
            *(
                f"  {ref} = arith.constant {value} : index"
                for value, ref in constants.items()
            ),
            f"  scf.for %i = {lo} to {hi} step {stride} {{",
            *("    " + line for line in body),
            "  }",
            "  func.return",
            "}",
        ]
        return "\n".join(lines), ""
    except ValueError as error:
        return None, str(error)


def _arithmetic(text):
    """How many results in ``text`` come from arithmetic other than a constant."""
    return text.count("= arith.") - text.count("= arith.constant ")


def observe(function_text):
    """Count static arithmetic operations in the probe's single loop and function."""
    _, _, region = function_text.partition("scf.for ")
    return {
        "inside": _arithmetic(region.partition("}")[0]),
        "total": _arithmetic(function_text),
    }
