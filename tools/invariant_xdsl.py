"""Probe scalar dependencies with xDSL's loop-invariant code motion pass."""

# pylint: disable=import-error
from xdsl.context import Context
from xdsl.dialects import arith, builtin, func, scf
from xdsl.ir import Block, Region
from xdsl.transforms.loop_invariant_code_motion import LoopInvariantCodeMotionPass

ARITHMETIC = {"+": arith.AddiOp, "-": arith.SubiOp, "*": arith.MuliOp}


def detect(operations) -> set[int]:
    """Return operation indices that LICM places in the entry block."""
    inputs = dict.fromkeys(
        operand
        for _, left, right in operations
        for operand in (left, right)
        if isinstance(operand, str) and operand != "varying"
    )
    index = builtin.IndexType()
    types = [index] * (3 + len(inputs))
    entry = Block(arg_types=types)
    fn = func.FuncOp("probe", (types, []), Region(entry))
    lower, upper, step, *args = entry.args
    body = Block(arg_types=[index])
    values = dict(zip(inputs, args, strict=True))
    values["varying"] = body.args[0]
    nodes = []
    for i, (symbol, left, right) in enumerate(operations):
        op = ARITHMETIC[symbol](values[left], values[right])
        nodes.append(op)
        values[i] = op.result

    body.add_ops([*nodes, scf.YieldOp()])
    loop = scf.ForOp(lower, upper, step, [], body)
    entry.add_ops([loop, func.ReturnOp()])
    module = builtin.ModuleOp([fn])
    module.verify()
    LoopInvariantCodeMotionPass().apply(Context(), module)
    module.verify()
    return {i for i, op in enumerate(nodes) if op.parent_block() is entry}
