"""Block-local forwarding under an isolated Python frame contract."""

from io import StringIO
import subprocess

from tqdm import tqdm

# pylint: disable=import-error
from xdsl.context import Context
from xdsl.dialects import arith, builtin, func, scf
from xdsl.parser import Parser
from xdsl.printer import Printer

from . import pipeline


def _site(op):
    symbol = op.callee.root_reference.data
    kind, site = symbol.removeprefix("py_").rsplit("_", 1)
    return kind, int(site)


def _key(kind, node, args, constants):
    if kind == "attribute":
        return kind, args[0], node.attr
    if kind == "getitem":
        return kind, args[0], constants.get(args[1], args[1])
    return None


def _block(block, nodes, local, findings):
    """Forward known frame slots, retaining all stores and calls."""
    bindings, constants, lookups = {}, {}, {}
    for op in list(block.ops):
        if op.regions:
            bindings.clear()
            lookups.clear()
        if not isinstance(op, func.CallOp):
            continue
        kind, site = _site(op)
        node = nodes[site]
        args = op.operands
        if kind in ("load", "store") and node.id in local:
            if kind == "store":
                bindings[node.id] = args[0], site
                lookups.clear()
            elif node.id in bindings:
                value, origin = bindings[node.id]
                findings["forwarded"].append([site, origin])
                op.results[0].replace_all_uses_with(value)
                block.erase_op(op)
            else:
                bindings[node.id] = op.results[0], site
        elif kind == "constant":
            if isinstance(node.value, (int, str, bytes)):
                constants[op.results[0]] = (type(node.value), node.value)
        elif key := _key(kind, node, args, constants):
            if key in lookups:
                findings["lookups"].append([site, lookups[key]])
            lookups = {key: site}
        else:
            lookups.clear()


def _repeated(block):
    parent = block.parent_op()
    while parent:
        if isinstance(parent, (scf.ForOp, scf.WhileOp)):
            return True
        parent = parent.parent_op()
    return False


def _rewrite(module, nodes, local):
    findings = {"forwarded": [], "lookups": []}
    for block in list(module.walk_blocks()):
        if _repeated(block):
            _block(block, nodes, local, findings)
    module.verify()
    return findings


def evaluate(functions, metadata, opt):
    """Parse MLIR's generic assembly and verify rewritten modules independently."""
    if not functions:
        return {}, {}
    separator = "// -----"
    generic = subprocess.run(
        [*pipeline.command(opt), "--split-input-file", "--mlir-print-op-generic"],
        input=("\n" + separator + "\n").join(functions.values()) + "\n",
        text=True,
        check=True,
        stdout=subprocess.PIPE,
        timeout=120,
    ).stdout
    context = Context()
    for dialect in (builtin.Builtin, func.Func, scf.Scf, arith.Arith):
        context.load_dialect(dialect)
    results, rewritten = {}, {}
    for symbol, text in zip(
        tqdm(functions, desc="frame analysis", unit="module"),
        generic.split(separator),
        strict=True,
    ):
        module = Parser(context, text).parse_module()
        entries = [
            f.sym_name.data
            for f in module.ops
            if isinstance(f, func.FuncOp) and not f.is_declaration
        ]
        if entries != [symbol]:
            raise ValueError("structural module identity mismatch")
        results[symbol] = _rewrite(module, *metadata[symbol])
        if results[symbol]["forwarded"]:
            output = StringIO()
            Printer(stream=output, print_generic_format=True).print_op(module)
            rewritten[symbol] = output.getvalue()
    verified, _ = pipeline.verify(rewritten, opt)
    return results, verified
