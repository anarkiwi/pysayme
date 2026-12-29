"""Program-local syntax occurrences and per-scope control flow for the lab."""

import ast
import json
import math

from pysayme import Config, vectorize
from pysayme.vecexpr import _dotted

SCHEMA = {
    name: "program_id VARCHAR, " + columns
    for name, columns in {
        "operations": (
            "op_id INTEGER, parent_id INTEGER, field_name VARCHAR, slot INTEGER, "
            "kind VARCHAR, line INTEGER, col INTEGER, end_line INTEGER, "
            "end_col INTEGER, attrs VARCHAR"
        ),
        "annotations": "owner_id INTEGER, annotation_id INTEGER, role VARCHAR",
        "accesses": "op_id INTEGER, base_id INTEGER, index_id INTEGER, mode VARCHAR",
        "calls": "op_id INTEGER, callee_id INTEGER, receiver_id INTEGER, dotted VARCHAR",
        "functions": (
            "scope_id INTEGER, qualname VARCHAR, parameters VARCHAR, unsupported VARCHAR, "
            "entry_block INTEGER, exit_block INTEGER"
        ),
        "control_blocks": "scope_id INTEGER, block_id INTEGER, op_id INTEGER, kind VARCHAR",
        "control_edges": (
            "scope_id INTEGER, source_block INTEGER, edge_pos INTEGER, target_block INTEGER"
        ),
        "bindings": "scope_id INTEGER, block_id INTEGER, name VARCHAR, mode VARCHAR",
        "loops": (
            "scope_id INTEGER, op_id INTEGER, kind VARCHAR, parent_loop INTEGER, "
            "header INTEGER, start_id INTEGER, stop_id INTEGER, step_id INTEGER"
        ),
    }.items()
}

_TYPES = {
    name: cls
    for name, cls in vars(ast).items()
    if isinstance(cls, type) and issubclass(cls, ast.AST)
}
_COORDS = ("lineno", "col_offset", "end_lineno", "end_col_offset")


def _literal(value):
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    if value is Ellipsis:
        return {"ellipsis": True}
    if isinstance(value, complex):
        return {"complex": str(value)}
    if isinstance(value, float) and not math.isfinite(value):
        return {"float": str(value)}
    if isinstance(value, int) and value.bit_length() > 64:
        return {"int": hex(value)}
    return value


def _decode(obj):
    match obj:
        case {"bytes": data}:
            return bytes.fromhex(data)
        case {"ellipsis": True}:
            return Ellipsis
        case {"complex": data}:
            return complex(data)
        case {"float": data}:
            return float(data)
        case {"int": data}:
            return int(data, 16)
    return obj


def operation_rows(tree, ids, parents):
    """One preorder ID per occurrence, including shared operator and context nodes."""
    stack = [(tree, None, None, None, None)]
    ordinal = 0
    while stack:
        node, parent, field, slot, loop = stack.pop()
        op = ordinal
        ordinal += 1
        ids[node] = op
        if isinstance(node, (ast.For, ast.While)):
            parents[node] = loop
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            loop = None
        attrs, children = {}, []
        for name, value in ast.iter_fields(node):
            if isinstance(value, ast.AST):
                children.append((value, op, name, None, loop))
                attrs[name] = None
            elif isinstance(value, list):
                owner = op if name == "body" and node in parents else loop
                attrs[name] = parts = []
                for i, item in enumerate(value):
                    if isinstance(item, ast.AST):
                        children.append((item, op, name, i, owner))
                        item = None
                    parts.append(item)
            else:
                attrs[name] = _literal(value)
        stack.extend(reversed(children))
        yield (
            op,
            parent,
            field,
            slot,
            type(node).__name__,
            *(getattr(node, key, None) for key in _COORDS),
            json.dumps(attrs, separators=(",", ":")),
        )


def replay(operations):
    """Reconstruct one module from its operations in any order, without parsing source."""
    nodes = []
    program = None
    for row in sorted(operations, key=lambda r: r[1]):
        pid, op, parent, field, slot, kind, *coords, raw = row
        cls = _TYPES[kind]
        attrs = json.loads(raw, object_hook=_decode)
        if set(attrs) != set(cls._fields) or op != len(nodes):
            raise ValueError("incompatible operation schema")
        node = cls(**attrs)
        node.op_id = op
        for key, value in zip(_COORDS, coords, strict=True):
            if value is not None:
                setattr(node, key, value)
        if not op and parent is None and isinstance(node, ast.Module):
            program = pid
        elif pid != program or parent is None or not 0 <= parent < op:
            raise ValueError("invalid operation parent or program")
        else:
            owner = nodes[parent]
            if field not in owner._fields:
                raise ValueError("invalid operation field")
            if slot is None:
                setattr(owner, field, node)
            else:
                getattr(owner, field)[slot] = node
        nodes.append(node)
    if not nodes:
        raise ValueError("no operations")
    return nodes[0]


def _syntax(ids):
    augmented = set()
    for node, op in ids.items():
        if isinstance(node, ast.AugAssign):
            augmented.add(node.target)
        elif isinstance(node, (ast.Subscript, ast.Attribute)):
            mode = "update" if node in augmented else type(node.ctx).__name__.lower()
            yield "accesses", (
                op,
                ids[node.value],
                ids.get(getattr(node, "slice", None)),
                mode,
            )
        elif isinstance(node, ast.Call):
            receiver = node.func.value if isinstance(node.func, ast.Attribute) else None
            yield "calls", (op, ids[node.func], ids.get(receiver), _dotted(node.func))
        elif isinstance(node, (ast.arg, ast.AnnAssign)) and node.annotation:
            role = "parameter" if isinstance(node, ast.arg) else "assignment"
            yield "annotations", (op, ids[node.annotation], role)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns:
            yield "annotations", (op, ids[node.returns], "return")


def _control(tree, ids, parents):
    for qual, fn, scope in vectorize.scopes(tree, Config()):
        sid = ids[fn or tree]
        graph = scope.graph()
        yield "functions", (
            sid,
            qual,
            json.dumps(scope.parameters),
            json.dumps(sorted(graph.unsupported)),
            graph.entry,
            graph.exit,
        )
        for block, step in enumerate(graph.blocks):
            yield "control_blocks", (sid, block, ids.get(step.node), step.kind)
            for pos, dest in enumerate(graph.succ[block]):
                yield "control_edges", (sid, block, pos, dest)
            for mode, names in (("read", step.reads), ("write", step.writes)):
                for name in sorted(names):
                    yield "bindings", (sid, block, name, mode)
        for loop, desc in scope.iterations().items():
            region = graph.loops.get(loop)
            yield "loops", (
                sid,
                ids[loop],
                desc.kind,
                parents[loop],
                region.header if region else None,
                ids.get(desc.start),
                ids.get(desc.stop),
                ids.get(desc.step),
            )


def rows(program_id: str, source: str):
    """Emit (relation, tuple) for a single source, including unsupported syntax."""
    tree = ast.parse(source)
    ids, parents = {}, {}
    for record in operation_rows(tree, ids, parents):
        yield "operations", (program_id, *record)
    for table, record in _syntax(ids):
        yield table, (program_id, *record)
    for table, record in _control(tree, ids, parents):
        yield table, (program_id, *record)
