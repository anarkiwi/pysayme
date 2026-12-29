"""Experimental structured control flow over abstract Python object handles."""

import ast

from tools.affine_model import _domain


class Unsupported(ValueError):
    """First operation outside the structural grammar."""

    def __init__(self, node):
        self.node = node
        super().__init__(type(node).__name__)


class Model:
    """Emit normal paths with effectful operations keyed to replayed source IDs."""

    def __init__(self, scope, appends):
        self.scope = scope
        self.appends = appends
        self.features = set()
        self.declarations = {}
        self.body = []
        self.calls = set()

    def _id(self):
        return f"%v{len(self.body)}"

    def _op(self, node, kind, *values, result="i64"):
        symbol = f"@py_{kind}_{node.op_id}"
        args = ", ".join(["i64"] * len(values))
        signature = f"({args}) -> {result}"
        self.declarations[symbol] = signature
        target = self._id()
        prefix = "" if result == "()" else f"{target} = "
        self.body.append(
            f"{prefix}func.call {symbol}({', '.join(values)}) : {signature}"
        )
        return target

    def _truth(self, node):
        if isinstance(node, ast.BoolOp):
            return self._short(node, test=True)
        return self._op(node, "truth", self.expr(node), result="i1")

    def _choose(self, cond, yes, no, kind="i64"):
        self.features.add("branches")
        result = self._id()
        self.body.append(f"{result} = scf.if {cond} -> ({kind}) {{")
        self.body.append(f"scf.yield {yes()} : {kind}")
        self.body.append("} else {")
        self.body.append(f"scf.yield {no()} : {kind}")
        self.body.append("}")
        return result

    def _short(self, node, pos=0, *, test=False):
        """In test position yield the predicate, in value position the operand."""
        arg = node.values[pos]
        if pos + 1 == len(node.values):
            return self._truth(arg) if test else self.expr(arg)
        value = self._truth(arg) if test else self.expr(arg)
        cond = value if test else self._op(arg, "truth", value, result="i1")

        def advance():
            return self._short(node, pos + 1, test=test)

        def stop():
            return value

        yes, no = (advance, stop) if isinstance(node.op, ast.And) else (stop, advance)
        return self._choose(cond, yes, no, "i1" if test else "i64")

    def _call(self, node):
        if any(k.arg is None for k in node.keywords):
            raise Unsupported(node)
        func = self.expr(node.func)
        args = [self.expr(arg) for arg in node.args]
        args.extend(self.expr(k.value) for k in node.keywords)
        if node in self.appends:
            self.features.add("collections")
            return self._op(node, "list_append", func, *args)
        self.features.add("calls")
        self.calls.add(node.op_id)
        return self._op(node, "invoke", func, *args)

    def expr(self, node):
        # pylint: disable=too-many-return-statements,too-many-branches
        op = self._op
        match node:
            case ast.Constant() | ast.Name():
                return op(
                    node, "constant" if isinstance(node, ast.Constant) else "load"
                )
            case ast.BinOp() | ast.UnaryOp():
                args = (
                    (node.left, node.right)
                    if isinstance(node, ast.BinOp)
                    else (node.operand,)
                )
                return op(node, type(node.op).__name__, *map(self.expr, args))
            case ast.Compare(ops=[operator], comparators=[right]):
                return op(
                    node,
                    type(operator).__name__,
                    self.expr(node.left),
                    self.expr(right),
                )
            case ast.Attribute():
                return op(node, "attribute", self.expr(node.value))
            case ast.Subscript():
                return op(node, "getitem", self.expr(node.value), self.expr(node.slice))
            case ast.Slice():
                return op(node, "slice", *map(self.expr, ast.iter_child_nodes(node)))
            case ast.Call():
                return self._call(node)
            case ast.Tuple() | ast.List() | ast.Set():
                self.features.add("collections")
                return op(node, type(node).__name__, *map(self.expr, node.elts))
            case ast.Dict() if None not in node.keys:
                self.features.add("collections")
                pairs = zip(node.keys, node.values)
                return op(node, "Dict", *(self.expr(n) for pair in pairs for n in pair))
            case ast.BoolOp():
                return self._short(node)
            case ast.IfExp():
                return self._choose(
                    self._truth(node.test),
                    lambda: self.expr(node.body),
                    lambda: self.expr(node.orelse),
                )
            case _:
                raise Unsupported(node)

    def _store(self, target, value):
        match target:
            case ast.Name():
                self._op(target, "store", value, result="()")
            case ast.Tuple() | ast.List() if not any(
                isinstance(e, ast.Starred) for e in target.elts
            ):
                unpacked = self._op(target, "unpack", value)
                for i, part in enumerate(target.elts):
                    self._store(part, self._op(target, f"part{i}", unpacked))
            case ast.Subscript():
                self.features.add("collections")
                self._op(
                    target,
                    "setitem",
                    self.expr(target.value),
                    self.expr(target.slice),
                    value,
                    result="()",
                )
            case ast.Attribute():
                self._op(target, "setattr", self.expr(target.value), value, result="()")
            case _:
                raise Unsupported(target)

    def _augment(self, stmt):
        target = stmt.target
        match target:
            case ast.Name():
                read, write, address = "load", "store", []
            case ast.Attribute():
                read, write, address = "attribute", "setattr", [self.expr(target.value)]
            case ast.Subscript():
                self.features.add("collections")
                read, write = "getitem", "setitem"
                address = [self.expr(target.value), self.expr(target.slice)]
            case _:
                raise Unsupported(target)
        old = self._op(target, read, *address)
        value = self._op(
            stmt, f"inplace_{type(stmt.op).__name__}", old, self.expr(stmt.value)
        )
        self._op(target, write, *address, value, result="()")

    def _flag(self, value):
        flag = self._id()
        self.body.append(f"{flag} = arith.constant {value}")
        return flag

    def _guard(self, stmt, rest):
        """Propagate normal completion across both arms without cloning the tail."""

        def execute(body):
            return self._suite(body) or self._flag("true")

        normal = self._choose(
            self._truth(stmt.test),
            lambda: execute(stmt.body),
            lambda: execute(stmt.orelse),
            "i1",
        )
        if not rest:
            return normal
        return self._choose(normal, lambda: execute(rest), lambda: normal, "i1")

    def _suite(self, statements):
        for pos, stmt in enumerate(statements):
            match stmt:
                case ast.For() | ast.While():
                    self.features.add("nesting")
                    self.loop(stmt)
                case ast.Continue() if pos == len(statements) - 1:
                    self.features.add("branches")
                    return self._flag("false")
                case ast.If() if any(
                    isinstance(n, ast.Continue) for n in ast.walk(stmt)
                ):
                    return self._guard(stmt, statements[pos + 1 :])
                case ast.If():
                    self.features.add("branches")
                    self.body.append(f"scf.if {self._truth(stmt.test)} {{")
                    self._suite(stmt.body)
                    self.body.append("} else {")
                    self._suite(stmt.orelse)
                    self.body.append("}")
                case ast.Assign():
                    value = self.expr(stmt.value)
                    for target in stmt.targets:
                        self._store(target, value)
                case ast.AugAssign():
                    self._augment(stmt)
                case ast.Expr():
                    self.expr(stmt.value)
                case ast.Pass():
                    continue
                case _:
                    raise Unsupported(stmt)
        return None

    def _counted(self, loop):
        args = [self.expr(arg) for arg in loop.iter.args]
        count = self._op(loop.iter, "trip_count", *args, result="index")
        low = self._id()
        self.body.append(f"{low} = arith.constant 0 : index")
        step = self._id()
        self.body.append(f"{step} = arith.constant 1 : index")
        iv = self._id()
        self.body.append(f"scf.for {iv} = {low} to {count} step {step} {{")
        index = self._id()
        self.body.append(f"{index} = arith.index_cast {iv} : index to i64")
        self._store(loop.target, self._op(loop, "range_value", index, *args))
        self._suite(loop.body)

    def _iterator(self, loop):
        self.features.add("iteration")
        iterator = self._op(loop, "iter", self.expr(loop.iter))
        self.body.append("scf.while : () -> (i64) {")
        pair = self._op(loop, "next", iterator)
        more = self._op(loop, "has_item", pair, result="i1")
        self.body.extend([f"scf.condition({more}) {pair} : i64", "} do {"])
        item = self._id()
        self.body.append(f"^bb0({item}: i64):")
        self._store(loop.target, self._op(loop, "item", item))
        self._suite(loop.body)
        self.body.append("scf.yield")

    def loop(self, loop):
        if isinstance(loop, ast.While):
            self.features.add("iteration")
            self.body.append("scf.while : () -> () {")
            self.body.append(f"scf.condition({self._truth(loop.test)})")
            self.body.append("} do {")
            self._suite(loop.body)
            self.body.append("scf.yield")
        else:
            try:
                _domain(self.scope, self.scope.iterations()[loop])
            except ValueError:
                self._iterator(loop)
            else:
                self._counted(loop)
        self.body.append("}")
        if self._suite(loop.orelse):
            raise Unsupported(loop)

    def ir(self, name):
        declarations = [
            f"func.func private {symbol}{signature}"
            for symbol, signature in self.declarations.items()
        ]
        return "\n".join(
            [*declarations, f"func.func @{name}() {{", *self.body, "func.return", "}"]
        )
