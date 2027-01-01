"""Array work whose cost scales with image size or kernel area."""

import ast
import sys

from .passes import analysis
from .vecexpr import ARRAY, _own, _text

_REDUCTIONS = {"numpy.sum", "numpy.nansum", "numpy.count_nonzero", "cv2.sumElems"}


def _arg(call, position, name):
    if len(call.args) > position:
        return call.args[position]
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def _value(scope, node):
    """Follow local aliases to a unique earlier assignment."""
    while isinstance(node, ast.Name) and scope.single(node.id):
        values = scope.values.get(node.id)
        if not values or (values[0].end_lineno, values[0].end_col_offset) > (
            node.lineno,
            node.col_offset,
        ):
            break
        node = values[0]
    return node


@analysis
def _dimension(scope, node):
    node = _value(scope, node)
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value if 0 <= node.value <= sys.maxsize else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult)):
        a, b = _dimension(scope, node.left), _dimension(scope, node.right)
        if a is not None and b is not None:
            result = a + b if isinstance(node.op, ast.Add) else a * b
            return result if result <= sys.maxsize else None
    return None


def _footprint(scope, kernel):
    if not isinstance(kernel, ast.Call):
        return None
    op = scope.res(kernel.func)
    if op == "skimage.morphology.disk":
        radius = _dimension(scope, _arg(kernel, 0, "radius"))
        size = 2 * radius + 1 if radius is not None else None
        return "disk", size, size
    if op != "cv2.getStructuringElement":
        return None
    shape = scope.res(_value(scope, _arg(kernel, 0, "shape")))
    if shape not in {"cv2.MORPH_ELLIPSE", "cv2.MORPH_DIAMOND", "cv2.MORPH_CROSS"}:
        return None
    size = _value(scope, _arg(kernel, 1, "ksize"))
    width = height = None
    if isinstance(size, (ast.Tuple, ast.List)) and len(size.elts) == 2:
        width, height = (_dimension(scope, item) for item in size.elts)
    return shape.split("_")[-1].lower(), width, height


def morphology(scope, call, minimum, measured):
    """Work per pixel of a nonrectangular dilation or erosion."""
    footprint = _footprint(scope, _value(scope, _arg(call, 1, "kernel")))
    if not footprint:
        return None
    shape, width, height = footprint
    if width is None or height is None:
        if not measured:
            return None
        size, area = "variable-size", minimum
    else:
        area = width + height - 1 if shape == "cross" else width * height
        if min(width, height) <= 1 or area < minimum:
            return None
        size = f"{width}x{height}"
    return (
        area,
        f"{size} {shape} kernel, work per pixel can grow with the active footprint",
        "for large kernels combine exact horizontal runs row by row, preserving anchor and borders",
    )


@analysis
def _rectangles(scope, loop):
    """Array names with a rectangular write in this loop."""
    result = set()
    for node in _own(loop.body):
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            index = node.slice
            if (
                isinstance(index, ast.Tuple)
                and len(index.elts) >= 2
                and all(isinstance(i, ast.Slice) for i in index.elts[:2])
                and any(i.lower or i.upper for i in index.elts[:2])
                and isinstance(node.value, ast.Name)
            ):
                result.add(node.value.id)
        elif isinstance(node, ast.Call) and scope.res(node.func) == "cv2.rectangle":
            image = _arg(node, 0, "img")
            if isinstance(image, ast.Name):
                result.add(image.id)
    return result


def _summed(scope, call):
    full = scope.res(call.func)
    if full in _REDUCTIONS:
        return _arg(call, 0, "src" if full == "cv2.sumElems" else "a"), _arg(
            call, 1, "axis"
        )
    if isinstance(call.func, ast.Attribute) and call.func.attr == "sum":
        return call.func.value, _arg(call, 0, "axis")
    return None, None


def rescan(scope, call, loop, stored):
    """Full reductions over a fixed array or a candidate rectangle mask."""
    data, axis = _summed(scope, call)
    if data is None or (
        axis is not None and not (isinstance(axis, ast.Constant) and axis.value is None)
    ):
        return None
    rectangles = _rectangles(scope, loop)
    expr = _value(scope, data)
    if rectangles and any(
        isinstance(n, ast.Name) and n.id in rectangles
        for part in (data, expr)
        for n in ast.walk(part)
    ):
        return (
            f"full reduction of `{_text(data, 60)}` after a rectangular update",
            "for a fixed image, use a summed-area table and four lookups per rectangle",
        )
    if (
        isinstance(data, ast.Name)
        and data.id not in stored
        and data.id not in scope.effects(loop).item_writes
        and (scope.kind(data) == ARRAY or scope.res(call.func) in _REDUCTIONS)
    ):
        return (
            f"repeated full reduction of `{data.id}`",
            "if the array and arguments stay unchanged, compute the reduction once before the loop",
        )
    return None
