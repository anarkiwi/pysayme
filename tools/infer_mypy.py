"""Batch name inference with mypy's exported expression types."""

import os

import numpy as np
from tqdm import tqdm

# pylint: disable=import-error,no-name-in-module
from mypy.build import build
from mypy.find_sources import create_source_list
from mypy.nodes import TypeAlias, TypeInfo
from mypy.options import Options
from mypy.traverser import NameAndMemberCollector
from mypy.types import AnyType, Instance, LiteralType, UnionType, get_proper_type

# pylint: enable=import-error,no-name-in-module

SCALARS = {"builtins.int": "int", "builtins.bool": "bool", "builtins.float": "float"}


def _dtypes(module):
    """Resolve numeric aliases against the installed NumPy stubs."""
    mapping = {}
    if module is not None:
        for code in np.typecodes["AllInteger"] + np.typecodes["AllFloat"] + "?":
            dtype = np.dtype(code)
            symbol = module.names.get(dtype.type.__name__)
            if symbol is None:
                continue
            node = symbol.node
            if isinstance(node, TypeAlias):
                mapping[get_proper_type(node.target)] = dtype.name
            elif isinstance(node, TypeInfo):
                mapping[node.fullname] = dtype.name
    return mapping


def _kind(typ, dtypes):
    typ = get_proper_type(typ)
    if isinstance(typ, UnionType):
        kinds = {_kind(item, dtypes) for item in typ.items}
        return kinds.pop() if len(kinds) == 1 else "ambiguous"
    if isinstance(typ, LiteralType):
        typ = typ.fallback
    if not isinstance(typ, Instance):
        return "unknown" if typ is None or isinstance(typ, AnyType) else "other"
    if typ.type.fullname != "numpy.ndarray":
        return SCALARS.get(typ.type.fullname, "other")
    dtype = get_proper_type(typ.args[-1]) if typ.args else None
    if (
        isinstance(dtype, Instance)
        and dtype.type.fullname == "numpy.dtype"
        and dtype.args
    ):
        scalar = get_proper_type(dtype.args[0])
        if isinstance(scalar, Instance):
            name = dtypes.get(scalar) or dtypes.get(scalar.type.fullname)
            if name:
                return "array:" + name
    return "array"


def infer(root, queries):
    """Map requested (file, line, UTF-8 byte column) positions to inferred kinds."""
    options = Options()
    options.export_types = options.preserve_asts = options.check_untyped_defs = True
    options.native_parser = False  # Match CPython AST byte offsets.
    options.cache_dir = os.devnull
    options.incremental = False
    options.follow_imports = "skip"
    options.per_module_options["numpy.*"] = {"follow_imports": "normal"}
    sources = create_source_list([str(root / path) for path in queries], options)
    result = build(sources, options)
    dtypes = _dtypes(result.files.get("numpy"))
    facts = {(path, *pos): "unknown" for path, locs in queries.items() for pos in locs}
    for path, source in tqdm(
        zip(queries, sources, strict=True), total=len(queries), desc="mypy", unit="file"
    ):
        positions = queries[path]
        if not positions:
            continue
        collector = NameAndMemberCollector()
        result.files[source.module].accept(collector)
        for node in collector.name_exprs:
            if (node.line, node.column) in positions:
                facts[path, node.line, node.column] = _kind(
                    result.types.get(node), dtypes
                )
    return facts
