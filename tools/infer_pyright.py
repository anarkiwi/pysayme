"""Request computed name types from Pyright's Type Server Protocol."""

import ast
from contextlib import contextmanager
import os
import subprocess
from threading import Thread

import numpy as np
from tqdm import tqdm

# pylint: disable=import-error
from pylsp_jsonrpc.endpoint import Endpoint
from pylsp_jsonrpc.streams import JsonRpcStreamReader, JsonRpcStreamWriter


@contextmanager
def server(root):
    """Keep one analysis snapshot for the project."""
    with subprocess.Popen(
        ["pyright-typeserver", "--stdio"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        reader = JsonRpcStreamReader(proc.stdout)
        rpc = Endpoint(
            {
                key: lambda _: None
                for key in (
                    "window/logMessage",
                    "typeServer/snapshotChanged",
                    "textDocument/publishDiagnostics",
                )
            },
            JsonRpcStreamWriter(proc.stdin).write,
        )
        thread = Thread(target=reader.listen, args=(rpc.consume,), daemon=True)
        thread.start()
        try:
            rpc.request(
                "initialize",
                {
                    "processId": os.getpid(),
                    "rootUri": root.as_uri(),
                    "workspaceFolders": [{"uri": root.as_uri(), "name": "trial"}],
                    "capabilities": {"workspace": {"workspaceFolders": True}},
                },
            ).result(30)
            rpc.notify("initialized", {})
            yield rpc
        finally:
            proc.stdin.close()
            proc.terminate()
            thread.join(5)
            rpc.shutdown()


def _ranges(path, positions):
    text = path.read_text(encoding="utf8")
    lines = text.split("\n")
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Name) and (node.lineno, node.col_offset) in positions:
            line = lines[node.lineno - 1].encode()

            def point(col, lineno=node.lineno, raw=line):
                return {
                    "line": lineno - 1,
                    "character": len(raw[:col].decode().encode("utf-16-le")) // 2,
                }

            yield (node.lineno, node.col_offset), {
                "uri": path.as_uri(),
                "range": {
                    "start": point(node.col_offset),
                    "end": point(node.end_col_offset),
                },
            }


def _precision(scalar):
    """Resolve NumPy scalar aliases and specializations such as floating[_32Bit]."""
    alias = scalar.get("typeAliasInfo", {})
    if alias.get("moduleName") == "numpy" and alias["name"] in np.sctypeDict:
        return np.dtype(np.sctypeDict[alias["name"]]).name
    decl = scalar.get("declaration", {})
    if not decl.get("node", {}).get("uri", "").endswith("/numpy/__init__.pyi"):
        return None
    params = scalar.get("typeArgs", [])
    for code in np.typecodes["AllInteger"] + np.typecodes["AllFloat"] + "?":
        dtype = np.dtype(code)
        if decl["name"] == dtype.type.__name__:
            return dtype.name
        if params and decl["name"] == dtype.type.__base__.__name__:
            bits = dtype.itemsize * (4 if dtype.kind == "c" else 8)
            if params[0].get("declaration", {}).get("name") == f"_{bits}Bit":
                return dtype.name
    return None


def _array_kind(data):
    args = data.get("typeArgs", [])
    if args and args[-1].get("typeArgs"):
        scalar = args[-1]["typeArgs"][0]
        if "typeReferenceId" in scalar:
            aliases = data.get("typeAliasInfo", {}).get("typeArgs", [])
            scalar = next(
                (arg for arg in aliases if arg["id"] == scalar["typeReferenceId"]), {}
            )
        dtype = _precision(scalar)
        if dtype:
            return "array:" + dtype
    return "array"


# Type Server Protocol TypeKind.BuiltIn and TypeFlags.Instance
BUILTIN, INSTANCE = 0, 1 << 1


def _kind(data):
    if not data or data["kind"] == BUILTIN:
        return "unknown"
    if "subTypes" in data:
        parts = {_kind(t) for t in data["subTypes"]}
        return parts.pop() if len(parts) == 1 else "ambiguous"
    decl = data.get("declaration", {})
    uri = decl.get("node", {}).get("uri", "")
    name = decl.get("name")
    if data["flags"] & INSTANCE:
        if uri.endswith("/stdlib/builtins.pyi") and name in ("int", "float", "bool"):
            return name
        if uri.endswith("/numpy/__init__.pyi") and name == "ndarray":
            return _array_kind(data)
    return "other"


def open_documents(rpc, root, paths):
    for path in paths:
        rpc.notify(
            "textDocument/didOpen",
            {
                "textDocument": {
                    "uri": (root / path).as_uri(),
                    "text": (root / path).read_text(encoding="utf8"),
                    "version": 1,
                    "languageId": "python",
                }
            },
        )


def query(rpc, root, queries):
    result = {(path, *pos): "unknown" for path, locs in queries.items() for pos in locs}
    snapshot = rpc.request("typeServer/getSnapshot").result(30)
    for path, positions in tqdm(queries.items(), desc="Pyright", unit="file"):
        if positions:
            for pos, arg in _ranges(root / path, positions):
                data = rpc.request(
                    "typeServer/getComputedType", {"arg": arg, "snapshot": snapshot}
                ).result(60)
                result[path, *pos] = _kind(data)
    return result


def infer(root, queries):
    with server(root) as rpc:
        open_documents(rpc, root, (path for path in queries if queries[path]))
        return query(rpc, root, queries)
