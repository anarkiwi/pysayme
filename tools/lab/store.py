"""Immutable Parquet fact sets and DuckDB replay."""

from contextlib import ExitStack
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from tqdm import tqdm

from . import corpus, facts

SCHEMA = {
    "programs": (
        "program_id VARCHAR, project VARCHAR, revision VARCHAR, "
        "path VARCHAR, split VARCHAR, source VARCHAR"
    ),
    "expectations": "program_id VARCHAR, task VARCHAR, expected VARCHAR",
    **facts.SCHEMA,
}
VERSION = {"schema": 1, "python": list(sys.version_info[:2])}


def connect():
    import duckdb  # pylint: disable=import-outside-toplevel,import-error

    return duckdb.connect(config={"threads": 2})


def _write(manifest, writers):
    families, splits, keys = {}, {}, set()
    for program in tqdm(corpus.programs(manifest), unit="program", desc="extract"):
        key, split = program.key, program.split
        if key in keys or split not in {"train", "holdout"}:
            raise ValueError(f"duplicate program or invalid split at {program.path}")
        keys.add(key)
        digest = sha256(program.source.encode()).digest()
        if (
            families.setdefault(program.project, split) != split
            or splits.setdefault(digest, split) != split
        ):
            raise ValueError(f"train/holdout leakage at {program.path}")
        writers["programs"].writerow((key, *program[:5]))
        for task, expected in program.expected.items():
            writers["expectations"].writerow((key, task, json.dumps(expected)))
        for table, row in facts.rows(key, program.source):
            writers[table].writerow(row)
    if not keys:
        raise ValueError("empty corpus")


def extract(manifest, target):
    """Stream facts through typed CSV staging to avoid per-row SQL inserts."""
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as scratch, connect() as db:
        root = Path(scratch)
        result = root / "facts"
        result.mkdir()
        with ExitStack() as stack:
            writers = {
                table: csv.writer(
                    stack.enter_context(
                        (root / table).open("w", encoding="utf-8", newline="")
                    ),
                    lineterminator="\n",
                    quoting=csv.QUOTE_NOTNULL,
                )
                for table in SCHEMA
            }
            _write(manifest, writers)
        counts = {}
        for table, fields in tqdm(SCHEMA.items(), desc="parquet", unit="table"):
            db.execute(f'CREATE TABLE "{table}" ({fields})')
            if (root / table).stat().st_size:
                db.execute(
                    f"""COPY "{table}" FROM ? (FORMAT csv, AUTO_DETECT false,
                    HEADER false, ALLOW_QUOTED_NULLS false)""",
                    [str(root / table)],
                )
            counts[table] = db.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
            db.execute(
                f'COPY "{table}" TO ? (FORMAT parquet, COMPRESSION zstd)',
                [str(result / f"{table}.parquet")],
            )
            db.execute(f'DROP TABLE "{table}"')
        metadata = {**VERSION, "rows": counts}
        (result / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        result.rename(target)
    return counts


def replay(directory, split, *, snapshots=False):
    """Stream operations in program order from one scan of the large relation."""
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if any(meta[k] != value for k, value in VERSION.items()):
        raise ValueError("incompatible AST schema or Python version")
    with connect() as db:
        for table in ("programs", "expectations", "operations"):
            db.read_parquet(str(directory / f"{table}.parquet")).create_view(table)
        expected = {}
        for key, task, value in db.execute("SELECT * FROM expectations").fetchall():
            expected.setdefault(key, {})[task] = json.loads(value)
        order = "project,revision," if snapshots else ""
        inputs = db.execute(
            f"SELECT * FROM programs WHERE split=? ORDER BY {order}program_id", [split]
        ).fetchall()
        cursor = db.execute(
            f"""SELECT o.* FROM operations o JOIN programs USING(program_id)
                            WHERE split=? ORDER BY {order}o.program_id,o.op_id""",
            [split],
        )
        row = cursor.fetchone()
        for key, *fields in tqdm(inputs, desc=split, unit="program"):
            ops = []
            while row and row[0] == key:
                ops.append(row)
                row = cursor.fetchone()
            yield key, corpus.Program(*fields, expected.get(key, {})), facts.replay(ops)
