# Compiler experiments

The development lab separates source collection, representation choice and
MLIR pass experiments. It runs from the repository root. Install the optional
lab group and build the [MLIR image](../../tools/mlir/Dockerfile).

```sh
uv sync --group dev --group lab
docker build -t pysayme-mlir:19 tools/mlir
source .venv/bin/activate
python -m tools.lab extract tools/lab/corpus.toml
python -m tools.lab lower
python -m tools.lab --opt docker trial scalar canonicalize cse loop-invariant-code-motion
python -m tools.lab --opt docker trial affine affine-parallelize
```

The default executable is local `mlir-opt-19`. Give `--work DIR` before each
command to select a different experiment directory. Extraction creates
`build/lab/facts` once and refuses to overwrite it. Lowering replays that
snapshot and writes `train.json` and `holdout.json` with IR, per-loop exclusions,
expectations and whole-program regression verdicts. Trial runs only the training
split. The result includes observations keyed by IR symbol, a state digest
and elapsed nanoseconds including process startup.

## Inputs and replay

The [manifest](../../tools/lab/corpus.toml) reads Git trees without importing
the programs. Repository paths are relative to the manifest. Add another
snapshot using the following form with a full revision for reproducible runs.

```toml
[[snapshot]]
project = "example"
repo = "/path/to/repo"
revision = "HEAD"
paths = ["src/package"]
split = "holdout"
```

Plain snapshots accept Python and `.py.txt` files. A fixture snapshot reads
the `CASES` and `QUIET` dictionaries in the pinned advisor and vectorizer
tests using their literal strings. The original test suites retain responsibility
for executing rewrite equivalence tests. The duplicate corpus contributes
unlabeled programs. Its copy judgments say nothing about loop optimization.
Inline cases specify one loop and explicit structural objectives. Keep
families in one split. Extraction rejects duplicate IDs, cross-split projects
and identical sources across splits. It cannot detect all near-duplicates.

The Parquet files contain source, including private inputs. Keep them local.
Use DuckDB to inspect facts without running the analyzer. For example, run
the following query from the project root.

```sql
SELECT project, kind, count(*) AS loops
FROM 'build/lab/facts/loops.parquet'
JOIN 'build/lab/facts/programs.parquet' USING (program_id)
GROUP BY project, kind ORDER BY project, kind;
```

The [schemas](../../tools/lab/facts.py) use a program ID derived from the
project, revision, path and source plus a preorder operation ID. Scope and
block IDs identify control-flow edges and binding events. Operations preserve
AST fields, operand positions and coordinates even for unsupported loops.
Replay requires the same Python minor version and schema. It rebuilds analysis
queries from the stored tree. The whole-program regression checks separately
call the public scanners on stored source. Module-level loops are included.

## Contracts

The [pass registry](../../tools/lab/pipeline.py) limits each experiment to
passes valid for its representation. Passes run on functions within independent
modules. MLIR failures abort a trial. Costs include serialization and startup.

- Scalar experiments measure the number of nonconstant arithmetic operations
  inside the loop and in the whole function. Straight-line integer expressions
  assume ordinary arithmetic without overflow. Synthetic output stores preserve
  each assignment. A smaller count is evidence about a projection, never a
  Python rewrite proof.
- Affine experiments measure whether a loop becomes `affine.parallel` in the
  [memory-only model](analysis-coverage.md). These pipelines exclude dead
  code elimination because the projection omits data values. A serial result
  alone cannot establish a dependence.
