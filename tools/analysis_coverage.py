"""Measure loop analysis coverage and optionally cross-check affine accesses."""

import ast
from collections import Counter
import json
from pathlib import Path
import resource
from time import perf_counter

from affine_check import check, module
from affine_model import extract, index_coverage
from numerical_baseline import resolve, snapshot_parser, sources
from pysayme.process import maxrss_bytes
from pysayme import Config, advise, vectorize


class Audit:
    """Keep loop, access and call denominators separate."""

    def __init__(self):
        self.totals = Counter()
        self.forms = Counter()
        self.dependencies = Counter()
        self.blockers = {}
        self.models = {}
        self.rows = {}

    def blocked(self, reason, location):
        item = self.blockers.setdefault(reason, {"example": location, "count": 0})
        item["count"] += 1

    def scope(self, scope, path, qual, parallel):
        iterations = scope.iterations()
        if not iterations:
            return
        hints, sites = scope.scalar_hints(), scope.origins()
        self.totals["scalar hints"] += len(hints)
        self.totals["literal origins"] += len(sites)
        self.totals["name loads"] += sum(
            isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            for n in scope.nodes()
        )
        for loop, form in iterations.items():
            location = f"{path}:{loop.lineno}:{loop.col_offset} {qual}"
            self.forms[form.kind] += 1
            if form.kind == "range":
                matched, total = index_coverage(loop)
                self.totals["affine"] += matched
                self.totals["slices"] += total
            effects = scope.effects(loop)
            self.dependencies[effects.dependency] += 1
            calls = effects.containers
            self.totals["resolved calls"] += len(calls.appends) + len(calls.observers)
            self.totals["unresolved calls"] += len(calls.unresolved)
            if effects.unsupported:
                for reason in sorted(effects.unsupported):
                    self.blocked("graph / " + reason, location)
                continue
            self.totals["reachable"] += 1
            if effects.dependency == "unknown":
                for reason, present in (
                    ("call", calls.unresolved),
                    ("control", effects.control),
                    ("attribute", calls.other_attributes),
                    ("item read", effects.item_reads),
                    ("mutation", effects.mutations),
                ):
                    if present:
                        self.blocked("effects / " + reason, location)
            model, reason = extract(scope, loop)
            if model is None:
                self.blocked("affine / " + reason, location)
                continue
            key = f"loop{len(self.models)}"
            self.models[key] = model
            self.rows[key] = {
                "location": location,
                "effects": effects.dependency,
                "parallel": (qual, loop.lineno) in parallel,
                "native": model.native(),
                "accesses": len(model.accesses),
                "trips": model.trips,
            }

    def report(self, oracle=None, emit=None):
        if emit:
            emit.write_text(module(self.models), encoding="utf-8")
        if oracle:
            for key, value in check(self.models, oracle).items():
                self.rows[key]["mlir"] = value
        t = self.totals
        loops = self.forms.total()
        calls = t["resolved calls"]
        metrics = {
            "recognized iteration": [loops - self.forms["opaque"], loops],
            "explicit range bounds": [self.forms["range"], loops],
            "reachable CFG": [t["reachable"], loops],
            "scalar hints": [t["scalar hints"], t["name loads"]],
            "literal origins": [t["literal origins"], t["name loads"]],
            "resolved calls": [calls, calls + t["unresolved calls"]],
            "classified dependencies": [loops - self.dependencies["unknown"], loops],
            "affine subscripts": [t["affine"], t["slices"]],
            "affine models": [len(self.rows), loops],
        }
        if oracle:
            compared = [
                r
                for r in self.rows.values()
                if "unknown" not in (r["native"], r["mlir"])
            ]
            metrics["comparable"] = [len(compared), len(self.rows)]
            metrics["agreement"] = [
                sum(r["native"] == r["mlir"] for r in compared),
                len(compared),
            ]
        return {
            "metrics": metrics,
            "forms": self.forms,
            "dependencies": self.dependencies,
            "blockers": self.blockers,
            "cases": self.rows,
        }


def measure(repo, package, revision, oracle=None, emit=None):
    commit = resolve(repo, revision)
    cfg, audit = Config(), Audit()
    start = perf_counter()
    files = 0
    for path, text in sources(repo, package, commit):
        files += 1
        parallel = {
            (item.qualname, item.line)
            for item in advise.scan(text, path, cfg)
            if item.kind in ("PARALLEL", "CONCURRENT")
        }
        for qual, fn, scope in vectorize.scopes(ast.parse(text, path), cfg):
            if fn is not None:
                audit.scope(scope, path, qual, parallel)
    if not files:
        raise ValueError("snapshot contains no Python files for this package")
    elapsed = perf_counter() - start
    report = audit.report(oracle, emit)
    return {
        "package": package,
        "commit": commit,
        "files": files,
        "oracle": oracle,
        "analysis_seconds": elapsed,
        "comparison_seconds": perf_counter() - start - elapsed,
        "peak_kib": maxrss_bytes(resource.getrusage(resource.RUSAGE_SELF)) // 1024,
        **report,
    }


def _rate(pair):
    n, total = pair
    return 100 * n / total if total else None


def compare(report, previous):
    if any(report[k] != previous[k] for k in ("package", "commit")):
        raise ValueError("baseline must describe the same package and commit")
    return {
        key: current - old
        for key, pair in report["metrics"].items()
        if (current := _rate(pair)) is not None
        and (old := _rate(previous["metrics"].get(key, (0, 0)))) is not None
    }


def markdown(report):
    yield f"## Analysis coverage for `{report['package']}` at `{report['commit'][:12]}`"
    yield ""
    yield "| Measure | Count | Coverage | Change (pp) |"
    yield "|---|---:|---:|---:|"
    for name, pair in report["metrics"].items():
        rate = _rate(pair)
        delta = report.get("change_pp", {}).get(name)
        pct = "—" if rate is None else f"{rate:.2f}%"
        change = "—" if delta is None else f"{delta:+.2f}"
        yield f"| {name} | {pair[0]}/{pair[1]} | {pct} | {change} |"
    yield ""
    yield "Dependency classes include " + ", ".join(
        f"{n} {name}" for name, n in sorted(report["dependencies"].items())
    )
    yield ""
    yield "### Blockers by affected loops (overlapping)"
    yield ""
    for name, info in sorted(
        report["blockers"].items(), key=lambda item: (-item[1]["count"], item[0])
    ):
        yield f"- {info['count']} {name} at `{info['example']}`"
    yield ""
    yield "### Memory checks"
    yield ""
    if not report["cases"]:
        yield "No eligible loops."
    for row in report["cases"].values():
        result = row.get("mlir", "off")
        review = result != "off" and (
            row["native"] != result
            or (
                (row["parallel"] or row["effects"] == "independent")
                and result == "dependent"
            )
        )
        label = "**Review** " if review else ""
        yield (
            f"- {label}`{row['location']}` Python {row['native']}, MLIR {result}, "
            f"scope effects {row['effects']}, parallel advice {row['parallel']}"
        )


def main():
    parser = snapshot_parser(__doc__)
    parser.add_argument("--oracle", help="path to executable or 'docker'")
    parser.add_argument("--emit", type=Path, help="save the generated MLIR module")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    report = measure(args.repo, args.package, args.revision, args.oracle, args.emit)
    if args.baseline:
        report["change_pp"] = compare(
            report, json.loads(args.baseline.read_text(encoding="utf-8"))
        )
    if args.markdown:
        args.markdown.write_text("\n".join(markdown(report)) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
