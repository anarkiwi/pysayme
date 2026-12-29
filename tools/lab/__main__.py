"""Extract a reusable corpus and evaluate MLIR pipelines."""

import argparse
import json
from pathlib import Path

from . import (
    audit,
    ceiling,
    cohort,
    design,
    experiment,
    guarded,
    pipeline,
    projections,
    store,
)


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("build/lab"))
    parser.add_argument(
        "--opt", default="mlir-opt-19", help="MLIR 19 executable or docker"
    )
    actions = parser.add_subparsers(dest="command", required=True)
    actions.add_parser("extract").add_argument("manifest", type=Path)
    lower = actions.add_parser("lower")
    lower.add_argument(
        "--disable", action="append", choices=sorted(projections.EXTENSIONS), default=[]
    )
    lower.add_argument("--output", type=Path)
    guards = actions.add_parser("guards")
    guards.add_argument("--baseline", type=Path)
    guards.add_argument("--number", type=int, default=0)
    actions.add_parser("cohort").add_argument("--baseline", required=True, type=Path)
    actions.add_parser("verify").add_argument("--baseline", required=True, type=Path)
    actions.add_parser("usefulness")
    for action in ("audit", "diagnose", "ceiling", "design"):
        command = actions.add_parser(action)
        command.add_argument("--project", action="append", default=[])
        if action == "design":
            command.add_argument("--emit", action="store_true")
        if action in ("ceiling", "design"):
            command.add_argument("--verify-ir", action="store_true")
    represent = actions.add_parser("represent")
    represent.add_argument("--project", action="append", default=[])
    represent.add_argument("--emit", action="store_true")
    actions.add_parser("recommend").add_argument("--costs", type=Path)
    trial = actions.add_parser("trial")
    trial.add_argument("task", choices=projections.KINDS)
    trial.add_argument("passes", nargs="*")
    actions.add_parser("explore").add_argument("--depth", type=int, default=3)
    actions.add_parser("minimize").add_argument("--costs", type=Path)
    actions.add_parser("validate")
    actions.add_parser("report")
    return parser.parse_args()


def _lower(args, directory):
    output = args.output or args.work
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in ("train", "holdout"):
        data = projections.project(
            directory, split, projections.EXTENSIONS.difference(args.disable)
        )
        (output / f"{split}.json").write_text(
            json.dumps(data, sort_keys=True), encoding="utf-8"
        )
        summary[split] = {k: len(data[k]) for k in ("cases", "checks", "rejected")}
    return summary


def _compare(args):
    baseline = (
        json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
    )
    if args.command == "guards":
        return guarded.run(args.work, baseline, args.number)
    comparison = cohort.compare(baseline, experiment.read(args.work, "representation"))
    experiment.save(args.work, "cohort", comparison)
    return comparison["counts"]


def _coverage(args):
    if args.command == "usefulness":
        from . import usefulness  # pylint: disable=import-outside-toplevel

        return usefulness.run(args.work, args.opt)
    if args.command == "design":
        return design.run(
            args.work, args.project, args.opt if args.verify_ir else None, args.emit
        )
    if args.command == "ceiling":
        return ceiling.run(
            args.work, args.project, args.opt if args.verify_ir else None
        )
    run = audit.run if args.command == "audit" else experiment.diagnose
    return run(args.work, args.project)


def main():
    args = _arguments()
    directory = args.work / "facts"
    if args.command == "extract":
        summary = store.extract(args.manifest, directory)
    elif args.command == "lower":
        summary = _lower(args, directory)
    elif args.command == "represent":
        from . import representation  # pylint: disable=import-outside-toplevel

        summary = representation.run(args.work, args.project, args.emit)
    elif args.command in ("cohort", "guards"):
        summary = _compare(args)
    elif args.command == "verify":
        summary = experiment.verify(args.work, args.baseline)
    elif args.command == "explore":
        summary = experiment.explore(args.work, args.depth, args.opt)
    elif args.command in ("audit", "diagnose", "ceiling", "design", "usefulness"):
        summary = _coverage(args)
    elif args.command in ("minimize", "recommend"):
        costs = json.loads(args.costs.read_text(encoding="utf-8")) if args.costs else {}
        summary = getattr(experiment, args.command)(args.work, costs)
    elif args.command == "validate":
        summary = experiment.validate(args.work, args.opt)
    elif args.command == "report":
        summary = experiment.report(args.work)
    else:
        data = json.loads((args.work / "train.json").read_text(encoding="utf-8"))
        functions = pipeline.initial(data, args.task)
        outputs, ns = pipeline.run(args.task, functions, args.passes, args.opt)
        summary = {
            "pipeline": args.passes,
            "elapsed_ns": ns,
            "state": pipeline.digest(outputs),
            "observed": pipeline.observe(args.task, outputs),
        }
    print(json.dumps(summary, sort_keys=True, indent=2))
    if summary.get("failures"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
