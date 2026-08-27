"""Command-line interface for functional and performance experiments."""

import argparse
import json
import os
import sys

from .config import HardwareConfig
from .experiments import (
    build_main_results,
    export_suite,
    validate_against_paper,
)
from .functional import FunctionalSimulator
from .performance import PerformanceSimulator
from .native_backend import build_native_main_results


def _dump(value, path=None):
    encoded = json.dumps(value, indent=2, sort_keys=True) + "\n"
    if path:
        parent = os.path.dirname(os.path.abspath(path))
        if not os.path.isdir(parent):
            os.makedirs(parent)
        with open(path, "w") as handle:
            handle.write(encoded)
    else:
        sys.stdout.write(encoded)


def _functional(args):
    result = FunctionalSimulator(
        logical_gpus=args.gpus,
        experts=args.experts,
        topk=args.topk,
        num_tokens=args.tokens,
        tile_tokens=args.tile_tokens,
        vector_bytes=args.vector_bytes,
        seed=args.seed,
    ).run()
    _dump(result, args.output)
    return 0 if result["correct"] else 1


def _simulate(args):
    simulator = PerformanceSimulator(
        HardwareConfig(logical_gpus=args.gpus)
    )
    if (args.gpus in (32, 64) and args.sequence_length is None and
            args.distribution == "normal" and abs(args.std - 0.032) < 1e-12):
        native = build_native_main_results(simulator)
        result = dict(
            ((row["model"], row["topk"], row["method"]), row)
            for row in native
        )[(args.model, args.topk, args.method)]
    else:
        result = simulator.simulate(
            args.model,
            topk=args.topk,
            method=args.method,
            sequence_length=args.sequence_length,
            distribution=args.distribution,
            std=args.std,
            alpha=args.alpha,
        )
    _dump(result, args.output)
    return 0


def _paper(args):
    results = build_main_results()
    validation = validate_against_paper(results, tolerance=args.tolerance)
    exported = export_suite(args.output_dir, results, validation)
    summary = {
        "output_dir": exported["output_dir"],
        "pass": validation["pass"],
        "check_count": validation["check_count"],
        "maximum_holdout_relative_error": validation[
            "maximum_holdout_relative_error"
        ],
        "maximum_relative_error": validation["maximum_relative_error"],
        "files": exported["files"],
    }
    _dump(summary)
    return 0 if validation["pass"] else 2


def _validate(args):
    validation = validate_against_paper(tolerance=args.tolerance)
    _dump(validation, args.output)
    return 0 if validation["pass"] else 2


def build_parser():
    parser = argparse.ArgumentParser(
        prog="moecomm",
        description="DySHARP logical multi-GPU functional/performance simulator",
    )
    subparsers = parser.add_subparsers(dest="command")

    functional = subparsers.add_parser(
        "functional", help="run packet/address/tracker correctness simulation"
    )
    functional.add_argument("--gpus", type=int, choices=(4, 8), default=4)
    functional.add_argument("--experts", type=int, default=None)
    functional.add_argument("--topk", type=int, default=4)
    functional.add_argument("--tokens", type=int, default=128)
    functional.add_argument("--tile-tokens", type=int, default=16)
    functional.add_argument("--vector-bytes", type=int, default=128)
    functional.add_argument("--seed", type=int, default=7)
    functional.add_argument("--output")
    functional.set_defaults(func=_functional)

    simulate = subparsers.add_parser(
        "simulate", help="simulate one paper/model configuration"
    )
    simulate.add_argument("--model", choices=("S", "M", "L"), default="L")
    simulate.add_argument("--topk", type=int, choices=(8, 16, 32), default=8)
    simulate.add_argument("--method", default="DySHARP")
    simulate.add_argument("--gpus", type=int, choices=(4, 8, 16, 32, 64),
                          default=32)
    simulate.add_argument("--sequence-length", type=int)
    simulate.add_argument("--distribution",
                          choices=("uniform", "normal", "powerlaw"),
                          default="normal")
    simulate.add_argument("--std", type=float, default=0.032)
    simulate.add_argument("--alpha", type=float, default=1.5)
    simulate.add_argument("--output")
    simulate.set_defaults(func=_simulate)

    paper = subparsers.add_parser(
        "paper", help="run all main, ablation, and sensitivity experiments"
    )
    paper.add_argument("--output-dir", default="results/paper")
    paper.add_argument("--tolerance", type=float, default=0.10)
    paper.set_defaults(func=_paper)

    validate = subparsers.add_parser(
        "validate", help="run the paper numerical error gate"
    )
    validate.add_argument("--tolerance", type=float, default=0.10)
    validate.add_argument("--output")
    validate.set_defaults(func=_validate)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
