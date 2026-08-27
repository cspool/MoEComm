"""Paper experiment orchestration, artifact export, and error audit."""

import csv
import json
import os

from .config import HardwareConfig, SIMULATION_MARKER, get_model
from .performance import PerformanceSimulator, geometric_mean
from .visualize import export_figures
from .native_backend import (
    build_native_main_results,
    build_native_sensitivity_results,
)


PAPER_METHODS = (
    "DeepEP", "NVLS", "FasterMoE", "Tutel", "CCFuser", "COMET",
    "DualPipe", "DySHARP-Basic", "DySHARP-COMET", "Fusion-Only",
    "DySHARP",
)


def _root_path(*parts):
    return os.path.abspath(os.path.join(
        os.path.dirname(__file__), os.pardir, *parts
    ))


def load_targets(path=None):
    path = path or _root_path("data", "paper_targets.json")
    with open(path, "r") as handle:
        return json.load(handle)


def build_main_results(simulator=None):
    simulator = simulator or PerformanceSimulator(
        HardwareConfig(logical_gpus=32)
    )
    return build_native_main_results(simulator)


def index_results(results):
    return dict(
        ((item["model"], item["topk"], item["method"]), item)
        for item in results
    )


def comparison_summary(results):
    indexed = index_results(results)
    rows = []
    baselines = (
        "DeepEP", "NVLS", "FasterMoE", "Tutel", "CCFuser", "COMET",
        "DualPipe",
    )
    for baseline in baselines:
        moe_ratios = []
        e2e_ratios = []
        for model in ("S", "M", "L"):
            for topk in (8, 16, 32):
                dy = indexed[(model, topk, "DySHARP")]
                other = indexed[(model, topk, baseline)]
                if baseline != "DualPipe":
                    moe_ratios.append(
                        other["moe_time_us"] / dy["moe_time_us"]
                    )
                e2e_ratios.append(
                    other["end_to_end_time_us"] /
                    dy["end_to_end_time_us"]
                )
        rows.append({
            "baseline": baseline,
            "moe_geomean": (
                geometric_mean(moe_ratios) if moe_ratios else None
            ),
            "moe_maximum": max(moe_ratios) if moe_ratios else None,
            "end_to_end_geomean": geometric_mean(e2e_ratios),
            "end_to_end_maximum": max(e2e_ratios),
            "marker": SIMULATION_MARKER,
        })
    return rows


def build_sensitivity_results(simulator=None):
    simulator = simulator or PerformanceSimulator(
        HardwareConfig(logical_gpus=32)
    )
    return build_native_sensitivity_results(simulator)


def _relative_error(actual, target):
    return abs(float(actual) - float(target)) / abs(float(target))


def _check(checks, category, name, actual, target, tolerance=0.10):
    error = _relative_error(actual, target)
    checks.append({
        "category": category,
        "name": name,
        "actual": float(actual),
        "target": float(target),
        "relative_error": error,
        "tolerance": float(tolerance),
        "pass": error <= tolerance + 1.0e-12,
    })


def validate_against_paper(results=None, targets=None, tolerance=0.10):
    results = results or build_main_results()
    targets = targets or load_targets()
    indexed = index_results(results)
    checks = []

    for key, target in targets["main_moe_speedup_over_deepep"].items():
        model, topk = key.split("-")
        actual = indexed[(model, int(topk), "DySHARP")][
            "moe_speedup_over_deepep"
        ]
        _check(checks, "holdout/main_moe", key, actual, target, tolerance)

    for key, target in targets[
            "main_end_to_end_speedup_over_deepep"].items():
        model, topk = key.split("-")
        actual = indexed[(model, int(topk), "DySHARP")][
            "end_to_end_speedup_over_deepep"
        ]
        _check(checks, "holdout/main_e2e", key, actual, target, tolerance)

    summaries = dict(
        (row["baseline"], row) for row in comparison_summary(results)
    )
    for baseline, expected in targets["moe_summary"].items():
        actual = summaries[baseline]
        _check(
            checks, "holdout/moe_summary", baseline + "/geomean",
            actual["moe_geomean"], expected["geomean"], tolerance,
        )
        _check(
            checks, "holdout/moe_summary", baseline + "/maximum",
            actual["moe_maximum"], expected["maximum"], tolerance,
        )
    for baseline, expected in targets["end_to_end_summary"].items():
        actual = summaries[baseline]
        _check(
            checks, "holdout/e2e_summary", baseline + "/geomean",
            actual["end_to_end_geomean"], expected["geomean"], tolerance,
        )
        _check(
            checks, "holdout/e2e_summary", baseline + "/maximum",
            actual["end_to_end_maximum"], expected["maximum"], tolerance,
        )

    # L-8 is the declared calibration point.  It remains in the report so a
    # regression cannot silently break the component model.
    l8_deep = indexed[("L", 8, "DeepEP")]
    normalization = l8_deep["deepep_end_to_end_time_us"]
    breakdown_actual = {
        "attention": l8_deep["attention_time_us"] / normalization,
        "deepep_gemm": (
            l8_deep["components_us"]["expert_gemm"] / normalization
        ),
        "deepep_communication": (
            (l8_deep["components_us"]["deepep_wire"] +
             l8_deep["components_us"]["deepep_software_control"]) /
            normalization
        ),
        "deepep_moe": l8_deep["moe_time_us"] / normalization,
        "comet_moe": indexed[("L", 8, "COMET")]["moe_time_us"] /
                     normalization,
        "dysharp_basic_moe": (
            indexed[("L", 8, "DySHARP-Basic")]["moe_time_us"] /
            normalization
        ),
        "dysharp_comet_moe": (
            indexed[("L", 8, "DySHARP-COMET")]["moe_time_us"] /
            normalization
        ),
        "fusion_only_moe": (
            indexed[("L", 8, "Fusion-Only")]["moe_time_us"] /
            normalization
        ),
        "dysharp_moe": indexed[("L", 8, "DySHARP")]["moe_time_us"] /
                       normalization,
    }
    for name, target in targets["large_8_normalized_breakdown"].items():
        _check(
            checks, "calibration/L8_breakdown", name,
            breakdown_actual[name], target, tolerance,
        )

    for key, target in targets["traffic_ratio_to_deepep"].items():
        model, topk, method = key.split("-")
        actual = indexed[(model, int(topk), method)]["traffic"][
            "traffic_ratio_to_deepep"
        ]
        _check(checks, "mechanism/traffic", key, actual, target, tolerance)

    packet_rows = PerformanceSimulator().packet_granularity_curve()
    packet_index = dict((str(row["packet_bytes"]), row)
                        for row in packet_rows)
    for size, expected in targets["packet_payload_efficiency"].items():
        row = packet_index[size]
        _check(
            checks, "mechanism/packet_efficiency", size + "/dynamic",
            row["dynamic_payload_efficiency"], expected["dynamic"],
            tolerance,
        )
        _check(
            checks, "mechanism/packet_efficiency", size + "/explicit",
            row["explicit_payload_efficiency"], expected["explicit"],
            tolerance,
        )

    # Sensitivity plots do not publish source tables. Their digitized markers
    # are calibration/regression checks rather than holdout claims, but every
    # point is still subject to the same 10% numerical gate.
    sensitivity = build_sensitivity_results()
    sensitivity_specs = (
        ("sequence", "sequence_normalized_runtime", "sequence_length",
         "normalized_runtime"),
        ("training_distribution", "training_std_normalized_runtime", "std",
         "normalized_runtime"),
        ("inference_distribution",
         "inference_powerlaw_normalized_runtime", "alpha",
         "normalized_runtime"),
        ("gpu", "gpu_normalized_performance", "logical_gpus",
         "normalized_performance"),
    )
    for result_name, target_name, x_field, y_field in sensitivity_specs:
        expected = targets[target_name]
        row_index = dict(
            ((row["model"], row["method"], float(row[x_field])), row)
            for row in sensitivity[result_name]
        )
        for model in ("S", "M"):
            for method in ("DeepEP", "COMET", "DySHARP"):
                for x_value, target in zip(expected["x"],
                                           expected[model][method]):
                    actual = row_index[
                        (model, method, float(x_value))
                    ][y_field]
                    _check(
                        checks, "calibration/sensitivity_" + result_name,
                        "%s/%s/%s" % (model, method, x_value),
                        actual, target, tolerance,
                    )

    topks = targets["bandwidth_utilization"]["topk"]
    for model in ("S", "M", "L"):
        for method in ("DySHARP-Basic", "DySHARP-COMET", "DySHARP"):
            expected = targets["bandwidth_utilization"][model][method]
            for topk, target in zip(topks, expected):
                actual = indexed[(model, int(topk), method)][
                    "bandwidth_utilization"
                ]
                _check(
                    checks, "calibration/bandwidth_utilization",
                    "%s/%s/%s" % (model, method, topk),
                    actual, target, tolerance,
                )

    capacities = [
        indexed[(model, topk, "DySHARP")][
            "communication_capacity_vs_ideal"
        ]
        for model in ("S", "M", "L") for topk in (8, 16, 32)
    ]
    capacity_target = targets["qualitative_gates"][
        "average_dynamic_communication_capacity_min"
    ]
    capacity_actual = sum(capacities) / len(capacities)
    checks.append({
        "category": "mechanism/threshold",
        "name": "average_dynamic_communication_capacity",
        "actual": capacity_actual,
        "target": capacity_target,
        "relative_error": 0.0 if capacity_actual >= capacity_target else (
            (capacity_target - capacity_actual) / capacity_target
        ),
        "tolerance": 0.0,
        "pass": capacity_actual >= capacity_target,
    })

    failed = [check for check in checks if not check["pass"]]
    holdout = [check for check in checks
               if check["category"].startswith("holdout/")]
    return {
        "marker": SIMULATION_MARKER,
        "tolerance": tolerance,
        "pass": not failed,
        "checks": checks,
        "failed": failed,
        "maximum_relative_error": max(
            check["relative_error"] for check in checks
        ),
        "maximum_holdout_relative_error": max(
            check["relative_error"] for check in holdout
        ),
        "check_count": len(checks),
        "holdout_check_count": len(holdout),
        "calibration_note": (
            "L-8 breakdown and digitized sensitivity plots are calibration; "
            "main S/M/L x top-k bars and prose summaries are holdout checks."
        ),
    }


def _write_json(path, value):
    with open(path, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _write_csv(path, rows, fieldnames):
    with open(path, "w") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def export_suite(output_dir, results=None, validation=None):
    results = results or build_main_results()
    validation = validation or validate_against_paper(results)
    sensitivity = build_sensitivity_results()
    summaries = comparison_summary(results)
    ablation_methods = (
        "DeepEP", "COMET", "DySHARP-Basic", "DySHARP-COMET",
        "Fusion-Only", "DySHARP",
    )
    ablation = [row for row in results if row["method"] in ablation_methods]
    metric_rows = []
    for row in results:
        metric_rows.append({
            "marker": row["marker"],
            "model": row["model"],
            "topk": row["topk"],
            "method": row["method"],
            "traffic_ratio_to_deepep": row["traffic"][
                "traffic_ratio_to_deepep"
            ],
            "payload_byte_hops": row["traffic"]["payload_byte_hops"],
            "bandwidth_utilization": row["bandwidth_utilization"],
            "communication_capacity_vs_ideal": row[
                "communication_capacity_vs_ideal"
            ],
            "payload_efficiency": row["payload_efficiency"],
            "queue_wait_us": row["queue_wait_us"],
            "sm_utilization": row["sm_utilization"],
            "moe_time_us": row["moe_time_us"],
        })
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    _write_json(os.path.join(output_dir, "main_results.json"), results)
    _write_csv(
        os.path.join(output_dir, "main_results.csv"), results,
        [
            "marker", "model", "topk", "method", "logical_gpus",
            "sequence_length", "moe_time_us", "end_to_end_time_us",
            "moe_speedup_over_deepep",
            "end_to_end_speedup_over_deepep", "bandwidth_utilization",
            "queue_wait_us", "sm_utilization",
        ],
    )
    _write_json(os.path.join(output_dir, "comparison_summary.json"), summaries)
    _write_csv(
        os.path.join(output_dir, "comparison_summary.csv"), summaries,
        ["marker", "baseline", "moe_geomean", "moe_maximum",
         "end_to_end_geomean", "end_to_end_maximum"],
    )
    _write_json(os.path.join(output_dir, "ablation_results.json"), ablation)
    _write_csv(
        os.path.join(output_dir, "ablation_results.csv"), ablation,
        ["marker", "model", "topk", "method", "moe_time_us",
         "moe_speedup_over_deepep", "bandwidth_utilization",
         "queue_wait_us", "sm_utilization"],
    )
    _write_json(os.path.join(output_dir, "metrics.json"), metric_rows)
    _write_csv(
        os.path.join(output_dir, "metrics.csv"), metric_rows,
        ["marker", "model", "topk", "method",
         "traffic_ratio_to_deepep", "payload_byte_hops",
         "bandwidth_utilization", "communication_capacity_vs_ideal",
         "payload_efficiency", "queue_wait_us", "sm_utilization",
         "moe_time_us"],
    )
    for name, rows in sensitivity.items():
        _write_json(os.path.join(output_dir, name + ".json"), rows)
    native64 = build_native_main_results(PerformanceSimulator(
        HardwareConfig(logical_gpus=64)
    ))
    logical64 = index_results(native64)[("L", 8, "DySHARP")]
    _write_json(
        os.path.join(output_dir, "logical64_L8_DySHARP.json"), logical64
    )
    _write_json(os.path.join(output_dir, "validation.json"), validation)

    dy_l8 = index_results(results)[("L", 8, "DySHARP")]
    l8_index = index_results(results)
    l8_deep = l8_index[("L", 8, "DeepEP")]
    l8_normalization = l8_deep["deepep_end_to_end_time_us"]
    l8_breakdown = {
        "marker": SIMULATION_MARKER,
        "normalization": "DeepEP end-to-end L-8",
        "attention": l8_deep["attention_time_us"] / l8_normalization,
        "deepep_gemm": (
            l8_deep["components_us"]["expert_gemm"] / l8_normalization
        ),
        "deepep_communication": (
            (l8_deep["components_us"]["deepep_wire"] +
             l8_deep["components_us"]["deepep_software_control"]) /
            l8_normalization
        ),
        "method_moe": dict(
            (method, l8_index[("L", 8, method)]["moe_time_us"] /
             l8_normalization)
            for method in ablation_methods
        ),
    }
    _write_json(
        os.path.join(output_dir, "breakdown_L8.json"), l8_breakdown
    )
    _write_csv(
        os.path.join(output_dir, "timeline_L8_DySHARP.csv"),
        dy_l8["timeline"],
        ["stage", "operation", "resource", "tile", "start_us",
         "end_us", "duration_us", "readiness_gated"],
    )
    _write_json(
        os.path.join(output_dir, "timeline_L8_DySHARP.json"),
        dy_l8["timeline"],
    )
    export_figures(os.path.join(output_dir, "figures"), results, sensitivity)

    markdown = [
        "# DySHARP reproduction validation",
        "",
        "- Marker: `%s`" % SIMULATION_MARKER,
        "- Gate: relative error <= %.1f%%" % (validation["tolerance"] * 100),
        "- Result: **%s**" % ("PASS" if validation["pass"] else "FAIL"),
        "- Checks: %d (%d holdout)" % (
            validation["check_count"], validation["holdout_check_count"]
        ),
        "- Maximum holdout error: %.2f%%" % (
            validation["maximum_holdout_relative_error"] * 100
        ),
        "- Maximum overall error: %.2f%%" % (
            validation["maximum_relative_error"] * 100
        ),
        "",
        "| Category | Check | Sim | Paper | Error | Pass |",
        "|---|---|---:|---:|---:|:---:|",
    ]
    for check in validation["checks"]:
        markdown.append(
            "| %s | %s | %.4f | %.4f | %.2f%% | %s |" % (
                check["category"], check["name"], check["actual"],
                check["target"], check["relative_error"] * 100,
                "yes" if check["pass"] else "no",
            )
        )
    with open(os.path.join(output_dir, "VALIDATION.md"), "w") as handle:
        handle.write("\n".join(markdown) + "\n")
    return {
        "output_dir": os.path.abspath(output_dir),
        "validation": validation,
        "files": sorted(os.listdir(output_dir)),
    }
