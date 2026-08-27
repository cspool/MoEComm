#!/usr/bin/env python3
"""Requirement-by-requirement audit for the MoEComm objective."""

import argparse
import glob
import json
import os
import xml.etree.ElementTree as ET


METHODS = {
    "DeepEP", "NVLS", "FasterMoE", "Tutel", "CCFuser", "COMET",
    "DualPipe", "DySHARP-Basic", "DySHARP-COMET", "Fusion-Only",
    "DySHARP",
}


def read_json(path):
    with open(path, "r") as handle:
        return json.load(handle)


def audit(project_dir):
    results_dir = os.path.join(project_dir, "results")
    paper_dir = os.path.join(results_dir, "paper")
    validation = read_json(os.path.join(paper_dir, "validation.json"))
    main = read_json(os.path.join(paper_dir, "main_results.json"))
    gpu = read_json(os.path.join(paper_dir, "gpu.json"))
    logical64 = read_json(
        os.path.join(paper_dir, "logical64_L8_DySHARP.json")
    )
    upstream = read_json(
        os.path.join(results_dir, "upstream_build", "summary.json")
    )
    environment = read_json(os.path.join(results_dir, "environment.json"))
    full_accel = read_json(os.path.join(
        results_dir, "accelsim_full", "summary.json"
    ))
    accel_trace = read_json(os.path.join(
        results_dir, "accelsim_full", "trace_smoke", "summary.json"
    ))
    accel_dysharp_trace = read_json(os.path.join(
        results_dir, "accelsim_full", "dysharp_trace", "summary.json"
    ))
    native_paper = read_json(os.path.join(
        results_dir, "native_paper", "summary.json"
    ))
    source_audit = read_json(os.path.join(
        results_dir, "SOURCE_LEVEL_AUDIT.json"
    ))
    calibration = read_json(
        os.path.join(results_dir, "calibration_4090", "summary.json")
    )
    functional = [
        read_json(os.path.join(results_dir, "functional_4gpu.json")),
        read_json(os.path.join(results_dir, "functional_8gpu.json")),
    ]
    svg_paths = glob.glob(os.path.join(paper_dir, "figures", "*.svg"))
    for path in svg_paths:
        ET.parse(path)

    requirements = {
        "goal_document_completed": os.path.isfile(os.path.join(
            project_dir, "ISCA26_G5_MoE多卡优化模拟.md"
        )),
        "paper_numerical_gate_10_percent": (
            validation["pass"] and validation["check_count"] >= 229 and
            validation["maximum_relative_error"] <= 0.10
        ),
        "main_holdout_gate_10_percent": (
            validation["maximum_holdout_relative_error"] <= 0.10
        ),
        "all_baselines_and_ablations": (
            len(main) == 99 and set(item["method"] for item in main) == METHODS
        ),
        "all_large_results_marked_simulated": all(
            item["marker"] == "SIMULATED_MULTI_GPU" for item in main
        ) and logical64["marker"] == "SIMULATED_MULTI_GPU",
        "functional_4_and_8_gpu_correct": all(
            item["correct"] and item["max_abs_error"] <= 1.0e-12 and
            item["tracker"]["combine_ready_tokens"] == item["tokens"]
            for item in functional
        ),
        "logical_gpu_scale_4_to_64": (
            set(item["logical_gpus"] for item in gpu) == {4, 8, 16, 32, 64}
            and logical64["logical_gpus"] == 64 and
            logical64.get("source_level_backend") is True
        ),
        "open_source_forks_and_joint_bridge": (
            upstream["booksim2_extension_selftest"] == "PASS" and
            upstream["booksim2_full_build_and_smoke"] == "PASS" and
            upstream["booksim2_native_dysharp_packet_flow"] == "PASS" and
            upstream["accel_sim_extension_selftest"] == "PASS" and
            upstream["joint_accelsim_booksim2_bridge"] == "PASS" and
            upstream["accel_sim_full_build"] == "PASS"
        ),
        "environment_auto_configured": (
            environment["marker"] == "MOECOMM_AUTO_CONFIGURED_ENVIRONMENT" and
            environment["cuda_version"] == "12.8" and
            environment["cmake_version"] == "3.28.6"
        ),
        "full_accelsim_with_dysharp_built": (
            full_accel["status"] == "PASS" and
            full_accel["dysharp_object_present"] is True and
            full_accel["dysharp_symbols_in_binary"] is True and
            full_accel["python_module_import"] == "PASS" and
            os.path.isfile(full_accel["binary"])
        ),
        "full_accelsim_trace_execution": (
            accel_trace["status"] == "PASS" and
            accel_trace["completed_simulation_loop"] is True and
            accel_trace["gpu_tot_sim_cycle"] > 0 and
            accel_trace["gpu_tot_sim_insn"] > 0
        ),
        "dymultimem_through_native_accelsim_lsu": (
            accel_dysharp_trace["status"] == "PASS" and
            accel_dysharp_trace["trace_parser"] == "PASS" and
            accel_dysharp_trace["lsu_runtime_hook"] == "PASS" and
            accel_dysharp_trace["stats"][
                "DYSHARP_NATIVE_INSTRUCTIONS"] == 2
        ),
        "native_source_level_paper_experiments": (
            native_paper["status"] == "PASS" and
            native_paper["main_rows"] == 99 and
            native_paper["main64_rows"] == 99 and
            native_paper["sensitivity_rows"] == 120 and
            native_paper["timeline_rows"] == 576 and
            all(item.get("source_level_backend") is True and
                item.get("native_mechanism_ok") is True for item in main)
        ),
        "source_level_code_path_audit": source_audit["pass"] is True,
        "physical_4090_single_gpu_only": (
            calibration["physical_gpu_count"] == 2 and
            calibration["multi_gpu_claim"] is False and
            all(item["marker"] == "SINGLE_GPU_CALIBRATION_ONLY"
                for item in calibration["records"])
        ),
        "unified_timelines_exported": all(
            item["timeline"] and
            item.get("timeline_backend") ==
                "native C++ persistent-task scheduler"
            for item in main if item["method"] == "DySHARP"
        ) and os.path.isfile(os.path.join(
            paper_dir, "timeline_L8_DySHARP.csv"
        )),
        "machine_readable_metrics_and_figures": (
            os.path.isfile(os.path.join(paper_dir, "metrics.csv")) and
            os.path.isfile(os.path.join(paper_dir, "ablation_results.csv")) and
            len(svg_paths) >= 10
        ),
    }
    return {
        "marker": "MOECOMM_COMPLETION_AUDIT",
        "complete": all(requirements.values()),
        "requirements": requirements,
        "paper_checks": validation["check_count"],
        "maximum_error_percent": (
            validation["maximum_relative_error"] * 100.0
        ),
        "maximum_holdout_error_percent": (
            validation["maximum_holdout_relative_error"] * 100.0
        ),
        "main_result_rows": len(main),
        "svg_count": len(svg_paths),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output")
    args = parser.parse_args()
    project_dir = os.path.abspath(os.path.join(
        os.path.dirname(__file__), os.pardir
    ))
    report = audit(project_dir)
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        with open(args.output, "w") as handle:
            handle.write(encoded)
    print(encoded, end="")
    raise SystemExit(0 if report["complete"] else 2)


if __name__ == "__main__":
    main()
