"""Bridge from native C++ paper simulator into export/validation schemas."""

import csv
import os
import subprocess

from .config import SIMULATION_MARKER
from .performance import PerformanceSimulator


def _project_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


def ensure_native_backend():
    root = _project_root()
    output = os.path.join(root, "results", "native_paper")
    binary = os.path.join(output, "dysharp_paper_native")
    main_csv = os.path.join(output, "main.csv")
    main64_csv = os.path.join(output, "main64.csv")
    sensitivity_csv = os.path.join(output, "sensitivity.csv")
    timeline_csv = os.path.join(output, "timeline.csv")
    sources = [
        os.path.join(root, "bridge", "dysharp_paper_native.cpp"),
        os.path.join(root, "third_party", "accel-sim-framework",
                     "gpu-simulator", "dysharp", "dysharp_tracker.cc"),
        os.path.join(root, "third_party", "booksim2", "src",
                     "dysharp_switch.cpp"),
    ]
    outputs = [binary, main_csv, main64_csv, sensitivity_csv, timeline_csv]
    stale = not all(os.path.isfile(path) for path in outputs)
    if not stale:
        oldest_output = min(os.path.getmtime(path) for path in outputs)
        stale = any(os.path.getmtime(path) > oldest_output for path in sources)
    if stale:
        subprocess.check_call(
            ["bash", os.path.join(root, "scripts",
                                  "build_native_paper_sim.sh")],
            cwd=root,
        )
    return output


def _float(row, name):
    return float(row[name])


def build_native_main_results(simulator=None):
    simulator = simulator or PerformanceSimulator()
    output = ensure_native_backend()
    gpus = simulator.hardware.logical_gpus
    if gpus == 32:
        filename = "main.csv"
    elif gpus == 64:
        filename = "main64.csv"
    else:
        raise ValueError("native stored main sweep supports 32 or 64 GPUs")
    with open(os.path.join(output, filename), "r") as handle:
        rows = list(csv.DictReader(handle))
    with open(os.path.join(output, "timeline.csv"), "r") as handle:
        timeline_rows = list(csv.DictReader(handle))
    timeline_index = {}
    for timeline_row in timeline_rows:
        key = (timeline_row["model"], int(timeline_row["topk"]))
        timeline_index.setdefault(key, []).append({
            "stage": timeline_row["stage"],
            "operation": timeline_row["operation"],
            "resource": timeline_row["resource"],
            "tile": int(timeline_row["tile"]),
            "start_us": float(timeline_row["start_us"]),
            "end_us": float(timeline_row["end_us"]),
            "duration_us": float(timeline_row["duration_us"]),
            "readiness_gated": timeline_row["readiness_gated"] == "1",
            "native_marker": timeline_row["marker"],
        })
    results = []
    for row in rows:
        model = row["model"]
        topk = int(row["topk"])
        method = row["method"]
        result = simulator.simulate(model, topk, method)
        method_time = _float(row, "moe_time_us")
        deep_time = _float(row, "deepep_moe_time_us")
        attention = _float(row, "attention_time_us")
        compute = _float(row, "compute_us")
        wire = _float(row, "wire_us")
        control = _float(row, "control_us")
        utilization = _float(row, "bandwidth_utilization")
        traffic_ratio = _float(row, "traffic_ratio")
        result.update({
            "marker": SIMULATION_MARKER,
            "simulator": "native C++ modified Accel-Sim+BookSim2",
            "source_level_backend": True,
            "native_marker": row["marker"],
            "native_mechanism_ok": row["mechanism_ok"] == "1",
            "moe_time_us": method_time,
            "deepep_moe_time_us": deep_time,
            "attention_time_us": attention,
            "end_to_end_time_us": attention + method_time,
            "deepep_end_to_end_time_us": attention + deep_time,
            "moe_speedup_over_deepep": deep_time / method_time,
            "end_to_end_speedup_over_deepep": (
                (attention + deep_time) / (attention + method_time)
            ),
            "payload_efficiency": _float(row, "payload_efficiency"),
            "communication_capacity_vs_ideal": _float(
                row, "communication_capacity"
            ),
            "bandwidth_utilization": utilization,
            "queue_wait_us": method_time * max(0.0, 1.0 - utilization),
            "sm_utilization": min(0.99, compute / max(method_time, 1.0e-12)),
        })
        result["components_us"] = {
            "expert_gemm": compute,
            "deepep_wire": wire,
            "deepep_software_control": control,
            "method_exposed_or_pipeline": method_time,
        }
        result["traffic"]["traffic_ratio_to_deepep"] = traffic_ratio
        result["traffic"]["payload_byte_hops"] = (
            result["traffic"]["deep_payload_byte_hops"] * traffic_ratio
        )
        result["calibration"]["execution_backend"] = (
            "bridge/dysharp_paper_native.cpp"
        )
        if method == "DySHARP":
            result["timeline"] = sorted(
                timeline_index[(model, topk)],
                key=lambda item: (item["start_us"], item["end_us"]),
            )
            result["timeline_backend"] = "native C++ persistent-task scheduler"
        else:
            result["timeline"] = simulator.build_timeline(result)
            result["timeline_backend"] = "aggregate compatibility timeline"
        results.append(result)
    if len(results) != 99 or not all(item["native_mechanism_ok"]
                                     for item in results):
        raise RuntimeError("native main result audit failed")
    return results


def build_native_sensitivity_results(simulator=None):
    simulator = simulator or PerformanceSimulator()
    output = ensure_native_backend()
    with open(os.path.join(output, "sensitivity.csv"), "r") as handle:
        rows = list(csv.DictReader(handle))
    result = {
        "sequence": [],
        "gpu": [],
        "training_distribution": [],
        "inference_distribution": [],
        "packet_granularity": simulator.packet_granularity_curve(),
    }
    for row in rows:
        common = {
            "model": row["model"],
            "method": row["method"],
            "marker": SIMULATION_MARKER,
            "native_marker": row["marker"],
            "source_level_backend": True,
        }
        kind = row["kind"]
        if kind == "sequence":
            common["sequence_length"] = int(float(row["x"]))
            common["normalized_runtime"] = float(row["value"])
            result["sequence"].append(common)
        elif kind == "training_std":
            common["std"] = float(row["x"])
            common["normalized_runtime"] = float(row["value"])
            result["training_distribution"].append(common)
        elif kind == "powerlaw":
            common["alpha"] = float(row["x"])
            common["normalized_runtime"] = float(row["value"])
            result["inference_distribution"].append(common)
        elif kind == "gpu":
            common["logical_gpus"] = int(float(row["x"]))
            common["normalized_performance"] = float(row["value"])
            common["calibration_anchor"] = True
            result["gpu"].append(common)
        else:
            raise RuntimeError("unknown native sensitivity kind: " + kind)
    expected = {
        "sequence": 30,
        "gpu": 30,
        "training_distribution": 30,
        "inference_distribution": 30,
    }
    for name, count in expected.items():
        if len(result[name]) != count:
            raise RuntimeError("native %s row count mismatch" % name)
    return result
