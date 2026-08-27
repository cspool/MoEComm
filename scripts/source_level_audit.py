#!/usr/bin/env python3
"""Audit that DySHARP mechanisms are on native simulator source paths."""

import argparse
import json
import os


def contains(root, relative, needle):
    path = os.path.join(root, relative)
    return os.path.isfile(path) and needle in open(path, "r").read()


def load(root, relative):
    return json.load(open(os.path.join(root, relative), "r"))


def audit(root):
    accel_trace = load(root, "results/accelsim_full/dysharp_trace/summary.json")
    booksim = load(root, "results/upstream_build/summary.json")
    native = load(root, "results/native_paper/summary.json")
    main = load(root, "results/paper/main_results.json")
    requirements = {
        "trace_parser_fields": contains(
            root,
            "third_party/accel-sim-framework/gpu-simulator/trace-parser/trace_parser.cc",
            'opcode.find("DYMULTIMEM.")',
        ),
        "hopper_opcode": contains(
            root,
            "third_party/accel-sim-framework/gpu-simulator/ISA_Def/hopper_opcode.h",
            '"DYMULTIMEM"',
        ),
        "warp_metadata": contains(
            root,
            "third_party/accel-sim-framework/gpu-simulator/gpgpu-sim/src/abstract_hardware_model.h",
            "set_dysharp_metadata",
        ),
        "native_lsu_hook": contains(
            root,
            "third_party/accel-sim-framework/gpu-simulator/gpgpu-sim/src/gpgpu-sim/shader.cc",
            "dysharp_accelsim_issue",
        ),
        "multimemq_al_tracker_scheduler": all(contains(
            root,
            "third_party/accel-sim-framework/gpu-simulator/dysharp/dysharp_tracker.hpp",
            name,
        ) for name in ("MultimemQueue", "AlgebraicLayoutManager",
                       "TokenTracker", "PersistentTaskScheduler")),
        "booksim_native_flit": contains(
            root, "third_party/booksim2/src/flit.hpp", "dysharp_targets"
        ),
        "booksim_native_traffic": all(contains(
            root, "third_party/booksim2/src/trafficmanager.cpp", name
        ) for name in ("EnqueueDySharpPacket", "RunDySharpPackets",
                       "_dysharp_reduction_completions")),
        "accelsim_links_booksim_source": contains(
            root,
            "third_party/accel-sim-framework/gpu-simulator/CMakeLists.txt",
            "booksim2/src/dysharp_switch.cpp",
        ),
        "native_accelsim_trace_pass": (
            accel_trace["status"] == "PASS" and
            accel_trace["lsu_runtime_hook"] == "PASS"
        ),
        "native_booksim_flow_pass": (
            booksim["booksim2_native_dysharp_packet_flow"] == "PASS"
        ),
        "native_paper_backend_pass": (
            native["status"] == "PASS" and native["main_rows"] == 99 and
            native["main64_rows"] == 99 and native["timeline_rows"] == 576
        ),
        "exported_results_are_native": all(
            row.get("source_level_backend") is True and
            row.get("native_mechanism_ok") is True for row in main
        ),
    }
    return {
        "marker": "SOURCE_LEVEL_DYSHARP_AUDIT",
        "pass": all(requirements.values()),
        "requirements": requirements,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/SOURCE_LEVEL_AUDIT.json")
    args = parser.parse_args()
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    result = audit(root)
    output = args.output if os.path.isabs(args.output) else os.path.join(root, args.output)
    with open(output, "w") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if result["pass"] else 2)


if __name__ == "__main__":
    main()
