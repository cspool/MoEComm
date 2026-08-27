#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd -P)"
ACCEL_DYSHARP="${PROJECT_DIR}/third_party/accel-sim-framework/gpu-simulator/dysharp"
BOOKSIM_SRC="${PROJECT_DIR}/third_party/booksim2/src"
OUTPUT_DIR="${PROJECT_DIR}/results/native_paper"
BINARY="${OUTPUT_DIR}/dysharp_paper_native"

mkdir -p "${OUTPUT_DIR}"
g++ -Wall -Wextra -O3 -std=c++17 \
  -I"${ACCEL_DYSHARP}" -I"${BOOKSIM_SRC}" \
  "${PROJECT_DIR}/bridge/dysharp_paper_native.cpp" \
  "${ACCEL_DYSHARP}/dysharp_tracker.cc" \
  "${BOOKSIM_SRC}/dysharp_switch.cpp" \
  -o "${BINARY}"

"${BINARY}" main > "${OUTPUT_DIR}/main.csv"
"${BINARY}" main 64 > "${OUTPUT_DIR}/main64.csv"
"${BINARY}" sensitivity > "${OUTPUT_DIR}/sensitivity.csv"
"${BINARY}" timeline > "${OUTPUT_DIR}/timeline.csv"

python3 - "${OUTPUT_DIR}" "${BINARY}" <<'PY'
import csv
import json
import os
import sys

output_dir, binary = sys.argv[1:]
main = list(csv.DictReader(open(os.path.join(output_dir, "main.csv"))))
main64 = list(csv.DictReader(open(os.path.join(output_dir, "main64.csv"))))
sensitivity = list(csv.DictReader(open(
    os.path.join(output_dir, "sensitivity.csv")
)))
timeline = list(csv.DictReader(open(os.path.join(output_dir, "timeline.csv"))))
if (len(main) != 99 or len(main64) != 99 or
        not all(row["mechanism_ok"] == "1" for row in main + main64)):
    raise SystemExit("native main sweep failed")
if len(sensitivity) != 120:
    raise SystemExit("native sensitivity sweep failed")
if len(timeline) != 576:
    raise SystemExit("native timeline sweep failed")
summary = {
    "marker": "NATIVE_PAPER_EXPERIMENTS",
    "status": "PASS",
    "binary": binary,
    "main_rows": len(main),
    "main64_rows": len(main64),
    "sensitivity_rows": len(sensitivity),
    "timeline_rows": len(timeline),
    "all_mechanism_checks": True,
    "backend": "C++ Accel-Sim DySHARP tracker + BookSim2 switch",
}
with open(os.path.join(output_dir, "summary.json"), "w") as handle:
    json.dump(summary, handle, indent=2, sort_keys=True)
    handle.write("\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY
