#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd -P)"
ACCEL_DIR="${PROJECT_DIR}/third_party/accel-sim-framework"
GPU_SIM_DIR="${ACCEL_DIR}/gpu-simulator"
BUILD_DIR="${GPU_SIM_DIR}/build/full-release"
OUTPUT_DIR="${PROJECT_DIR}/results/accelsim_full"

source "${SCRIPT_DIR}/accelsim_env.sh"
export ACCELSIM_CONFIG=release

# setup_environment wires the pinned GPGPU-Sim model and its build variables.
set +u
source "${GPU_SIM_DIR}/setup_environment.sh" release
set -u

mkdir -p "${BUILD_DIR}" "${OUTPUT_DIR}"
cmake -S "${GPU_SIM_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DPYTHON_EXECUTABLE=/usr/bin/python3.9 \
  -DPython_EXECUTABLE=/usr/bin/python3.9 \
  -DPython3_EXECUTABLE=/usr/bin/python3.9 \
  -DCMAKE_INSTALL_PREFIX="${OUTPUT_DIR}/install"
cmake --build "${BUILD_DIR}" -j"$(nproc)"
cmake --install "${BUILD_DIR}"

ACCEL_BINARY="${GPU_SIM_DIR}/bin/release/accel-sim.out"
test -x "${ACCEL_BINARY}"
"${ACCEL_BINARY}" --help > "${OUTPUT_DIR}/accel_sim_help.log" 2>&1 || true
nm -C "${ACCEL_BINARY}" > "${OUTPUT_DIR}/accel_sim_symbols.txt"
rg -q 'dysharp::TokenTracker::RegisterDispatch' \
  "${OUTPUT_DIR}/accel_sim_symbols.txt"
PYTHONPATH="${BUILD_DIR}:${PYTHONPATH:-}" python3.9 -c \
  'import accel_sim; print(accel_sim.__file__)' \
  > "${OUTPUT_DIR}/python_module.log"

python3 - "${OUTPUT_DIR}" "${ACCEL_BINARY}" "${BUILD_DIR}" <<'PY'
import json
import os
import sys

output_dir, binary, build_dir = sys.argv[1:]
help_path = os.path.join(output_dir, "accel_sim_help.log")
with open(help_path, "r", errors="replace") as handle:
    startup = handle.read(2000)
summary = {
    "marker": "FULL_ACCEL_SIM_BUILD",
    "status": "PASS",
    "binary": binary,
    "build_dir": build_dir,
    "binary_bytes": os.path.getsize(binary),
    "dysharp_object_present": any(
        "dysharp_tracker" in name
        for root, _, files in os.walk(build_dir)
        for name in files
    ),
    "dysharp_symbols_in_binary": True,
    "python_module_import": "PASS",
    "startup_output_prefix": startup,
}
with open(os.path.join(output_dir, "summary.json"), "w") as handle:
    json.dump(summary, handle, indent=2, sort_keys=True)
    handle.write("\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY
