#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd -P)"
BOOKSIM_DIR="${PROJECT_DIR}/third_party/booksim2"
ACCEL_DIR="${PROJECT_DIR}/third_party/accel-sim-framework"
OUTPUT_DIR="${PROJECT_DIR}/results/upstream_build"
FULL_ACCEL_SUMMARY="${PROJECT_DIR}/results/accelsim_full/summary.json"

test -d "${BOOKSIM_DIR}/.git"
test -d "${ACCEL_DIR}/.git"
test "$(git -C "${BOOKSIM_DIR}" rev-parse HEAD)" = \
  "28f43299f1706a3160ffac721ca461d74eb6e618"
test "$(git -C "${ACCEL_DIR}" rev-parse HEAD)" = \
  "d930ad6d02c09bb56867132583735aba0389cff4"

mkdir -p "${OUTPUT_DIR}"
make -B -C "${BOOKSIM_DIR}/src" dysharp_selftest \
  > "${OUTPUT_DIR}/booksim2_selftest.log" 2>&1
rg -q 'BOOKSIM2_DYSHARP_SELFTEST_PASS' \
  "${OUTPUT_DIR}/booksim2_selftest.log"

make -B -C "${ACCEL_DIR}/gpu-simulator" dysharp_selftest \
  > "${OUTPUT_DIR}/accelsim_selftest.log" 2>&1
rg -q 'ACCEL_SIM_DYSHARP_SELFTEST_PASS' \
  "${OUTPUT_DIR}/accelsim_selftest.log"

# This confirms the extension also compiles when linked into native BookSim2,
# not only in its small helper test.
make -C "${BOOKSIM_DIR}/src" -j2 \
  > "${OUTPUT_DIR}/booksim2_full_build.log" 2>&1
# Upstream BookSim2 returns 255 after a successful batch run; judge the smoke
# test by its terminal statistics, while retaining the exit code for audit.
set +e
"${BOOKSIM_DIR}/src/booksim" "${BOOKSIM_DIR}/runfiles/ftreeconfig" \
  > "${OUTPUT_DIR}/booksim2_smoke.log" 2>&1
BOOKSIM_STATUS="$?"
set -e
rg -q 'Overall Traffic Statistics' "${OUTPUT_DIR}/booksim2_smoke.log"

"${BOOKSIM_DIR}/src/booksim" "${BOOKSIM_DIR}/runfiles/dysharp_native" \
  > "${OUTPUT_DIR}/booksim2_dysharp_native.log" 2>&1
rg -q 'BOOKSIM_DYSHARP_NATIVE_STATUS = PASS' \
  "${OUTPUT_DIR}/booksim2_dysharp_native.log"
rg -q 'BOOKSIM_DYSHARP_NATIVE_PACKETS = 4' \
  "${OUTPUT_DIR}/booksim2_dysharp_native.log"
rg -q 'BOOKSIM_DYSHARP_NATIVE_REDUCTIONS = 1' \
  "${OUTPUT_DIR}/booksim2_dysharp_native.log"

g++ -Wall -Wextra -O2 -std=c++17 \
  -I"${ACCEL_DIR}/gpu-simulator/dysharp" \
  -I"${BOOKSIM_DIR}/src" \
  "${PROJECT_DIR}/bridge/dysharp_native_bridge.cpp" \
  "${ACCEL_DIR}/gpu-simulator/dysharp/dysharp_tracker.cc" \
  "${BOOKSIM_DIR}/src/dysharp_switch.cpp" \
  -o "${OUTPUT_DIR}/dysharp_native_bridge"
"${OUTPUT_DIR}/dysharp_native_bridge" \
  > "${OUTPUT_DIR}/joint_bridge.log"
rg -q 'JOINT_ACCELSIM_BOOKSIM2_DYSHARP_BRIDGE_PASS' \
  "${OUTPUT_DIR}/joint_bridge.log"

test -f "${FULL_ACCEL_SUMMARY}"

python3 - "${OUTPUT_DIR}" "${BOOKSIM_STATUS}" \
  "${FULL_ACCEL_SUMMARY}" <<'PY'
import json
import os
import sys

output_dir = sys.argv[1]
booksim_status = int(sys.argv[2])
with open(sys.argv[3], "r") as handle:
    full_accel = json.load(handle)
if full_accel.get("status") != "PASS":
    raise SystemExit("full Accel-Sim build did not pass")
summary = {
    "marker": "OPEN_SOURCE_SIMULATOR_EXTENSION_AUDIT",
    "booksim2_commit": "28f43299f1706a3160ffac721ca461d74eb6e618",
    "accel_sim_commit": "d930ad6d02c09bb56867132583735aba0389cff4",
    "booksim2_extension_selftest": "PASS",
    "booksim2_full_build_and_smoke": "PASS",
    "booksim2_native_dysharp_packet_flow": "PASS",
    "booksim2_upstream_batch_exit_code": booksim_status,
    "accel_sim_extension_selftest": "PASS",
    "joint_accelsim_booksim2_bridge": "PASS",
    "accel_sim_full_build": "PASS",
    "accel_sim_binary": full_accel["binary"],
    "accel_sim_dysharp_object_present": full_accel[
        "dysharp_object_present"
    ],
}
with open(os.path.join(output_dir, "summary.json"), "w") as handle:
    json.dump(summary, handle, indent=2, sort_keys=True)
    handle.write("\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY
