#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd -P)"
ACCEL_DIR="${PROJECT_DIR}/third_party/accel-sim-framework"
GPU_SIM_DIR="${ACCEL_DIR}/gpu-simulator"
GPGPU_DIR="${GPU_SIM_DIR}/gpgpu-sim"
ENV_DIR="${MOECOMM_ENV_DIR:-${PROJECT_DIR}/.env}"
DOWNLOAD_DIR="${ENV_DIR}/downloads"
TRACE_ROOT="${ENV_DIR}/traces/rodinia-v100"
TRACE_ARCHIVE="${DOWNLOAD_DIR}/rodinia_2.0-ft.tgz"
TRACE_URL="https://engineering.purdue.edu/tgrogers/accel-sim/traces/tesla-v100/latest/rodinia_2.0-ft.tgz"
TRACE_SHA256="aeb7de478785856e4ac834d12be0e71ab0df297f43fc02650e2ca90dea66d8b1"
SOURCE_TRACE="${TRACE_ROOT}/rodinia_2.0-ft/9.1/lud-rodinia-2.0-ft/_v__b__i___data_64_dat/traces/kernel-8.traceg"
OUTPUT_DIR="${PROJECT_DIR}/results/accelsim_full/trace_smoke"
ACCEL_BINARY="${GPU_SIM_DIR}/bin/release/accel-sim.out"

source "${SCRIPT_DIR}/accelsim_env.sh"
test -x "${ACCEL_BINARY}"
mkdir -p "${DOWNLOAD_DIR}" "${TRACE_ROOT}" "${OUTPUT_DIR}/traces"

if [ ! -f "${SOURCE_TRACE}" ]; then
  if [ ! -f "${TRACE_ARCHIVE}" ]; then
    curl -fL --retry 5 --retry-delay 2 "${TRACE_URL}" -o "${TRACE_ARCHIVE}"
  fi
  echo "${TRACE_SHA256}  ${TRACE_ARCHIVE}" | sha256sum -c -
  tar -xzf "${TRACE_ARCHIVE}" -C "${TRACE_ROOT}"
fi

cp "${SOURCE_TRACE}" "${OUTPUT_DIR}/traces/kernel-8.traceg"
python3 - "${GPGPU_DIR}" "${GPU_SIM_DIR}" "${OUTPUT_DIR}" <<'PY'
from pathlib import Path
import sys

gpgpu_dir, gpu_sim_dir, output_dir = map(Path, sys.argv[1:])
base = (gpgpu_dir / "configs/tested-cfgs/SM7_QV100/gpgpusim.config").read_text()
trace = (gpu_sim_dir / "configs/tested-cfgs/SM7_QV100/trace.config").read_text()
(output_dir / "gpgpusim.config").write_text(
    base + "\n# Accel-Sim trace options\n" + trace + "\n"
)
(output_dir / "traces/kernelslist.g").write_text("kernel-8.traceg\n")
PY

(
  cd "${OUTPUT_DIR}"
  timeout 120 "${ACCEL_BINARY}" -config ./gpgpusim.config \
    -trace ./traces/kernelslist.g > simulation.log 2>&1
)
rg -q 'GPGPU-Sim: \*\*\* simulation thread exiting \*\*\*' \
  "${OUTPUT_DIR}/simulation.log"

python3 - "${OUTPUT_DIR}" <<'PY'
import json
import os
import re
import sys

output_dir = sys.argv[1]
text = open(os.path.join(output_dir, "simulation.log"), "r").read()
def integer(name):
    match = re.search(r"^%s\s*=\s*(\d+)" % re.escape(name), text, re.M)
    if not match:
        raise SystemExit("missing simulator statistic: " + name)
    return int(match.group(1))

summary = {
    "marker": "FULL_ACCEL_SIM_TRACE_SMOKE",
    "status": "PASS",
    "trace": "Rodinia LUD kernel-8 (V100 SASS)",
    "kernel": "_Z13lud_perimeterPfii",
    "gpu_tot_sim_cycle": integer("gpu_tot_sim_cycle"),
    "gpu_tot_sim_insn": integer("gpu_tot_sim_insn"),
    "completed_simulation_loop": True,
}
with open(os.path.join(output_dir, "summary.json"), "w") as handle:
    json.dump(summary, handle, indent=2, sort_keys=True)
    handle.write("\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY
