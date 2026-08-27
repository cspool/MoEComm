#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd -P)"
GPU_SIM_DIR="${PROJECT_DIR}/third_party/accel-sim-framework/gpu-simulator"
GPGPU_DIR="${GPU_SIM_DIR}/gpgpu-sim"
TRACE_SOURCE="${PROJECT_DIR}/native_traces/dysharp-smoke"
OUTPUT_DIR="${PROJECT_DIR}/results/accelsim_full/dysharp_trace"
ACCEL_BINARY="${GPU_SIM_DIR}/bin/release/accel-sim.out"

source "${SCRIPT_DIR}/accelsim_env.sh"
test -x "${ACCEL_BINARY}"
mkdir -p "${OUTPUT_DIR}/traces"
cp "${TRACE_SOURCE}/kernel-1.traceg" "${OUTPUT_DIR}/traces/"
cp "${TRACE_SOURCE}/kernelslist.g" "${OUTPUT_DIR}/traces/"
cp "${GPGPU_DIR}/configs/tested-cfgs/SM90_H200/config_hopper_islip.icnt" \
  "${OUTPUT_DIR}/"

python3 - "${GPGPU_DIR}" "${GPU_SIM_DIR}" "${OUTPUT_DIR}" <<'PY'
from pathlib import Path
import sys

gpgpu_dir, gpu_sim_dir, output_dir = map(Path, sys.argv[1:])
base = (gpgpu_dir / "configs/tested-cfgs/SM90_H200/gpgpusim.config").read_text()
trace = (gpu_sim_dir / "configs/tested-cfgs/SM90_H200/trace.config").read_text()
(output_dir / "gpgpusim.config").write_text(
    base + "\n# Accel-Sim trace options\n" + trace + "\n"
)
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
        raise SystemExit("missing native statistic: " + name)
    return int(match.group(1))

expected = {
    "DYSHARP_NATIVE_INSTRUCTIONS": 2,
    "DYSHARP_NATIVE_STORES": 1,
    "DYSHARP_NATIVE_LOAD_REDUCES": 1,
    "DYSHARP_NATIVE_TARGETS": 4,
    "DYSHARP_NATIVE_AL_MAPPINGS": 2,
    "DYSHARP_NATIVE_AL_TLB_HITS": 2,
    "DYSHARP_NATIVE_AL_TLB_MISSES": 2,
    "DYSHARP_NATIVE_PERSISTENT_TASKS": 6,
    "DYSHARP_NATIVE_MULTIMEMQ_MAX": 1,
    "DYSHARP_NATIVE_TARGET_FETCHES": 4,
}
actual = dict((name, integer(name)) for name in expected)
if actual != expected:
    raise SystemExit("native DySHARP mismatch: %r != %r" % (actual, expected))
summary = {
    "marker": "ACCEL_SIM_NATIVE_DYSHARP_TRACE",
    "status": "PASS",
    "trace_parser": "PASS",
    "hopper_opcode_decode": "PASS",
    "warp_metadata": "PASS",
    "lsu_runtime_hook": "PASS",
    "booksim_route_reduction": "PASS",
    "al_ts_or": "PASS",
    "stats": actual,
    "request_flits": integer("DYSHARP_NATIVE_REQUEST_FLITS"),
    "response_flits": integer("DYSHARP_NATIVE_RESPONSE_FLITS"),
    "last_virtual_address": integer("DYSHARP_NATIVE_LAST_VADDR"),
    "gpu_tot_sim_cycle": integer("gpu_tot_sim_cycle"),
    "gpu_tot_sim_insn": integer("gpu_tot_sim_insn"),
}
with open(os.path.join(output_dir, "summary.json"), "w") as handle:
    json.dump(summary, handle, indent=2, sort_keys=True)
    handle.write("\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY
