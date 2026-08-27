#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd -P)"
OUTPUT_DIR="${1:-${PROJECT_DIR}/results/calibration_4090}"
BENCHMARK="${OUTPUT_DIR}/cuda_driver_bench"

mkdir -p "${OUTPUT_DIR}"
cc -O3 -std=c99 "${SCRIPT_DIR}/cuda_driver_bench.c" -lcuda -o "${BENCHMARK}"

GPU_COUNT="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
if [ "${GPU_COUNT}" -lt 1 ]; then
  echo "No NVIDIA GPU visible; no calibration was run." >&2
  exit 2
fi

for gpu in $(seq 0 $((GPU_COUNT - 1))); do
  "${BENCHMARK}" "${gpu}" > "${OUTPUT_DIR}/gpu${gpu}.json"
done

python3 - "${OUTPUT_DIR}" "${GPU_COUNT}" <<'PY'
import json
import os
import sys

output_dir = sys.argv[1]
count = int(sys.argv[2])
records = []
for gpu in range(count):
    with open(os.path.join(output_dir, "gpu%d.json" % gpu), "r") as handle:
        records.append(json.load(handle))
summary = {
    "marker": "SINGLE_GPU_CALIBRATION_ONLY",
    "physical_gpu_count": count,
    "records": records,
    "mean_copy_bandwidth_GBps_read_plus_write": (
        sum(item["copy_bandwidth_GBps_read_plus_write"] for item in records) /
        count
    ),
    "mean_empty_kernel_launch_us": (
        sum(item["empty_kernel_launch_us"] for item in records) / count
    ),
    "multi_gpu_claim": False,
}
with open(os.path.join(output_dir, "summary.json"), "w") as handle:
    json.dump(summary, handle, indent=2, sort_keys=True)
    handle.write("\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY
