#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd -P)"
cd "${PROJECT_DIR}"

bash scripts/setup_accelsim_env.sh
bash scripts/build_full_accelsim.sh
bash scripts/run_accelsim_trace_smoke.sh
bash scripts/run_accelsim_dysharp_trace.sh
bash scripts/test_upstream_extensions.sh
bash scripts/build_native_paper_sim.sh
python3 -m unittest discover -s tests -v
if command -v nvidia-smi >/dev/null 2>&1 && \
   nvidia-smi --query-gpu=index --format=csv,noheader | rg -q '[0-9]'; then
  bash calibration/run_4090_calibration.sh results/calibration_4090
fi
python3 -m moecomm functional --gpus 4 --experts 8 --topk 4 \
  --tokens 128 --tile-tokens 16 --output results/functional_4gpu.json
python3 -m moecomm functional --gpus 8 --experts 16 --topk 4 \
  --tokens 128 --tile-tokens 16 --output results/functional_8gpu.json
python3 -m moecomm paper --output-dir results/paper --tolerance 0.10
python3 scripts/source_level_audit.py --output results/SOURCE_LEVEL_AUDIT.json
python3 scripts/completion_audit.py --output results/COMPLETION_AUDIT.json
