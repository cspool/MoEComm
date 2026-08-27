# Automatically configured environment

`bash scripts/run_all.sh` is self-bootstrapping. On the first run it invokes
`scripts/setup_accelsim_env.sh`; later runs validate and reuse the manifest.

Project-local components:

| Component | Version / pin | Location |
|---|---|---|
| CUDA Toolkit | 12.8.1 (nvcc 12.8.93) | `.env/cuda-12.8` |
| CMake | 3.28.6 | `.env/cmake-3.28.6-linux-x86_64` |
| GPGPU-Sim | `213ab663…` | Accel-Sim `gpu-simulator/gpgpu-sim` |
| pybind11 | v2.10.4 (`5b0a6fc…`) | Accel-Sim `gpu-simulator/extern/pybind11` |
| Rodinia smoke trace | V100 / CUDA 9.1 archive | `.env/traces/rodinia-v100` |

The setup installs the upstream-declared compiler/development packages through
APT when absent. It does **not** install or replace an NVIDIA driver, and it
does not create `/usr/local/cuda`. The current host retains driver 595.84 and
two RTX 4090 devices. CUDA, CMake, and the smoke-trace archive are checked
against pinned SHA-256 digests before extraction.

Activate manually:

```bash
source scripts/accelsim_env.sh
nvcc --version
cmake --version
```

Build and runtime checks:

```bash
bash scripts/build_full_accelsim.sh
bash scripts/run_accelsim_trace_smoke.sh
```

The full binary contains native `dysharp::TokenTracker`,
`PersistentTaskScheduler`, and `DymultimemInstruction` symbols. The Python 3.9
extension imports successfully. The trace smoke executes a 1027-instruction
LUD warp through the complete Accel-Sim/GPGPU-Sim loop, producing 9031 modeled
cycles and 16080 dynamically executed instructions.

An additional synthetic Hopper trace executes `DYMULTIMEM.ST.128` and
`DYMULTIMEM.LD_REDUCE.128` through the native parser, opcode decoder,
`warp_inst_t`, LSU hook, BookSim-linked runtime, MultimemQ, AL-TLB and TS/OR.

Machine-readable evidence:

- `results/environment.json`
- `results/accelsim_full/summary.json`
- `results/accelsim_full/trace_smoke/summary.json`
