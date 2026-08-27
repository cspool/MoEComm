# Pinned open-source simulator forks

These worktrees make the “modify open-source simulators to reconstruct the
closed simulator” requirement explicit and auditable. Their original commits
are recorded in `../upstreams.lock.json`; local changes remain visible through
`git -C <tree> diff`.

## BookSim2 fork

Pinned commit: `28f43299f1706a3160ffac721ca461d74eb6e618`.

Local changes:

- dynamic multimem fields in the native `Flit` object;
- 48-bit address and 15-bit target-count validation;
- eight 16-bit targets per extension flit;
- `OutPort = target / experts_per_gpu` grouping and target-list trimming;
- bounded in-switch reduction buffer and completion counting;
- explicit DySHARP packets traversing native `_partial_packets`, VC allocation,
  routers, credits, ejection, and `_RetireFlit` before reduction completion;
- standalone self-test plus successful full native BookSim2 build/run.

## Accel-Sim fork

Pinned commit: `d930ad6d02c09bb56867132583735aba0389cff4`.

Local changes:

- source trace grammar for multimem address/source GPU/logical GPU/expert list;
- Hopper `OP_DYMULTIMEM` decode and metadata carried in native `warp_inst_t`;
- actual `ldst_unit::memory_cycle` hook into the BookSim2-linked runtime;
- 32-entry MultimemQ target fetch and AL-to-virtual translation;
- TS fields `DAcc/TBCnt1/TBCnt2`, TID token lists, and OR readiness counts;
- readiness-enforcing GEMM transitions;
- persistent-task SM partitions with GEMM-1/GEMM-2 borrowing;
- DySHARP overlay next to the upstream SM90_H200 trace configuration;
- toolkit-independent extension self-test;
- complete `accel-sim.out` and Python module built with the project-local CUDA
  12.8/CMake 3.28 environment; the DySHARP object is linked into both targets.

## Joint execution

The Python `moecomm` bridge is the executable joint layer. Its packet calendar
matches the BookSim2 extension fields, while its GPU task calendar matches the
Accel-Sim extension states. The functional mode runs individual tokens and
packets; the paper-scale mode uses a calibrated fluid form of the same resource
graph. This avoids pretending that the authors' unavailable glue/traces are
public while retaining actual, compilable upstream modifications.

`bridge/dysharp_native_bridge.cpp` additionally links both fork extensions in
one native executable and runs dymultimem issue → route/trim → TS transitions →
OR readiness → in-switch reduction. This prevents the two upstream changes
from being verified only as unrelated helpers.

`bridge/dysharp_paper_native.cpp` is the paper-scale source backend. It emits
99 main rows for 32 GPUs, 99 for 64 GPUs, 120 sensitivity rows, and 576 native
persistent-task timeline events. Python only converts this native output into
the documented JSON/CSV/SVG schemas and applies the numerical gates.

Run the extension audit:

```bash
bash scripts/test_upstream_extensions.sh
```
