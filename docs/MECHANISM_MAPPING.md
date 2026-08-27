# DySHARP mechanism-to-evidence map

| Paper requirement | Implementation | Direct verification |
|---|---|---|
| 48-bit address, stage bit, 15-bit count, 16-bit target IDs | `moecomm/packet.py::PacketFormat` | `test_packet_fields_and_payload_efficiency` |
| `dymultimem.st` and `dymultimem.ld_reduce` | `DynamicPacket` plus `SwitchFabric.schedule_multicast/reduction` | 4/8-GPU functional outputs and switch test |
| Native trace/ISA path | `trace_parser.{h,cc}`, `trace_opcode.h`, `hopper_opcode.h`, `trace_driven.cc` | `ACCEL_SIM_NATIVE_DYSHARP_TRACE` |
| Native LSU execution | `warp_inst_t` metadata and `shader.cc::ldst_unit::memory_cycle` hook | 2 dymultimem instructions complete in full Accel-Sim |
| Native MultimemQ | `dysharp::MultimemQueue` with capacity 32 and target-fetch accounting | native trace reports max occupancy and four fetches |
| Dynamic target-list fetch/MultimemQ | one instruction packet per token; 32-entry hardware configuration | packet count and `configs/paper.json` |
| `OutPort = Target / experts_per_GPU`; trim target list | `SwitchFabric.expert_gpu` and per-port groups | `test_switch_multicast_and_reduction` checks experts 2/3 share one replica |
| In-switch multicast | one source-uplink reservation, one replica per unique remote GPU | network event/byte counters |
| In-switch reduction | target-aware request, partial-response fan-in, one reduced result | reduction events and exact weighted output |
| Native BookSim packet flow | `TrafficManager::EnqueueDySharpPacket/RunDySharpPackets` | 40 flits/4 packets traverse VC/router/credit/retire in 34 cycles |
| Weighted Combine | gating weight applied in GEMM-2 epilogue before unweighted reduction | reference-versus-simulated max error = 0 |
| AL Table, first-touch allocation | `DynamicAddressManager.translate(..., allocate=True)` | dense layout-index test |
| Combine reuses Dispatch mapping | `combine_load(..., allocate=False)` | mapping-reuse test and functional run |
| 512-entry AL-TLB | bounded LRU cache with hit/miss counters | functional JSON `address_managers` |
| TS `DAcc/TBCnt1/TBCnt2` | `TileStatus` and tracker completion methods | readiness-gate test |
| DRAM TID and OR `nReady==topk` | tile token lists and `or_table` | all 64/128 tokens reach Combine readiness |
| Visibility before readiness | output is stored before `complete_gemm2` notification | functional execution order and exact Combine |
| Persistent-TB MegaKernel | `LanePool` task fetch model | unified timeline operation `persistent_tb/task` |
| Four SM groups; GEMM sharing | functional `sm_partition`; performance timeline resources | functional JSON and timeline dependency test |
| Readiness-gated schedule | each tile enforces Dispatch→GEMM-1→GEMM-2→Combine | `test_persistent_timeline_dependencies` |
| Concurrent Dispatch/Combine | independent full-duplex resources and interval insertion | 4/8-GPU test asserts interval overlap |
| 16×256 VC, 8 request/8 response | `TimelineResource` configuration and depth/backpressure counters | hardware configuration + network stats |
| 64 KiB reduction buffer | peak/eviction accounting | 4/8-GPU functional run: zero eviction |
| 4/8/32/64 logical GPUs | validated hardware choices; NVL64 doubles switches to 18 | config validation and paper sweeps |
| Unified communication/kernel timeline | functional packet events + persistent task events; paper-scale aggregate timeline | CSV/JSON/SVG artifacts |
| Source-level experiment backend | `bridge/dysharp_paper_native.cpp` | native 32/64 main, sensitivity and timeline CSVs |
| All large results labelled simulated | `SIMULATION_MARKER` in every result and SVG watermark | validation output and tests |

The same switch and tracker primitives are also implemented as compiled changes
inside the pinned BookSim2 and Accel-Sim worktrees. Their independent and native
build evidence is recorded in `results/upstream_build/summary.json`; the joint
native bridge validates the cross-simulator field/state contract end to end.

## Functional invariants

For each token and expert:

1. The algebraic index is the original token ID on every destination.
2. Each expert's layout indices are dense but may differ across GPUs/experts.
3. GEMM-1 cannot issue before its Dispatch tile is sealed/full.
4. GEMM-2 cannot issue before its GEMM-1 row completes.
5. Combine cannot issue until its OR counter equals top-k.
6. The weighted reference sum equals the switch-reduced result to `1e-12`.

Both 4- and 8-logical-GPU regressions exercise these invariants.

## What is inferred

The authors did not publish their Accel-Sim traces, BookSim2 source changes,
exact SM partition ratios, or internal NVSwitch arbitration. The implementation
therefore exposes every inferred constant in code/config and separates it from
paper-specified constants. No output claims cycle identity with the unavailable
simulator.
