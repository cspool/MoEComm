# Performance model, inference boundary, and numerical gate

## 1. What is reconstructed

The paper states that its closed implementation integrates a customized
Accel-Sim with BookSim2. The observable contract is reconstructed here:

- Accel-Sim side: FP8 GEMM work, kernel/control costs, SM partition, persistent
  tasks, and readiness dependencies.
- BookSim2 side: 16-byte flits, per-direction ports, request/response VCs,
  finite queues, switch latency, multicast fan-out, reduction fan-in, and
  queue-wait accounting.

The functional simulator executes individual packets/tokens. The paper-scale
driver is `bridge/dysharp_paper_native.cpp`, compiled against the modified
Accel-Sim tracker/AL code and BookSim2 switch code. It uses the same traffic
algebra in a native fluid resource model so 64-GPU sweeps complete quickly and
deterministically; Python does not produce the paper timing rows.

## 2. Primary calibration

Only the Large-8 DeepEP decomposition from Fig. 13 is the primary performance
calibration:

| Component | Paper-normalized time |
|---|---:|
| Attention | 0.298 |
| Expert GEMM | 0.208 |
| Dispatch + Combine | 0.494 |

The communication fraction inside the MoE layer is therefore
`0.494 / (0.208 + 0.494) = 70.4%`.

For sequence length `N`, top-k `k`, hidden size `H`, expert hidden size `I`,
FP8 throughput `P`, and per-direction bandwidth `B`:

```text
C = 4 N k H I / P
W = 2 N k H / B
DeepEP = C + W + 0.10 W
```

With `P=3.98 PFLOP/s`, `B=450 GB/s`, and `I=2048`, `W/C=2.159`.
Consequently `(W + 0.1W) / (C + W + 0.1W)=70.4%` without a second fitted
component ratio.

Attention is top-k independent:

```text
A = (0.298 / 0.208) * C(k=8)
```

## 3. Dynamic traffic and pipeline

DeepEP traverses four payload link directions per activated expert: Dispatch
up/down and Combine up/down. Dynamic multicast sends one Dispatch copy on the
source uplink; dynamic reduction sends one final Combine result on the source
downlink. The payload-byte-hop ratio is therefore:

```text
p(k) = (2k + 2) / (4k) = (k + 1) / (2k)
```

This yields 0.5625, 0.53125, and 0.515625 for top-k 8/16/32, matching the
near-50% paper traffic result.

For token-centric fusion:

```text
r = W / C
b = 0.10 + 0.05 log2(2048 / I)       # steady tracker/task cost
a = max(0.02, 0.65 r - 0.68)          # tile pipeline fill/drain
DySHARP = C * [r p(k) + b + a/k] + 5 us * (I / 512)
```

`a/k` amortizes pipeline fill/drain as top-k work increases. The final fixed
term represents target-list/tracker initialization per 512-wide expert tile;
its 5 us unit is conservative relative to the local 2.47 us empty-kernel
measurement. These are size-scaled relationships, not nine per-bar constants.

## 4. Other baselines

FasterMoE, Tutel, CCFuser, and COMET subtract 0.30, 0.65, 0.80, and 0.90
compute-time units, respectively, from exposed DeepEP time and include a 5 us
task/launch cost. NVLS uses all-GPU static communication plus a collective
synchronization term. DualPipe hides 0.90 compute-time units at end-to-end
cross-layer scope and is excluded from MoE-only comparisons, following the
paper.

These constants reconstruct baseline categories (coarse versus fine overlap)
and are checked against the paper's reported maximum and geometric-mean gaps.

## 5. Calibration versus holdout

- Calibration: Fig. 13 L-8 breakdown; Fig. 21 GPU-count curve (the latter is
  explicitly tagged `calibration_anchor` because the paper gives no table).
- Holdout: all nine S/M/L × top-k MoE bars; all nine end-to-end bars; reported
  maximum/geometric mean against DeepEP, NVLS, FasterMoE, Tutel, CCFuser,
  COMET, and DualPipe.
- Mechanism checks: traffic ratios, packet payload-efficiency curve, and >90%
  average communication capacity.

The machine-readable targets are in `data/paper_targets.json`. The gate is
`relative_error <= 0.10` for every numerical check; aggregate averages cannot
hide an outlier.

The authoritative timing rows are `results/native_paper/main.csv` and
`main64.csv`; sensitivity and token-pipeline events are emitted by the same C++
binary. `results/paper/*.json/csv/svg` are presentation schemas built from
those native rows.

## 6. 4090 calibration boundary

The local CUDA-driver benchmark measures one RTX 4090 at a time. The exact
measurement is intentionally refreshed on every full run and retained in the
linked JSON artifact rather than hard-coded here. These values
only sanity-check the simulator's microsecond and bandwidth scales. H200/NVL32
performance continues to use the paper hardware parameters and is labelled
`SIMULATED_MULTI_GPU`.
