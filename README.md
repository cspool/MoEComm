# MoEComm：DySHARP 多卡优化模拟

本仓库实现了一个可审计的 DySHARP 源码级推测重建：修改后的 Accel-Sim 原生 trace parser、Hopper opcode、`warp_inst_t` 和 LSU 执行 dymultimem；修改后的 BookSim2 原生 flit/VC/router/retire 路径执行动态包，并在 switch 扩展中完成 target trim/reduction。C++ 联合后端生成 H200 FP8、NVLink/NVSwitch 和 token-centric pipeline 实验。作者定制模拟器未开源，因此不能声称与作者源码逐行相同；所有 4/8/32/64 卡结果仍标记为 `SIMULATED_MULTI_GPU`。

当前论文数值门槛：229 项检查全部通过，其中 44 项主结果 holdout 检查的最大相对误差为 **6.98%**，含全部数字化敏感性曲线在内的最大误差为 **9.21%**（目标 ≤10%）。两张 RTX 4090 仅执行单卡 streaming-copy 与 kernel-launch 校准，输出明确标记为 `SINGLE_GPU_CALIBRATION_ONLY`。

## 一键复现

轻量联合模拟器只需要 Python 3.6+ 标准库；完整上游构建与单卡校准所需的 Toolkit、构建工具和依赖由一键脚本自动配置。

`scripts/run_all.sh` 会自动配置完整上游环境。CUDA 12.8 与 CMake 3.28
安装在项目 `.env/`，不会替换 NVIDIA 驱动或写入 `/usr/local/cuda`；后续运行
通过 manifest 检测直接复用。

环境组成、隔离边界和单独构建命令见 [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md)。

```bash
bash scripts/run_all.sh
```

分步运行：

```bash
# 4/8 logical GPU 功能正确性与统一时间线
python3 -m moecomm functional --gpus 4 --experts 8 --topk 4 \
  --tokens 128 --tile-tokens 16 --output results/functional_4gpu.json
python3 -m moecomm functional --gpus 8 --experts 16 --topk 4 \
  --tokens 128 --tile-tokens 16 --output results/functional_8gpu.json

# 论文全部主实验、消融、敏感性、CSV/JSON/SVG 和 10% 数值门槛
python3 -m moecomm paper --output-dir results/paper --tolerance 0.10

# 本机两张 4090，逐卡单 GPU 校准
bash calibration/run_4090_calibration.sh

# 可选：拉取本次审计所用的固定 Accel-Sim / BookSim2 源码版本
bash scripts/fetch_upstreams.sh
```

单点查询示例：

```bash
python3 -m moecomm simulate --model L --topk 8 --method DySHARP --gpus 32
```

## 已实现机制

- `dymultimem.st` / `dymultimem.ld_reduce`：48-bit multimem address、1-bit stage、15-bit target count、每 flit 8 个 16-bit expert ID。
- Dynamic target list：交换机按 `expert_id / experts_per_gpu` 分组，逐端口复制并裁剪目标列表。
- Dynamic addressing：每 GPU、每 expert 独立 AL Table，first-touch dense allocation，512-entry LRU AL-TLB；Combine 复用 Dispatch 建立的映射。
- In-switch multicast/reduction：全双工 GPU↔switch 端口、16×256-flit VC、request/response 各 8 VC、64 KiB reduction buffer。
- Token tracker：TS 的 `DAcc/TBCnt1/TBCnt2`、DRAM TID、OR 的 `nReady==topk` gate，以及可观测 overflow/offload 计数。
- Persistent-TB MegaKernel：Dispatch、GEMM-1、GEMM-2、Combine 四组 SM；tile readiness 后立即发射，GEMM 组允许共享空闲能力。
- 4/8/32/64 logical GPU；NVL32 为 9 个 NVSwitch，论文推测的 64-GPU 扩展为 18 个 64-port NVSwitch。
- DeepEP、NVLS、FasterMoE、Tutel、CCFuser、COMET、DualPipe，以及 DySHARP-Basic、DySHARP-COMET、Fusion-Only、DySHARP Full。

机制到源码和测试的逐项证据见 [docs/MECHANISM_MAPPING.md](docs/MECHANISM_MAPPING.md)，性能方程和校准/holdout 边界见 [docs/PERFORMANCE_MODEL.md](docs/PERFORMANCE_MODEL.md)。

## 主要产物

- [数值验收报告](results/paper/VALIDATION.md)
- [逐要求完成审计](results/COMPLETION_AUDIT.json)
- [源码级路径审计](results/SOURCE_LEVEL_AUDIT.json)
- [自动环境清单](results/environment.json)
- [逐配置性能结果](results/paper/main_results.csv)
- [论文比较汇总](results/paper/comparison_summary.csv)
- [消融实验](results/paper/ablation_results.csv)
- [traffic / bandwidth / queue / SM 指标](results/paper/metrics.csv)
- [L-8 统一时间线](results/paper/timeline_L8_DySHARP.csv)
- [64 logical GPU L-8 结果](results/paper/logical64_L8_DySHARP.json)
- [主结果图](results/paper/figures/main_moe_speedup.svg)
- [token-centric 时间线图](results/paper/figures/timeline_L8_DySHARP.svg)
- [4090 单卡校准](results/calibration_4090/summary.json)
- [开源模拟器扩展审计](results/upstream_build/summary.json)
- [完整 Accel-Sim 构建审计](results/accelsim_full/summary.json)
- [完整 Accel-Sim trace 执行](results/accelsim_full/trace_smoke/summary.json)
- [原生 dymultimem→LSU trace](results/accelsim_full/dysharp_trace/summary.json)
- [C++ 原生论文实验](results/native_paper/summary.json)

所有大规模产物都带 `SIMULATED_MULTI_GPU` 字段或水印，不能解释成两张 4090 上的真实 NVLink/NVSwitch 复现。

## 数值模型的可解释性

主模型没有把九根 DySHARP 柱逐项写死。唯一主校准点是论文 L-8 分解：Attention 0.298、GEMM 0.208、Dispatch+Combine 0.494。其余点由以下量推导：

- H200 FP8：3980 TFLOP/s；
- NVLink 4.0：900 GB/s bidirectional，即每方向独立 450 GB/s；
- DeepEP 通信控制成本：线速通信的 10%；
- in-switch 后的双向合并比例：`(topk + 1) / (2 * topk)`；
- 128-token pipeline 的稳态 tracker 与 fill/drain 成本。

主 S/M/L × top-k 柱和论文 prose 的 geometric mean/maximum 均作为 holdout 验证。GPU-count 曲线因为没有论文原始数值表，明确标记为原图数字化 calibration anchor。

## 限制

- 这是基于论文可见行为的源码级推测重建，不是作者未公开 patch 的泄露或逐行还原。
- 仓库包含固定 commit 的 Accel-Sim/BookSim2 fork；trace 字段、ISA、LSU、Flit、VC 流、tracker/scheduler 均有直接源码修改。未公开的硬件细节仍由论文约束下的推测参数实现，修改说明见 [third_party/README.md](third_party/README.md)。
- NVSwitch 使用聚合端口模型，保留 flit、VC、排队、full-duplex 和 reduction buffer 行为，但不重建未公开的内部 crossbar/arbitration RTL。
- GEMM 使用 H200 FP8 吞吐资源模型；没有作者的 kernel trace，因此不能声称 cycle-by-cycle trace 等同。
- 4090 之间是 PCIe `SYS` 拓扑，物理卡只用于单卡尺度校准，绝不用于多卡性能结论。

论文来源：[arXiv:2605.05607](https://arxiv.org/abs/2605.05607)。
