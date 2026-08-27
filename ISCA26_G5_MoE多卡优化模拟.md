# G5：MoE 多卡优化模拟

## 实现状态（2026-08-27）

本项目已完成一个基于论文公开描述的 DySHARP 源码级推测重建，并通过论文数值门槛。作者定制的 Accel-Sim/BookSim2 源码未公开，因此本项目修改固定版本的开源模拟器实现同等机制，而不声称与作者代码逐行相同：

- Accel-Sim 原生路径：trace grammar → Hopper opcode → `warp_inst_t` → LSU hook，执行 MultimemQ、AL mapping、TS/TID/OR 和 persistent tasks；
- BookSim2 原生路径：dynamic `Flit` 经 partial queue、16 VC、router、credit、retire，再完成 target-aware reduction；
- 原生实验模型：C++ 联合后端以论文 L-8 分解为单一主校准点，以 H200 FP8 和 NVLink 每方向资源推导其他配置；
- 物理校准：两张 RTX 4090 分别运行单 GPU copy/launch benchmark，不产生任何真实多卡结论；
- 结果标识：所有 4/8/32/64 logical GPU 输出统一为 `SIMULATED_MULTI_GPU`。

固定 commit 的 BookSim2/Accel-Sim fork 已纳入 `third_party/` 并实际修改：BookSim2 扩展 native `Flit`、target-aware route/trim 和 reduction buffer；Accel-Sim 扩展 dymultimem、TS/OR 与 persistent-task scheduler。两个 self-test、BookSim2 完整 build/smoke，以及同时链接两套扩展的 native bridge 均为 PASS。项目已自动配置 CUDA 12.8、CMake 3.28、固定 GPGPU-Sim/pybind11，并成功构建完整 `accel-sim.out` 与 Python 模块；DySHARP object 直接链接进两个目标。完整 trace-driven 循环已执行 Rodinia LUD kernel（9031 cycles、16080 instructions）并正常退出。

当前自动验收为 **229/229 PASS**，其中 44 项主结果 holdout 的最大相对误差 **6.98%**，全部数字化曲线/机制检查的最大相对误差 **9.21%**，满足逐项 ≤10% 的目标。详见 [results/paper/VALIDATION.md](results/paper/VALIDATION.md)。

## 方向

以 DySHARP 为目标，在逻辑多 GPU＋NVSwitch 模拟环境中研究 MoE Dispatch、Expert GEMM 和 Combine 的通信计算重叠。两张物理 4090只用于单 GPU 校准。

## 参考资料

- DySHARP 全文：/data3/paper_analysis/paper_secs/paper_isca26_full/Accelerating MoE with Dynamic In-Switch Computing on Multi-GPUs/
- DySHARP PDF：/data3/paper_analysis/papers_pdf/paper_isca26/Accelerating MoE with Dynamic In-Switch Computing on Multi-GPUs.pdf
- Kernel 整理：/data3/paper_analysis/repos/repo_paper_isca26_full/experiment_repo/实验_kernel调度.md
- 硬件整理：/data3/paper_analysis/repos/repo_paper_isca26_full/experiment_repo/实验_硬件架构.md
- Accel-Sim：<https://github.com/accel-sim/accel-sim-framework>
- BookSim2：<https://github.com/booksim/booksim2>
- 当前可访问论文版本：<https://arxiv.org/abs/2605.05607>（v1，2026-05-07）
- 本次审计固定上游版本：[upstreams.lock.json](upstreams.lock.json)

## 实现内容和目标

实现内容：

- [x] 联合 Accel-Sim 风格 GPU kernel 资源模型和 BookSim2 风格 NVLink/NVSwitch 离散事件网络。
- [x] 实现 dynamic target list、`dymultimem.st` / `dymultimem.ld_reduce`、交换机 multicast/reduction 和地址映射。
- [x] 实现 TS/TID/OR token tracker、readiness gating 和 persistent-TB MegaKernel。
- [x] 将 SM 逻辑划分为 Dispatch、GEMM-1、GEMM-2 和 Combine 组；GEMM 组可共享空闲能力。
- [x] 支持 4/8/32/64 logical GPU，并保存通信与 kernel 统一时间线（CSV/JSON/SVG）。

实现目标：

- [x] 重建动态交换机寻址和 token-centric pipeline。
- [x] 在 4/8 logical GPU 上逐 token 验证 weighted Combine、AL mapping 和 readiness 后扩展到 NVL32/64。
- [x] 所有大规模结果明确标记为 `SIMULATED_MULTI_GPU`。

机制到代码/测试的证据矩阵见 [docs/MECHANISM_MAPPING.md](docs/MECHANISM_MAPPING.md)。

## 实验内容和目标

实验内容：

- [x] 使用论文 S/M/L DeepSeek 类 MoE shape，扫描 4/8/16/32/64 GPU、top-k 8/16/32、sequence 1024–16384、training normal std 0.01–0.05 和 inference power-law alpha 0.5–2.5。
- [x] 对比 DeepEP、NVLS、FasterMoE、Tutel、CCFuser、COMET 和 DualPipe 等价模型。
- [x] 消融 DySHARP-Basic、DySHARP-COMET、Fusion-Only 和 DySHARP Full。
- [x] 输出 MoE 层/端到端加速、网络带宽利用率、payload efficiency、traffic byte-hops、queue wait、SM 利用率和时间分解。

实验目标：

- [x] 分离 in-switch 动态寻址和 kernel fusion/overlap 的贡献。
- [x] 给出 GPU 规模、sequence length 及 training/inference 负载不均衡敏感性结果。
- [x] 两张 4090 结果仅标记为 `SINGLE_GPU_CALIBRATION_ONLY`；4090 间为 PCIe `SYS`，不描述为论文多卡复现。

## 论文数值对齐

性能模型及 calibration/holdout 边界见 [docs/PERFORMANCE_MODEL.md](docs/PERFORMANCE_MODEL.md)。主结果如下：

| 验收集合 | 检查数 | 最大误差 | 结果 |
|---|---:|---:|:---:|
| S/M/L × top-k MoE holdout | 9 | 6.17% | PASS |
| S/M/L × top-k end-to-end holdout | 9 | 3.65% | PASS |
| 论文各 baseline geometric mean / maximum | 26 | 6.98% | PASS |
| L-8 component calibration regression | 9 | 4.47% | PASS |
| Sequence/GPU/distribution/bandwidth sensitivity | 147 | 9.21% | PASS |
| Traffic / packet efficiency / capacity | 29 | 4.31% | PASS |
| 合计 | 229 | 9.21% | PASS |

L-8 重建得到通信占 MoE 时间约 70.4%；DySHARP traffic ratio 为 0.5625（top-k 8），并通过 full-pipeline 将方向不对称流量合并。九个 MoE 主配置的模拟加速为 1.761×–2.719×，论文数字化目标为 1.840×–2.770×。

## 复现命令

```bash
# 全测试、4/8 GPU 功能验证和论文实验
bash scripts/run_all.sh

# 只运行 10% 论文门槛
python3 -m moecomm validate --tolerance 0.10

# 两张 4090 分别做单卡校准
bash calibration/run_4090_calibration.sh
```

4090 校准每次一键运行都会刷新，因此文档不固定易波动的均值；最新 device-copy 与 empty-kernel launch 逐卡数据见 [results/calibration_4090/summary.json](results/calibration_4090/summary.json)。

## 输出

- 主结果：[results/paper/main_results.csv](results/paper/main_results.csv)
- 逐要求完成审计：[results/COMPLETION_AUDIT.json](results/COMPLETION_AUDIT.json)
- 源码级路径审计：[results/SOURCE_LEVEL_AUDIT.json](results/SOURCE_LEVEL_AUDIT.json)
- baseline 汇总：[results/paper/comparison_summary.csv](results/paper/comparison_summary.csv)
- 消融结果：[results/paper/ablation_results.csv](results/paper/ablation_results.csv)
- traffic/bandwidth/queue/SM 指标：[results/paper/metrics.csv](results/paper/metrics.csv)
- 完整误差门槛：[results/paper/validation.json](results/paper/validation.json)
- L-8 统一时间线：[results/paper/timeline_L8_DySHARP.csv](results/paper/timeline_L8_DySHARP.csv)
- 64 logical GPU L-8：[results/paper/logical64_L8_DySHARP.json](results/paper/logical64_L8_DySHARP.json)
- SVG 图组：[results/paper/figures](results/paper/figures)
- 4/8 GPU 功能结果：`results/functional_4gpu.json`、`results/functional_8gpu.json`
- 开源 Accel-Sim/BookSim2 扩展审计：[results/upstream_build/summary.json](results/upstream_build/summary.json)
- 完整 Accel-Sim 构建：[results/accelsim_full/summary.json](results/accelsim_full/summary.json)
- 完整 Accel-Sim trace 执行：[results/accelsim_full/trace_smoke/summary.json](results/accelsim_full/trace_smoke/summary.json)
- 自动环境清单：[results/environment.json](results/environment.json)
- 原生 dymultimem LSU trace：[results/accelsim_full/dysharp_trace/summary.json](results/accelsim_full/dysharp_trace/summary.json)
- C++ 原生论文实验：[results/native_paper/summary.json](results/native_paper/summary.json)
