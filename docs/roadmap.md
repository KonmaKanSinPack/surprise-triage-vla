# 分阶段落地路线图与当前进度

## 当前状态快照

- **所处阶段**：**第 0 步（真文献查重与硬件/底座定型）与第 1 步（纯 CPU 2D 连续物理 50 种子验证 + 机理显微镜实验）均已完成核心验证**，准备进入第 2 步（在 5080/4090 上搭建 LIBERO 隐蔽物理漂移环境与信号探针）。
- **已锁定算力与双骨干**：
  - **16 GB RTX 5080**：主力跑 **SmolVLA (450M)**（Apache 2.0，冻结前向仅约 2–4 GB，可并发多路跑满 LIBERO + Meta-World 多种子与全套消融）；
  - **24 GB RTX 4090**：跨骨干大底座验证 **OpenVLA-OFT (7B)**（冻结 bf16 前向约 15–16 GB 零量化直跑）或 **$\pi_0$ (3.3B)**；
  - **本机 8 GB RTX 4060**：纯 CPU 机理分析、单元测试与论文制图。
- **已完成并验证的交付物**：
  - [docs/literature_check.md](literature_check.md)：11 篇 2024–2026 原文核实查重表（确认无直接撞车，锁定 `CAWM`、`EWC-LoRA`、`EVOLVE-VLA`、`VLA-Dreamer`、`RSI-Drift` 定位与底座清单）。
  - [envs/push2d_drift.py](../envs/push2d_drift.py)、[src/latent_triage.py](../src/latent_triage.py)、[src/tiny_world_model.py](../src/tiny_world_model.py)、[benchmarks/bench_2d_cpu.py](../benchmarks/bench_2d_cpu.py)、[benchmarks/diag_dream_ratio.py](../benchmarks/diag_dream_ratio.py)。
  - [tests/test_latent_triage.py](../tests/test_latent_triage.py)：9 项理论与回归测试全绿（定理 1 双上界 0 违反、全局下界、正交零连带、双通道与 CUSUM、有限差分 BPTT 梯度精确匹配、指纹防覆盖、禁混跑试跑/正式种子）。
  - 冻结数据：[results/pilot_2d_seed0.json](../results/pilot_2d_seed0.json)、[results/formal_2d_1to50.json](../results/formal_2d_1to50.json)（50 正式种子 × 13 方法 = 650 次运行，定理 1 全程 **0 违反**）、[results/diag_dream_ratio_1to16.json](../results/diag_dream_ratio_1to16.json)（16 正式种子梦境/真机步数比边界实验）。
- **复用基础设施**：[src/stats_utils.py](../src/stats_utils.py)（精确符号翻转检验、Holm 校正、bootstrap CI、FGT/BWT）与 [paper/plot_style.py](../paper/plot_style.py)（嵌入式 Type 1 矢量图样式）。
- **目标投稿窗口**：NeurIPS 2027（预计 2027 年 5 月截稿）或 CoRL 2027（预计 2027 年 6 月截稿），全程按 ICML / NeurIPS 机理深度标准打磨。

---

## 五阶段执行计划（每阶段过验收再进入下一阶段）

### 第 0 步：真文献查重 + 硬件与底座定型（已完成查重与硬件定型；3D 机上环境安装随第 2 步一并核验）
- **已完成**：
  1. 产出 [docs/literature_check.md](literature_check.md)，确认无直接撞车工作并锁定 4 类范式对比基线（含头号外部强对手 `CAWM` arXiv:2609.18950 与 `EWC-LoRA` arXiv:2602.17559）。
  2. 锁定 **16G RTX 5080 + 24G RTX 4090** 双卡分工，主底座 **SmolVLA (450M)**，跨骨干验证 **OpenVLA-OFT (7B)** / **$\pi_0$ (3.3B)**。
- **待在第 2 步开跑前确认**：在 5080 / 4090 算力机上核查 Python / PyTorch（5080 需支持 Blackwell 的 PyTorch 2.7+ / CUDA 12.8+）/ MuJoCo / LIBERO 最小前向推理。

### 第 1 步：纯 CPU 2D 连续物理最小可证伪原型（已完成 50 种子正式验证与机理排查）
- **实测核心结论（50 未见正式种子 `1..50`，严格与试跑 `seed=0` 隔离）**：
  - **痛点 100% 实锤成立**：护旧派（`Naive-Dream` P4a `0.09`，`EWC-Style` P4a `0.10`）面对物理漂移彻底瘫痪；清库/全局重置派（`CAWM-Style` P5a `0.08`、`Global-Reset` P5a `0.15` + `34.9` 次额外唤醒、`Always-Reset-WM` P5b `0.06`）严重遗忘未变老任务；`Task-Error-Only` 缺物理通道在 P4a (`0.43`) 与 P5a (`0.45`) 双双掉队；`Abl-No-DeltaProprio` 去掉手感后 P4a 暴跌到 `0.17`。
  - **本方法站在全景前沿**：`Ours` 在 P4a (`0.71`，高梦境比 `D=140` 达 `1.00`)、P5a (`0.65`，额外唤醒仅 `0.2` 次)、P4b (`0.90`，误拆世界模型仅 `0.2` 次)、P5b (`0.68`) 全面均衡；6 项写死的主 Holm 检验中 5 项达到 $p = 0.0006$ 极显著，定理 1 双上界 650/650 次 **0 违反**。
  - **单变量几何交叉消融解剖清晰**：`Abl-Inflate-Only` 唤醒降到 `0.4` 但 P5a 遗忘到 `0.16`；`Abl-Global-Only` 保住 P5a (`0.58`) 但唤醒暴涨至 `31.6`；两者合体同时守住保持率与近零唤醒。
  - **两项重要机理修正与诚实边界**：
    1. 实测证明必须用**轨迹 SVD 正交基投影能量 $\|Q^\top \bar{z}_i\|_2^2$** 替代单帧最大点积，并配以**事前陌生度自然加权新样本**，才能在多维位姿任务里兼顾改得动与不伤老任务；
    2. 16 种子梦境/真机步数比实验（`D = 10, 20, 60, 140`）表明：当子空间衰减迅速清掉陈旧物理样本且轻量世界模型同步快速重训时，**停梦与不停梦在 2D 中均未检出显著差异**（$p = 0.34 \sim 1.00$；高梦境比 `D=140` 时 `Ours` 达 `1.00 / +8.50` 略高于不停梦 `0.93 / +6.10`）。因此论文故事重心聚焦于**“手感 + 双通道分诊 + 子空间正交基选择性遗忘与定向秩一重置”**，将“停梦”客观定位为高梦境比或异步重型世界模型重训期的安全保险开关，留待 3D LIBERO 进一步验证。

### 第 2 步：LIBERO 隐蔽物理漂移环境与信号探针（下一步，在 5080 / 4090 上执行，预计 1–2 周）
- **要做什么**：
  1. 在 5080 / 4090 上跑通 `SmolVLA` + LIBERO 最小环境，随后实现 `envs/libero_drift.py`，在不改变视觉渲染外观的前提下运行时动态修改 MuJoCo 参数（`geom_friction`、`body_mass`、动作缩放/偏置），同时支持 P4b 目标/任务条件暗变。
  2. 接通冻结 `SmolVLA` 骨干 + $\Delta\text{proprio}$ 特征管线与轻量隐空间世界模型头。
  3. 仅在试跑种子（`seed=0`）上跑两项生死探针：
     - 静稳态、P4a 突变/缓变物理漂移、P4b 任务漂移下的 $e_{\text{dyn}}$ 与 $e_{\text{task}}$ 信噪比与 ROC-AUC（对比开/关 $\Delta\text{proprio}$）；
     - **实测 LIBERO 不同任务在冻结 VLA 隐空间里的真实特征余弦重叠度 $\rho$**（直接对照第 1 步的重叠度边界扫描，确认是否需要加轻量正交投影适配器降低任务间重叠）。
- **通过标准**：真实 3D 连续画面下，加 $\Delta\text{proprio}$ 的 $e_{\text{dyn}}$ 对摩擦/质量/增益漂移的 ROC-AUC 显著高于纯视觉，且对 P4b 误报可控；任务间隐空间重叠度落在定向重置安全区内（或经轻量投影可分）。

### 第 3 步：LIBERO 双漂移五阶段基准、4 类范式强基线与统计锁定（预计 1–2 周，双卡并行）
- **要做什么**：
  1. 实现 `benchmarks/bench_libero.py`（支持共享 P3 检查点分叉、逐种子断点续跑、配置指纹保护、中断现场保全与完整交互/耗时账本）。
  2. 接入 4 类范式代表基线（`No-Dream`、`Naive-Dream`、`CAWM-Style`、`Always-Reset-WM`、`Global-Reset`、`EWC-LoRA`、`Task-Error-Only`、`Same-Info-Simple`）及核心单变量消融。
  3. 仅在试跑种子 `seed=0` 上调稳超参后，**冻结全部超参与固定 Holm 主检验家族**（涵盖 P4a 适应、P4b 适应与误重置、P5a/P5b 保持率与额外真机唤醒）。
- **通过标准**：`seed=0` 全组跑通、0 未捕获异常、账本完整、回归测试全绿，经人类审批后才放行第 4 步正式烧卡。

### 第 4 步：多种子正式实验、跨环境/跨骨干补充与论文交付（预计 1–2 个月）
- **要做什么**：
  1. 在 16G 5080 上跑满 **LIBERO + SmolVLA** 未见正式种子（如 `1..10`）全基线与消融，并补充 **Meta-World + SmolVLA** 跨任务族验证。
  2. 在 24G 4090 上跑 **LIBERO + OpenVLA-OFT (7B)**（或 $\pi_0$ 3.3B）跨骨干验证，证明机制独立于具体 VLA 底座。
  3. 搭建 `paper/generate_numbers_tex.py`（全宏自动生成）与 `paper/build_paper.py`（页数、US Letter、纯 Type 1 字体、`AUTHORERR`、双盲泄露与 `python -B` 匿名 zip 二进制扫描），完成论文写作与模拟审稿收口。

---

## 面向顶会录用的防坑清单

- **适应率、保持率与交互成本必须并列汇报**：不隐藏稳定性-可塑性权衡，不把 $p \ge 0.05$ 说成“效果持平”。
- **不把未显出显著差异的组件硬吹成主功臣**：按实测数据诚实界定每个模块的贡献与失效边界（如重叠度 $\rho$ 临界区、停梦的高梦境比/异步重训适用区）。
- **逐种子数据从第一天就完整落盘**：确保任意配对检验都可由补充包独立复算。
- **匿名打包从第一天防字节码泄露**：绝不在打包目录里留 `__pycache__` / `*.pyc`，最终 zip 过一遍二进制关键字扫描。
