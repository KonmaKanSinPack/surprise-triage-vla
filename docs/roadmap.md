# 分阶段落地路线图与当前进度

## 当前状态快照

- **所处阶段**：**第 0 步（真文献查重 + 5080 双 VLA 底座完整 400 回合 LIBERO 复现）与第 1 步（纯 CPU 2D 50 种子验证与机理实验）均已彻底完成**，现处于 **第 2 步（已完成 5080 首轮 `SimVLA` `seed=0` 探针诊断并在真实 3D 轨迹上验证“纯本体感觉物理残差 + 无监督截断白化”升级，即将运行第 2 轮 `seed=0` 验收复测）**。
- **已实测复现的算力与多骨干配置**：
  - **16 GB RTX 5080（已跑通 LIBERO 4 套件 × 40 任务 × 10 回合 = 400 回合评测）**：
    - **主力底座 `SimVLA` (0.58B/0.80B, arXiv:2602.18224)**：实测 **377/400 (94.25%)**（Spatial 95 / Object 97 / Goal 93 / 10 长时程 92）；
    - **第二异构骨干 `SmolVLA` (450M, arXiv:2506.01844)**：实测 **340/400 (85.0%)**（Spatial 86 / Object 91 / Goal 90 / 10 长时程 73），且原生支持 Meta-World；
  - **24 GB RTX 4090**：后期补充 **OpenVLA-OFT (7B)**（冻结 bf16 前向约 15–16 GB 零量化直跑）或 **$\pi_0$ (3.3B)** 大尺度跨骨干验证；
  - **本机 8 GB RTX 4060**：纯 CPU 机理分析、单元测试与论文制图。
- **已完成并验证的交付物**：
  - [docs/literature_check.md](literature_check.md)：12 篇 2024–2026 原文核实查重表（确认无直接撞车，锁定 4 类范式基线与双卡底座清单）。
  - [envs/push2d_drift.py](../envs/push2d_drift.py)、[envs/libero_drift.py](../envs/libero_drift.py)（MuJoCo 隐蔽摩擦/质量/关节阻尼/重力负载/动作漂移包装器、跨任务不变本体感觉物理检测器 `ProprioKinematicsResidual` 与无监督截断白化器 `WhitenedSubspaceProjector`）、[src/latent_triage.py](../src/latent_triage.py)、[src/tiny_world_model.py](../src/tiny_world_model.py)、[benchmarks/bench_2d_cpu.py](../benchmarks/bench_2d_cpu.py)、[benchmarks/diag_dream_ratio.py](../benchmarks/diag_dream_ratio.py)。
  - [tests/test_latent_triage.py](../tests/test_latent_triage.py) 与 [tests/test_libero_drift.py](../tests/test_libero_drift.py)：共 **18 项**理论与工程测试全绿。
  - 冻结数据：[results/pilot_2d_seed0.json](../results/pilot_2d_seed0.json)、[results/formal_2d_1to50.json](../results/formal_2d_1to50.json)（50 正式种子 × 13 方法 = 650 次运行，定理 1 全程 **0 违反**）、[results/diag_dream_ratio_1to16.json](../results/diag_dream_ratio_1to16.json)（16 正式种子梦境/真机步数比边界实验）、[results/probe_libero_simvla_seed0.json](../results/probe_libero_simvla_seed0.json)（5080 首轮 `SimVLA` `seed=0` 45 回合原始诊断数据与 [报告](../results/probe_libero_simvla_seed0_report.md)）。
- **复用基础设施**：[src/stats_utils.py](../src/stats_utils.py)（精确符号翻转检验、Holm 校正、bootstrap CI、FGT/BWT）与 [paper/plot_style.py](../paper/plot_style.py)（嵌入式 Type 1 矢量图样式）。
- **目标投稿窗口**：NeurIPS 2027（预计 2027 年 5 月截稿）或 CoRL 2027（预计 2027 年 6 月截稿），全程按 ICML / NeurIPS 机理深度标准打磨。

---

## 五阶段执行计划（每阶段过验收再进入下一阶段）

### 第 0 步：真文献查重 + 硬件与底座复现（全部完成）
- **已完成**：
  1. 产出 [docs/literature_check.md](literature_check.md)，确认无直接撞车工作并锁定 4 类范式对比基线（含头号外部强对手 `CAWM` arXiv:2609.18950 与 `EWC-LoRA` arXiv:2602.17559）。
  2. 在 **16 GB RTX 5080** 上完整跑通 LIBERO 4 个套件 × 40 任务 × 10 回合（各 400 回合）评测：**SimVLA 377/400 (94.25%)**、**SmolVLA 340/400 (85.0%)**，正式锁定 **SimVLA 为主力底座、SmolVLA 为第二跨骨干（外加 24G 4090 的 OpenVLA-OFT 7B 补充）**。

### 第 1 步：纯 CPU 2D 连续物理最小可证伪原型（已完成 50 种子正式验证与机理排查）
- **实测核心结论（50 未见正式种子 `1..50`，严格与试跑 `seed=0` 隔离）**：
  - **痛点 100% 实锤成立**：护旧派（`Naive-Dream` P4a `0.09`，`EWC-Style` P4a `0.10`）面对物理漂移彻底瘫痪；清库/全局重置派（`CAWM-Style` P5a `0.08`、`Global-Reset` P5a `0.15` + `34.9` 次额外唤醒、`Always-Reset-WM` P5b `0.06`）严重遗忘未变老任务；`Task-Error-Only` 缺物理通道在 P4a (`0.43`) 与 P5a (`0.45`) 双双掉队；`Abl-No-DeltaProprio` 去掉手感后 P4a 暴跌到 `0.17`。
  - **本方法站在全景前沿**：`Ours` 在 P4a (`0.71`，高梦境比 `D=140` 达 `1.00`)、P5a (`0.65`，额外唤醒仅 `0.2` 次)、P4b (`0.90`，误拆世界模型仅 `0.2` 次)、P5b (`0.68`) 全面均衡；6 项写死的主 Holm 检验中 5 项达到 $p = 0.0006$ 极显著，定理 1 双上界 650/650 次 **0 违反**。
  - **单变量几何交叉消融解剖清晰**：`Abl-Inflate-Only` 唤醒降到 `0.4` 但 P5a 遗忘到 `0.16`；`Abl-Global-Only` 保住 P5a (`0.58`) 但唤醒暴涨至 `31.6`；两者合体同时守住保持率与近零唤醒。
  - **两项重要机理修正与诚实边界**：
    1. 实测证明必须用**轨迹 SVD 正交基投影能量 $\|Q^\top \bar{z}_i\|_2^2$** 替代单帧最大点积，并配以**事前陌生度自然加权新样本**，才能在多维位姿任务里兼顾改得动与不伤老任务；
    2. 16 种子梦境/真机步数比实验（`D = 10, 20, 60, 140`）表明：当子空间衰减迅速清掉陈旧物理样本且轻量世界模型同步快速重训时，**停梦与不停梦在 2D 中均未检出显著差异**（$p = 0.34 \sim 1.00$；高梦境比 `D=140` 时 `Ours` 达 `1.00 / +8.50` 略高于不停梦 `0.93 / +6.10`）。因此论文故事重心聚焦于**“手感 + 双通道分诊 + 子空间正交基选择性遗忘与定向秩一重置”**，将“停梦”客观定位为高梦境比或异步重型世界模型重训期的安全保险开关，留待 3D LIBERO 进一步验证。

### 第 2 步：LIBERO 隐蔽物理漂移环境与信号探针（进行中，进入第 2 轮 `seed=0` 验收复测）
- **已完成（首轮诊断与本地 3D 机理升级）**：
  1. 在 5080 上跑通首轮 `SimVLA` `seed=0` 45 回合探针（峰值显存 3.16 GB，0 中断，归档于 [results/probe_libero_simvla_seed0.json](../results/probe_libero_simvla_seed0.json)），查明 `SimVLA` 真实接口（`SmolVLM-500M` 960 维隐特征、动作块 10 / 每 5 步重规划、23 维本体感觉全命中），确认执行器漂移（`gain=0.60, rot=45°`）在首帧像素差为 0 下令成功率从 5/5 跌至 0/5，缓变磨损跌至 3/5；同时诚实暴露三项首轮未过项（混入 VLM 特征导致 `P4a vs P4b` 仅 0.5898、同桌面去均值后重叠仍 0.6247、轻盒抓取对 0.08 摩擦/4x 质量不掉分）。
  2. 基于首轮 45 回合真实轨迹完成根因定位与模块升级，并落地到 [envs/libero_drift.py](../envs/libero_drift.py)（18 项单测全绿）：
     - **`ProprioKinematicsResidual`（跨任务不变纯本体感觉残差）**：在首轮真实轨迹留出回合上把单步 `P4a vs Task B` 从 `0.5898` 拉升至 **`0.9716`**，`Task B vs Task A` 名义误报降至 **`0.4175`**（零误报）；
     - **`WhitenedSubspaceProjector`（无监督 PCA 截断正则白化）**：在首轮真实留出回合上把未见 `Task A vs Task B` 投影选择比从 `1.10×` 拉升至 **`9.42×`**（留出 AUC **`0.9836`**），真实定理 1 重置下对老任务连带扰动降为全局重置的约 1/4；
     - 扩展 MuJoCo 原生底层物理漂移：**机械臂/铰链关节阻尼 `dof_damping_scale`** 与 **重力竖直负载 `gravity_z_scale`**。
- **当前要在 5080 上跑的第 2 轮 `seed=0` 复测验收项**：
  1. 测新增底层 MuJoCo 物理档位（关节阻尼、大负载/重力，并在 `LIBERO-Goal` 抽屉/推拉任务测摩擦与阻尼），补齐“非执行器”隐蔽物理掉分档位；
  2. 在 `LIBERO-Object` 上构造**严格同场景同初态、只暗改目标指令的 P4b** 与多任务名义预热，联合验证 `ProprioKinematicsResidual`（$e_{\text{dyn}}$）与奖励/成功欠收通道（$e_{\text{task}}$）的双通道分诊；
  3. 对比 `SimVLA` 全 token 均值池化 vs 后段文本/指令 token 池化在 `WhitenedSubspaceProjector` 下的 3D 任务隔离度与 P4a 早期触发窗口对老任务的真实连带扰动。
- **通过标准**：至少具备执行器 + MuJoCo 底层动力学两类首帧零像素差掉分档位；`P4a vs 严格同场景 P4b` 物理通道区分度显著可靠且 P4b 误报可控；白化后真实触发子空间在留出回合上稳定隔离未变老任务。

### 第 3 步：LIBERO 双漂移五阶段基准、4 类范式强基线与统计锁定（预计 1–2 周，双卡并行）
- **要做什么**：
  1. 实现 `benchmarks/bench_libero.py`（支持共享 P3 检查点分叉、逐种子断点续跑、配置指纹保护、中断现场保全与完整交互/耗时账本）。
  2. 接入 4 类范式代表基线（`No-Dream`、`Naive-Dream`、`CAWM-Style`、`Always-Reset-WM`、`Global-Reset`、`EWC-LoRA`、`Task-Error-Only`、`Same-Info-Simple`）及核心单变量消融。
  3. 仅在试跑种子 `seed=0` 上调稳超参后，**冻结全部超参与固定 Holm 主检验家族**（涵盖 P4a 适应、P4b 适应与误重置、P5a/P5b 保持率与额外真机唤醒）。
- **通过标准**：`seed=0` 全组跑通、0 未捕获异常、账本完整、回归测试全绿，经人类审批后才放行第 4 步正式烧卡。

### 第 4 步：多种子正式实验、跨环境/跨骨干补充与论文交付（预计 1–2 个月）
- **要做什么**：
  1. 在 16G 5080 上跑满 **LIBERO + SimVLA** 未见正式种子（如 `1..10`）全基线与消融，并补充 **LIBERO + SmolVLA** 跨骨干与 **Meta-World + SmolVLA** 跨任务族验证。
  2. 在 24G 4090 上补充 **LIBERO + OpenVLA-OFT (7B)**（或 $\pi_0$ 3.3B）大尺度跨骨干验证，证明机制独立于具体 VLA 底座与参数量级。
  3. 搭建 `paper/generate_numbers_tex.py`（全宏自动生成）与 `paper/build_paper.py`（页数、US Letter、纯 Type 1 字体、`AUTHORERR`、双盲泄露与 `python -B` 匿名 zip 二进制扫描），完成论文写作与模拟审稿收口。

---

## 面向顶会录用的防坑清单

- **适应率、保持率与交互成本必须并列汇报**：不隐藏稳定性-可塑性权衡，不把 $p \ge 0.05$ 说成“效果持平”。
- **不把未显出显著差异的组件硬吹成主功臣**：按实测数据诚实界定每个模块的贡献与失效边界（如重叠度 $\rho$ 临界区、停梦的高梦境比/异步重训适用区）。
- **逐种子数据从第一天就完整落盘**：确保任意配对检验都可由补充包独立复算。
- **匿名打包从第一天防字节码泄露**：绝不在打包目录里留 `__pycache__` / `*.pyc`，最终 zip 过一遍二进制关键字扫描。
