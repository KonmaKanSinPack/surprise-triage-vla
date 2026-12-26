# 人类从 0 接手指南（surprise-triage-vla）

这份文档专门写给**从零接手本仓库或隔一段时间回来继续推进的人类**。按下面顺序读，5 分钟就能接上节奏并把现有代码从零跑通。

---

## 1. 一分钟看懂当前进度与最新交付物

- **项目目标**：冲刺机器学习/机器人顶会（**NeurIPS 2027** 预计 5 月截稿，或 **CoRL 2027** 预计 6 月截稿，按 ICML/NeurIPS 机理标准打磨）——**非平稳物理环境下的隐空间世界模型意外分诊与子空间定向自进化 VLA**。
- **核心痛点与解法（大白话）**：多任务机器人在现实里遇到视觉看不出来的物理变化（桌面变滑、物体变重、执行器偏转）或任务要求暗变时，护旧方法（大回放池、`EWC`）会把过时物理锁死改不动，而清库方法（`CAWM` 按时间清空回放池、全局重置）会把其他没变的老技能一锅端忘光。我们给机器人加上**手感变化（$\Delta\text{proprio}$）+ 物理/任务双通道分诊 + 轨迹正交基子空间选择性遗忘与定向秩一协方差重置**，做到只修坏掉的那一小块，不伤其他老本领。
- **当前进度**：**第 0 步（真文献查重 + 5080 上 SimVLA/SmolVLA 完整 400 回合 LIBERO 复现）和第 1 步（纯 CPU 2D 50 正式种子验证 + 机理显微镜实验）已全部完成**；现处于 **第 2 步复测阶段**——5080 已完成首轮 `SimVLA` `seed=0` 45 回合探针诊断（原始结果归档在 [results/probe_libero_simvla_seed0.json](results/probe_libero_simvla_seed0.json)），并在真实 3D 轨迹上验证了两大机制升级（跨任务不变纯本体感觉物理残差 + 无监督截断白化），已写入 [envs/libero_drift.py](envs/libero_drift.py) 并通过 18 项单测，准备在 5080 上跑第 2 轮 `seed=0` 验收复测。
- **最直接可用的结果**：
  - 5080 LIBERO 完整复现基线（4 套件 × 40 任务 × 10 回合 = 400 回合）：**SimVLA 377/400 (94.25%)**（Spatial 95 / Object 97 / Goal 93 / 10 长时程 92）、**SmolVLA 340/400 (85.0%)**（Spatial 86 / Object 91 / Goal 90 / 10 73）
  - 5080 首轮 `SimVLA` `seed=0` 探针与真实轨迹本地验证：[results/probe_libero_simvla_seed0_report.md](results/probe_libero_simvla_seed0_report.md)（实测 `SmolVLM-500M` 隐特征 960 维、峰值显存 3.16 GB；剥离视觉改用纯本体感觉后单步 `P4a vs Task B` AUC 从 `0.5898` 升至 **`0.9716`**，无监督 PCA 截断白化将同桌面两任务留出区分度提至 **`0.9836`**、选择比 **`9.42×`**）
  - 2025–2026 真文献查重表与基线定位：[docs/literature_check.md](docs/literature_check.md)
  - 50 正式种子验证数据：[results/formal_2d_1to50.json](results/formal_2d_1to50.json)（`Ours` P4a `0.71` / P5a `0.65` / P5a 额外唤醒 `0.2` / P4b `0.90` / P5b `0.68`，定理 1 全程 **0/650 违反**；对比 `Naive-Dream` P4a `0.09`、`EWC` P4a `0.10`、`CAWM` P5a `0.08` 且唤醒 `36.1`、`Global-Reset` P5a `0.15` 且唤醒 `34.9`，6 项锁定 Holm 主检验 5 项 $p = 0.0006$ 极显著）
  - 16 种子梦境/真机步数比机理数据：[results/diag_dream_ratio_1to16.json](results/diag_dream_ratio_1to16.json)（高梦境比 `D=140` 时 `Ours` P4a 升至 `1.00`，同时也诚实查明同步轻量更新下停梦相对不停梦无显著优势，真正核心驱动力是双通道分诊与轨迹正交基子空间定向遗忘）
- **已锁定算力分工**：
  - **16 GB RTX 5080**：主力跑 **SimVLA (0.58B/0.80B，94.25%)** LIBERO 全基线与消融 + **SmolVLA (450M，85.0%)** 跨骨干与 Meta-World 验证；
  - **24 GB RTX 4090**：补充 **OpenVLA-OFT (7B)** 或 **$\pi_0$ (3.3B)** 大底座跨骨干验证（冻结前向零量化直跑）；
  - **本机 8 GB RTX 4060**：纯 CPU 机理分析、代码调试与论文画图。

---

## 2. 主干链路与目录地图

核心数据/控制流按下面 5 步走：
1. **观测编码**（`envs/push2d_drift.py`）：把冻结视觉-语言场景特征与本体感觉变化量（$\Delta\text{proprio}$）映射到归一化隐状态 $z_t$（$\|z_t\|_2 \le 1$）。
2. **事前陌生度开关**（`src/latent_triage.py`）：行动前算 $\sigma_{\text{epi}}(z_t) = \sqrt{z_t^\top P_{t-1} z_t}$，超阈值切入谨慎探索，执行后做 Sherman-Morrison 精确更新。
3. **双通道意外分诊**（`src/latent_triage.py`）：真机执行一步后，用世界模型（`src/tiny_world_model.py`）同时算物理残差 $e_{\text{dyn}}$（含缓变磨损 CUSUM）与非对称任务欠收 $e_{\text{task}} = \max(0, \hat{r}_t - r_t)$。
4. **子空间定向修复**（`src/latent_triage.py`）：触发漂移时从近期轨迹提取 SVD 正交基 $Q$，沿 $Q$ 做定向秩一协方差膨胀，并按投影能量 $\|Q^\top \bar{z}_i\|_2^2$ 选择性衰减陈旧冲突样本（物理漂移同时衰减动力学与任务权重；任务漂移只衰减任务权重，不动动力学）。
5. **基准汇总与统计检验**（`benchmarks/bench_2d_cpu.py` + `src/stats_utils.py`）：从 P1→P2→P3 共享检查点分叉出 P4a→P5a 与 P4b→P5b，输出逐种子 JSON 与锁定 Holm-Bonferroni 主检验结果。

### 目录地图
- **根目录**：`human.md`（本文件）、[README.md](README.md)（速览）、[AGENTS.md](AGENTS.md)（给 AI 看的工程与统计红线）。
- **`docs/`**：[idea.md](docs/idea.md)（问题、完整数学规格与理论蓝图）、[literature_check.md](docs/literature_check.md)（11 篇 2024–2026 真文献查重与底座选型）、[roadmap.md](docs/roadmap.md)（五阶段进度）、[rsi_protocol.md](docs/rsi_protocol.md)（实验账本与停机协议）。
- **`src/`**：[latent_triage.py](src/latent_triage.py)（通用逆协方差、分诊器、正交基子空间回放池）、[tiny_world_model.py](src/tiny_world_model.py)（纯 NumPy 2 隐层 SiLU 世界模型与解析 BPTT 梦境微调）、[stats_utils.py](src/stats_utils.py)（精确符号翻转检验、Holm 校正、bootstrap CI、FGT/BWT）。
- **`envs/`**：[push2d_drift.py](envs/push2d_drift.py)（2D 连续物理双漂移环境）、[libero_drift.py](envs/libero_drift.py)（MuJoCo/LIBERO 隐蔽摩擦/质量/关节阻尼/重力/动作漂移包装器、跨任务不变本体感觉物理检测器 `ProprioKinematicsResidual` 与无监督截断白化器 `WhitenedSubspaceProjector`）。
- **`benchmarks/`**：[bench_2d_cpu.py](benchmarks/bench_2d_cpu.py)（2D 五阶段 9 主方法 + 4 消融 + 4 组机理显微镜）、[diag_dream_ratio.py](benchmarks/diag_dream_ratio.py)（梦境/真机步数比边界实验）。
- **`tests/`**：[test_latent_triage.py](tests/test_latent_triage.py)（10 项理论与梯度回归测试）、[test_libero_drift.py](tests/test_libero_drift.py)（8 项 MuJoCo 漂移、纯本体感觉分诊与截断白化单测）。
- **`results/`**：冻结的 2D 试跑、50 种子正式实验 JSON 以及 5080 首轮 `SimVLA` `seed=0` 探针诊断证据。
- **`paper/`**：[plot_style.py](paper/plot_style.py)（纯嵌入式 Type 1 Times 矢量图样式）。

---

## 3. 由浅入深的读码顺序（先读哪 3 个文件）

1. **[src/latent_triage.py](src/latent_triage.py)**：整个项目的通用数学核心，不依赖任何仿真器或神经网络框架，先读懂 `LatentSurpriseTriage` 和 `WeightedReplayBuffer` 就懂了 70% 主干。
2. **[envs/push2d_drift.py](envs/push2d_drift.py)**：看清隐蔽物理漂移、隐蔽目标漂移、特征重叠度 $\rho$ 与 $\Delta\text{proprio}$ 编码如何构造。
3. **[benchmarks/bench_2d_cpu.py](benchmarks/bench_2d_cpu.py)**：看 `MethodAgent` 的开关表与 `evaluate_single_seed`，一眼看懂 9 个方法如何从同一共享 P3 检查点公平分叉。
- 可先跳过的辅助代码：`src/tiny_world_model.py`（纯手写 NumPy MLP/Adam/BPTT 反向传播细节）、`src/stats_utils.py` 和 `paper/plot_style.py`（通用统计与画图工具）。

---

## 4. 关键概念/公式与代码对照表

| 论文概念 / 数学符号 | 代码位置与具体符号 |
| --- | --- |
| 事前陌生度 $\sigma_{\text{epi}}(z_t) = \sqrt{z_t^\top P_{t-1} z_t}$ | [src/latent_triage.py](src/latent_triage.py) $\to$ `LatentSurpriseTriage.epistemic_uncertainty` |
| Sherman-Morrison 逆协方差更新与对称化 | [src/latent_triage.py](src/latent_triage.py) $\to$ `LatentSurpriseTriage.sherman_morrison_update` |
| 轨迹 SVD 正交基 $Q$ 提取 | [src/latent_triage.py](src/latent_triage.py) $\to$ `LatentSurpriseTriage.extract_recent_subspace_basis` |
| 定向秩一协方差膨胀 $P \leftarrow P + \alpha_j u_j u_j^\top$ | [src/latent_triage.py](src/latent_triage.py) $\to$ `LatentSurpriseTriage.directional_rank1_inflate` |
| 物理残差 $e_{\text{dyn}}$ / 任务欠收 $e_{\text{task}}$ / 缓变 CUSUM | [src/latent_triage.py](src/latent_triage.py) $\to$ `LatentSurpriseTriage.triage_step` |
| 定理 1 椭圆势能与无 $\log T$ 迹双上界核验 | [src/latent_triage.py](src/latent_triage.py) $\to$ `LatentSurpriseTriage.theoretical_dual_bounds` |
| 子空间回放衰减 $\|Q^\top \bar{z}_i\|_2^2$（分离 `w_dyn`/`w_task`） | [src/latent_triage.py](src/latent_triage.py) $\to$ `WeightedReplayBuffer.apply_subspace_decay` |
| 梦境多步展开反向传播（Analytic BPTT） | [src/tiny_world_model.py](src/tiny_world_model.py) $\to$ `LatentWorldModelAndPolicy.dream_policy_step` |
| 跨任务不变 3D 物理残差（纯本体感觉） | [envs/libero_drift.py](envs/libero_drift.py) $\to$ `ProprioKinematicsResidual` |
| 3D 同桌面公共背景截断白化投影器 | [envs/libero_drift.py](envs/libero_drift.py) $\to$ `WhitenedSubspaceProjector` |
| 锁定 Holm-Bonferroni 主检验家族 | [benchmarks/bench_2d_cpu.py](benchmarks/bench_2d_cpu.py) $\to$ `LOCKED_HOLM_FAMILY` |

---

## 5. 零猜测跑通命令与常见排错

### 环境依赖（Windows PowerShell 5.1，Python 命令为 `py -3`）
仅需标准科学计算包：`numpy`、`pytest`（目前开发机为 Python 3.13 + numpy 2.4 + pytest 9.1，纯 CPU 零 GPU 即可跑通第 1 步全套）。

### 最小测试命令（预期：< 1 秒，18 passed）
```powershell
py -3 -B -m pytest tests/ -v
```
**跑对了应该看到**：18 项全部 `PASSED`，覆盖定理 1 双上界 0 违反、全局重置 $M(d-1)$ 下界、BPTT 有限差分精确梯度、指纹防覆盖、禁止试跑/正式混跑，以及 `envs/libero_drift.py` 的 MuJoCo 幂等物理漂移（含关节阻尼与重力负载）、纯本体感觉物理分诊与截断白化测试。

### 最小可运行试跑命令（预期：~40 秒，单种子 `seed=0`）
```powershell
py -3 -B benchmarks/bench_2d_cpu.py --seeds 0 --include-ablations --run-diagnostics --out results/tmp_pilot_check.json
```
**跑对了应该看到**：`Ours` 在 P4a/P5a/P4b/P5b 均衡在线、P5a 额外唤醒接近 `0`、`T1V = 0`（定理 1 零违反）、`e_dyn` 区分 P4a vs P4b 的 ROC-AUC 接近 `1.00`。

### 完整 50 正式种子复现命令（10 进程并行约 10 分钟）
```powershell
py -3 -B benchmarks/bench_2d_cpu.py --seeds 1..50 --include-ablations --run-diagnostics --workers 10 --out results/repro_2d_1to50.json
```

### 四个需要人类把关的拍板节点
| 阶段 | 状态 | 人类要检查并拍板什么 |
| --- | --- | --- |
| **第 0 步（文献查重与底座复现）** | 已完成 | 查重无撞车；5080 已复现 LIBERO 400 回合：**SimVLA 94.25%**（主力）+ **SmolVLA 85.0%**（跨骨干） |
| **第 1 步（2D 纯 CPU 50 种子验证）** | 已完成 | 痛点实锤、5/6 锁定主检验 $p = 0.0006$、定理 1 全程 0 违反；已明确停梦边界 |
| **第 2 步（LIBERO 信号探针，`seed=0`）** | **第 2 轮复测** | 首轮探针已查明双支路解耦与截断白化根因并升级 `envs/libero_drift.py`；在 5080 上复测关节阻尼/推拉摩擦掉分、严格同场景 P4b 分诊与指令 token 隔离度 |
| **第 3 步（LIBERO 冻结方案与检验家族）** | 待启动 | 批准 `seed=0` 全基线跑通与写死的 Holm 清单后，才在 5080/4090 上放行正式多种子 |

### 常见坑与四条不能踩的红线
- **常见坑**：若指定 `--out` 指向已有不同配置指纹的 JSON，脚本会故意报错退出以保护原始现场，换一个新文件名即可；Windows PowerShell 5.1 不支持 `&&`，串行命令用 `;` 配合 `$LASTEXITCODE`。
- **红线 1**：试跑种子 `0` 与正式种子 `1..N` 严禁混跑（脚本已内置硬拦）。
- **红线 2**：主检验家族开跑前写死在代码常量中，禁止跑完挑结果改名单；适应率、保持率与成本并列汇报。
- **红线 3**：所有外部文献必须核对原文 arXiv / 会议页面，禁止凭记忆编造引用。
- **红线 4**：匿名补充打包必须用 `py -3 -B` 禁写 `.pyc` 并做全量二进制路径扫描。

### 给新窗口 AI 的开场白
> 请先依次阅读 `AGENTS.md`、`human.md`、`docs/idea.md`、`docs/literature_check.md`、`docs/roadmap.md` 和 `docs/rsi_protocol.md`。当前已完成第 0 步（文献查重 + 5080 复现 LIBERO 400 回合：SimVLA 94.25%、SmolVLA 85.0%）、第 1 步（2D 50 种子验证）、第 2 步首轮 5080 `SimVLA` 诊断（已归档 `results/probe_libero_simvla_seed0.json`）以及 `envs/libero_drift.py` 3D 双支路解耦与白化升级，请继续推进第 2 步第 2 轮 `seed=0` 复测验收。
