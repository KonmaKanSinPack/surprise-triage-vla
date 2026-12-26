# surprise-triage-vla

非平稳物理环境下的**隐空间世界模型意外分诊与子空间定向自进化 VLA**（*Surprise-Triage Latent World Models and Subspace-Localized Self-Evolving VLAs under Non-Stationary Physics*）研究仓库。

## 新对话 / 零上下文接手顺序

首次接手本仓库请按顺序阅读以下文档即可完整进入状态：

1. [human.md](human.md) — 人类从 0 接手指南（现状、读码顺序、公式对照、零猜测复现命令与拍板节点）
2. [AGENTS.md](AGENTS.md) — 项目工程纪律、统计红线与协作约定
3. [docs/idea.md](docs/idea.md) — 核心科学问题、完整数学公式规格、理论蓝图与双漂移五阶段评测设计
4. [docs/literature_check.md](docs/literature_check.md) — 2024–2026 原文核实真文献查重表、4 类范式基线与双卡底座选型
5. [docs/roadmap.md](docs/roadmap.md) — 当前进度快照、五阶段执行路线与验收标准
6. [docs/rsi_protocol.md](docs/rsi_protocol.md) — 实验计时、调用/交互账本与中断停机协议

## 当前进度

- **第 0 步（查重与 5080 双底座完整复现）已完成**：核实 12 篇 2024–2026 前沿论文无直接撞车；已在 **16G RTX 5080** 上完整复现 LIBERO 4 套件 × 40 任务 × 10 回合（各 400 回合）评测：**SimVLA 377/400 (94.25%)**（锁定为主力底座）、**SmolVLA 340/400 (85.0%)**（现成第二跨骨干），后期 24G 4090 可补 **OpenVLA-OFT (7B)**。
- **第 1 步（纯 CPU 2D 连续物理 50 正式种子验证）已完成**：18 项理论与工程测试全绿；50 个未见正式种子（650 次完整五阶段运行）上定理 1 双上界 **0 违反**，6 项锁定 Holm-Bonferroni 主检验 5 项达到 $p = 0.0006$ 极显著，并完成 16 种子梦境/真机步数比边界实验。
- **第 2 步（第 2 轮 `seed=0` 验收复测中）**：已完成 5080 首轮 `SimVLA` 45 回合诊断（归档于 [results/probe_libero_simvla_seed0.json](results/probe_libero_simvla_seed0.json)），并在真实轨迹上验证**纯本体感觉跨任务物理残差**（单步 `P4a vs Task B` 达 `0.9716`）与**无监督截断白化**（同桌面两任务留出 AUC 达 `0.9836`），已升级至 [envs/libero_drift.py](envs/libero_drift.py)。

## 目录与核心入口

- `docs/`：研究构想（[idea.md](docs/idea.md)）、真文献查重（[literature_check.md](docs/literature_check.md)）、路线图（[roadmap.md](docs/roadmap.md)）与实验协议（[rsi_protocol.md](docs/rsi_protocol.md)）
- `src/`：[latent_triage.py](src/latent_triage.py)（通用逆协方差、双通道分诊与正交基子空间回放池）、[tiny_world_model.py](src/tiny_world_model.py)（纯 NumPy 2 隐层 SiLU 世界模型与解析 BPTT）、[stats_utils.py](src/stats_utils.py)（精确符号翻转检验、Holm 校正、bootstrap CI、FGT/BWT）
- `envs/`：[push2d_drift.py](envs/push2d_drift.py)（2D 连续物理双漂移环境）、[libero_drift.py](envs/libero_drift.py)（MuJoCo/LIBERO 隐蔽摩擦/质量/关节阻尼/重力/动作漂移包装器、跨任务不变本体感觉物理检测器与无监督截断白化投影器）
- `benchmarks/`：[bench_2d_cpu.py](benchmarks/bench_2d_cpu.py)（2D 五阶段多对手评测与 4 组机理显微镜）、[diag_dream_ratio.py](benchmarks/diag_dream_ratio.py)（梦境/真机步数比机理实验）
- `tests/`：[test_latent_triage.py](tests/test_latent_triage.py) 与 [test_libero_drift.py](tests/test_libero_drift.py)（18 项理论、梯度、MuJoCo 漂移与 3D 几何单测）
- `results/`：严格隔离落盘的试跑与正式冻结 JSON
- `paper/`：[plot_style.py](paper/plot_style.py)（纯嵌入式 Type 1 Times 矢量图样式）
