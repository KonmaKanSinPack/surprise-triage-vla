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

- **第 0 步（查重与双卡定型）已完成**：核实 11 篇 2024–2026 前沿论文无直接撞车，锁定 **16G RTX 5080（SmolVLA 450M 主力双环境）+ 24G RTX 4090（OpenVLA-OFT 7B / $\pi_0$ 跨骨干）** 算力分工。
- **第 1 步（纯 CPU 2D 连续物理 50 正式种子验证）已完成**：9 项理论与回归测试全绿；50 个未见正式种子（650 次完整五阶段运行）上定理 1 双上界 **0 违反**，6 项锁定 Holm-Bonferroni 主检验 5 项达到 $p = 0.0006$ 极显著，并完成 16 种子梦境/真机步数比边界实验。
- **下一步**：启动 **第 2 步（LIBERO 隐蔽物理漂移环境 `envs/libero_drift.py` 与 `seed=0` 信号/重叠度探针）**。

## 目录与核心入口

- `docs/`：研究构想（[idea.md](docs/idea.md)）、真文献查重（[literature_check.md](docs/literature_check.md)）、路线图（[roadmap.md](docs/roadmap.md)）与实验协议（[rsi_protocol.md](docs/rsi_protocol.md)）
- `src/`：[latent_triage.py](src/latent_triage.py)（通用逆协方差、双通道分诊与正交基子空间回放池）、[tiny_world_model.py](src/tiny_world_model.py)（纯 NumPy 2 隐层 SiLU 世界模型与解析 BPTT）、[stats_utils.py](src/stats_utils.py)（精确符号翻转检验、Holm 校正、bootstrap CI、FGT/BWT）
- `envs/`：[push2d_drift.py](envs/push2d_drift.py)（2D 连续物理双漂移环境）；第 2 步将补充 LIBERO 漂移包装器
- `benchmarks/`：[bench_2d_cpu.py](benchmarks/bench_2d_cpu.py)（2D 五阶段多对手评测与 4 组机理显微镜）、[diag_dream_ratio.py](benchmarks/diag_dream_ratio.py)（梦境/真机步数比机理实验）
- `tests/`：[test_latent_triage.py](tests/test_latent_triage.py)（9 项理论双上界、全局下界、梯度差分与断点保护测试）
- `results/`：严格隔离落盘的试跑与正式冻结 JSON
- `paper/`：[plot_style.py](paper/plot_style.py)（纯嵌入式 Type 1 Times 矢量图样式）
