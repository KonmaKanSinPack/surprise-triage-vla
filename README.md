# surprise-triage-vla

非平稳物理环境下的**隐空间世界模型意外分诊与子空间定向自进化 VLA**（*Surprise-Triage Latent World Models and Subspace-Localized Self-Evolving VLAs under Non-Stationary Physics*）研究仓库。

## 新对话 / 零上下文接手顺序

首次接手本仓库请按顺序阅读以下文档即可完整进入状态：

1. [human.md](human.md) — 人类从 0 接手指南（现状、拍板节点、目录地图与开场白）
2. [AGENTS.md](AGENTS.md) — 项目工程纪律、统计红线与协作约定
3. [docs/idea.md](docs/idea.md) — 核心科学问题、完整数学公式规格、理论蓝图与双漂移五阶段评测设计
4. [docs/roadmap.md](docs/roadmap.md) — 当前进度快照、第 0 步到第 4 步的详细执行路线与阶段验收标准
5. [docs/rsi_protocol.md](docs/rsi_protocol.md) — 实验计时、调用/交互账本与中断停机协议

## 当前进度（立项起步）

- 本地仓库骨架已初始化，远端已指向 `https://github.com/KonmaKanSinPack/surprise-triage-vla.git`（代理连通后运行 `git push -u origin main` 即可完成首次推送）。
- **推荐第一步**：按 [docs/roadmap.md](docs/roadmap.md) 启动 **第 0 步（2025–2026 真实文献核查与 GPU/LIBERO 环境检查）**，随后立刻进入 **第 1 步（纯 CPU 2D 连续物理最小可证伪原型）**。

## 目录与已有复用模块

- `docs/`：研究构想（[idea.md](docs/idea.md)）、路线图（[roadmap.md](docs/roadmap.md)）与实验协议（[rsi_protocol.md](docs/rsi_protocol.md)）
- `src/`：核心算法目录，已预置 [stats_utils.py](src/stats_utils.py)（精确符号翻转检验、Holm 校正、bootstrap 置信区间、FGT/BWT）
- `envs/`：2D 连续物理漂移环境与 LIBERO / ManiSkill 物理漂移包装器（待建）
- `benchmarks/`：双漂移五阶段评测脚本、6 类强对照组与账本（待建）
- `tests/`：理论双上界、分诊准确性、防遗忘与断点恢复测试（待建）
- `paper/`：论文源码与自动核验工具，已预置 [plot_style.py](paper/plot_style.py)（纯嵌入式 Type 1 Times 矢量图样式）
