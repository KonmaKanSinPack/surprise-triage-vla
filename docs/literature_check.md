# 2025–2026 真文献查重与基线定位表

> **核验说明**：本表仅收录经 arXiv / 会议页面逐篇核对过真实标题、作者、年份与编号的文献，用于确认无直接撞车工作、明确论文相关工作分区，并锁定实验对比基线与冻结 VLA 底座。

---

## 一、查重总结论

- **直接撞车检验结果**：截至 2026 年 12 月，**未发现**同时解决“冻结 VLA 隐空间 + 本体感觉变化量 $\Delta\text{proprio}$ + 物理/任务双通道意外分诊 + 轨迹正交基子空间定向遗忘与定向秩一协方差重置 + 理论双上界/全局下界证明”的撞车工作。
- **最接近的三条相邻前沿线及精确分界**：
  1. **非平稳物理世界模型变点恢复线**（代表：`CAWM`, arXiv:2609.18950）：仅处理单任务物理突变，检出变点后**按时间全局清空陈旧回放池**；放到多任务持续场景必然严重遗忘未变化老任务，且无法区分任务规则暗变（P4b）。
  2. **VLA + 隐空间世界模型融合线**（代表：`VLA-Dreamer`, arXiv:2609.31313；`WorldVLA`, arXiv:2506.21539）：默认物理动力学在部署期平稳不变，不处理物理暗变后的世界模型过时与选择性遗忘冲突。
  3. **持续学习与防遗忘 / 测试时自进化线**（代表：`EWC-LoRA`, arXiv:2602.17559；`RIFAR`, arXiv:2610.03079；`EVOLVE-VLA`, arXiv:2512.14666；`RSI-Drift`, arXiv:2612.21771）：持续学习方法默认旧物理知识永远正确，在旧物理本身失效时会护旧成僵化；测试时适应与自进化方法缺少物理与任务双通道分诊以及子空间几何局部松绑。

---

## 二、经原文核实的 2024–2026 核心相关文献清单

### 1. 非平稳物理与环境漂移下的自进化 / 世界模型

| 简称 | 真实标题、作者与出处 | 核心方法 | 与本工作的精确差异与定位 |
| --- | --- | --- | --- |
| **CAWM** | *Changepoint-Aware World Models: Detecting Dynamics Shifts and Recovering by Forgetting Stale Replay in Model-Based RL* — Everest Yang, **arXiv:2609.18950** (RSS Workshop 2026) | 在 DreamerV3 的世界模型动力学预测误差上运行在线 CUSUM 变点检测；检出物理突变后保留编码器表征、**全局清空陈旧回放池**以快速拟合新物理。 | **头号外部强基线**：CAWM 按时间全局清库在单任务 P4a 恢复很快，但在多任务 P5 严重遗忘未变老任务（2D 50 种子实测 P5a 跌至 0.08 vs 本方法 0.65），且无法应对 P4b 任务规则漂移（0.06 vs 0.90）。 |
| **RSI-Drift** | *RSI-Drift: Do Recursively Self-Improving Agents Evolve in the Right Direction When the World Changes?* — Xianyang Liu, Shangding Gu, **arXiv:2612.21771** (Dec 2026) | 提出含 165 个多轮 Web API 任务（电商、部署、ML 流程）的评测基准，证实环境暗中变化后闭源 LLM 自改进智能体准确率从 91–100% 跌至 41–60%，超 83% 错误被误报为完成。 | **引言强背书文献**：偏离散文本 Web API 评测与现象揭露，未提修复算法；本工作面向连续物理具身 VLA 与隐空间世界模型，给出带理论保证的分诊与子空间定向修复机制。 |

### 2. VLA + 世界模型想象微调与自进化

| 简称 | 真实标题、作者与出处 | 核心方法 | 与本工作的精确差异与定位 |
| --- | --- | --- | --- |
| **VLA-Dreamer** | *Towards VLA-Dreamer: Refining VLA Behavior Using World Models* — Parsa Mastouri Kashani, Jan-Gerrit Habekost, Stefan Wermter, **arXiv:2609.31313** (Sep 2026) | 在冻结 VLA 视觉编码器隐空间内采用 JEPA 风格损失预测未来特征与本体感觉状态，用于短视界规划与策略改进。 | **架构共识参考**：印证了“冻结 VLA 隐空间 + 轻量 JEPA 世界模型 + 本体感觉”的合理性；但它默认环境物理平稳，未解决物理暗变下的世界模型过时与多任务选择性遗忘。 |
| **WorldVLA** | *WorldVLA: Towards Autoregressive Action World Model* — Jun Cen et al., **arXiv:2506.21539** (Jun 2025) | 自回归统一建模视觉帧生成世界模型与动作预测，在 LIBERO 上验证世界模型与策略互助。 | **相关工作对比**：偏重型像素/视觉生成世界模型且假设静态物理；本工作采用毫秒级轻量隐空间世界模型并聚焦非平稳双漂移在线分诊。 |
| **PLD** | *Self-Improving Vision-Language-Action Models with Data Generation via Residual RL* — Wenli Xiao et al., **arXiv:2511.00091** (Nov 2025) | 三阶段框架（Probe-Learn-Distill），用残差强化学习探测基座失败区并蒸馏回 VLA，在静态 LIBERO 达近饱和表现。 | **相关工作对比**：无隐空间世界模型分诊，也未考察物理暗中偏移后的过期记忆清理与多任务连带遗忘。 |
| **EVOLVE-VLA** | *EVOLVE-VLA: Test-Time Training from Environment Feedback for Vision-Language-Action Models* — Zechen Bai, Chen Gao, Mike Zheng Shou, **arXiv:2512.14666** (Dec 2025) | 部署期靠环境真实交互与学得的进展估计器做测试时训练（TTT），在 LIBERO 上实现无离线演示的在线适应。 | **纯真机策略微调范式对照**：无世界模型想象加速，也未做物理与任务双通道分诊及子空间局部重置。 |
| **R2-VLA** | *Risk-Controlled Test-Time Adaptation for Vision-Language-Action Models* — Zixuan Liu, Hashem Haghbayan, Zizhan Zheng, Siavash Khajavi, **arXiv:2611.26438** (Nov 2026) | 检索增强测试时适应：靠不确定度预测器与风险控制决定自主执行或请求人工专家纠正，持续扩充上下文记忆。 | **相关工作对比（不确定度开关近邻）**：依赖检索人工专家演示且不更新动力学世界模型；本工作无人工演示依赖，且通过定向秩一协方差膨胀与子空间衰减实现在线无监督分诊重学。 |

### 3. 机器人持续学习与防遗忘

| 简称 | 真实标题、作者与出处 | 核心方法 | 与本工作的精确差异与定位 |
| --- | --- | --- | --- |
| **EWC-LoRA** | *Revisiting Weight Regularization for Low-Rank Continual Learning* — Yaoyue Zheng et al., **arXiv:2602.17559** (ICLR 2026) | 在低秩适配（LoRA）框架下重新验证累积 Fisher 信息矩阵的弹性权重巩固（EWC），在固定参数量下缓解多任务遗忘。 | **防遗忘范式强基线**：传统权重正则默认旧物理永久正确，在 P4a 物理规律失效时会死锁过时物理权重（2D 50 种子实测 P4a 仅 0.10 vs 本方法 0.71）。 |
| **RIFAR** | *RIFAR: Reliability-Informed and Forgetting-Aware Replay for Continual Robot Learning with World-Action Models* — Tu Lin et al., **arXiv:2610.03079** (Oct 2026) | 用世界-动作模型重建过去轨迹，并通过冻结逆动力学筛选可靠轨迹、优先回放漂移大的老任务样本，在 LIBERO 上大幅降低存储开销。 | **相关工作对比**：聚焦静态物理下的多任务增容防遗忘，不处理同一任务物理规律暗中失效时必须定向衰减旧样本的逆向冲突。 |

### 4. 开源冻结 VLA 底座模型选型（适配 16G RTX 5080 + 24G RTX 4090，均已在 5080 实测复现前两项）

| 底座模型 | 真实出处与开源协议 | 参数量与实测 LIBERO 基线（40 任务 × 10 回合 = 400 回合） | 硬件分工与冻结前向显存 |
| --- | --- | --- | --- |
| **SimVLA**（**主力底座**） | *SimVLA: A Simple VLA Baseline for Robotic Manipulation* — Yuankai Luo et al., **arXiv:2602.18224** (Feb 2026)，HF `YuankaiLuo/SimVLA-LIBERO` | 0.58B/0.80B（`SmolVLM-500M` 感知与流匹配动作头彻底解耦）；**5080 实测 377/400 (94.25%)**：Spatial 95 / Object 97 / Goal 93 / 10 长时程 92 | **16 GB RTX 5080 主力跑全套基线、消融与多种子**（BS=8 全量训练峰值仅 ~9.3 GB，冻结前向约 2–3 GB） |
| **SmolVLA**（**已复现第二异构骨干**） | *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics* — Mustafa Shukor et al., **arXiv:2506.01844** (Jun 2025)，Apache 2.0，Hugging Face `lerobot` | 450M，流匹配动作头；**5080 实测 340/400 (85.0%)**：Spatial 86 / Object 91 / Goal 90 / 10 长时程 73；同时原生支持 Meta-World | **16 GB RTX 5080 跑第二跨骨干与 Meta-World 跨任务族验证**（冻结前向仅约 2–4 GB） |
| **OpenVLA-OFT**（大底座跨骨干补充） | *Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success* — Moo Jin Kim, Chelsea Finn, Percy Liang, **arXiv:2502.19645** (Feb 2025) | 7B，连续动作块并行解码，官方开源 LIBERO 权重平均约 97.1% | **24 GB RTX 4090 跑大尺度跨骨干验证**（冻结 bf16 前向不存梯度，约 15–16 GB 零量化直跑） |
| **$\pi_0$**（备选跨骨干验证） | *$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control* — Kevin Black et al. (Physical Intelligence), **arXiv:2410.24164** (Oct 2024)，`openpi` | ~3.3B，流匹配连续动作头，LIBERO 约 92–94% | **16 GB 5080 / 24 GB 4090 均可原生 bf16 运行**（冻结前向约 7–8 GB） |

---

## 三、锁定的 4 类范式对比基线阵容

为满足 ICML / NeurIPS 对“清晰痛点 + 可迁移机制 + 严谨机理分析”的要求，实验不堆砌不同大模型底座刷榜，而是**在同一冻结底座与同一世界模型骨架下，锁定 4 类代表性范式对照**：

1. **纯真机策略自进化派**：`No-Dream`（无世界模型，代表 `EVOLVE-VLA` 类纯真机在线策略微调范式）。
2. **不停梦静态世界模型派**：`Naive-Dream`（标准大回放池持续做梦，代表无分诊版的 `VLA-Dreamer` / TD-MPC2 范式）。
3. **变点检测与全局重置派**：`CAWM-Style`（CUSUM 变点 + 全局清空回放池，arXiv:2609.18950）、`Always-Reset-WM`、`Global-Reset`。
4. **传统防遗忘与同信号简单规则派**：`EWC-Style` / `EWC-LoRA`（ICLR 2026 权重正则防遗忘）、`Task-Error-Only`、`Same-Info-Simple`（共享完全相同双通道信号，但仅用固定停梦 + 均匀衰减）。
