"""
隐空间世界模型意外分诊与子空间定向重置核心模块（严格对应 docs/idea.md 第 3、4 节）。

职责：实现独立于具体环境与底座模型的通用数学控制核心——
  1) 隐空间逆协方差维护（Sherman-Morrison 更新 + 事前陌生度开关）；
  2) 双通道非对称意外分诊器（物理动力学残差 e_dyn、缓变磨损 CUSUM、非对称任务欠收 e_task）；
  3) 定向秩一协方差膨胀、对照用全局均匀重置，以及定理 1 双上界在线自检；
  4) 支持动力学权重与任务权重分离的子空间回放衰减池（WeightedReplayBuffer）。
调用方：benchmarks/bench_2d_cpu.py、tests/test_latent_triage.py（后续 LIBERO 评测同样直接复用）。
不负责：具体仿真环境运行、神经网络前向/反向传播或实验汇总统计。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

TriageMode = Literal["NONE", "PHYSICS_DRIFT", "TASK_DRIFT"]
DecayTarget = Literal["both", "dyn_only", "task_only"]


@dataclass(frozen=True)
class TriageConfig:
    """
    分诊与子空间定向重置的通用超参数配置。

    各符号与 docs/idea.md 严格对应：
      - lam: 初始精度先验 lambda（>= 1e-3，对应 P_0 = lambda^{-1} I_d）
      - tau_epi: 事前陌生度阈值 tau_epi（> 0）
      - gamma_reset: 定向膨胀目标比例 gamma_reset in (0, 1]
      - gamma_tr: 轨迹时间衰减因子 gamma_tr in (0, 1]
      - gamma_rep: 冲突方向回放衰减底值 gamma_rep in (0, 1]
      - trace_len: 触发重置时回溯轨迹最大长度 L（>= 1）
    """

    latent_dim: int
    lam: float = 0.05
    tau_epi: float = 1.2
    gamma_reset: float = 0.85
    gamma_tr: float = 0.75
    gamma_rep: float = 0.08
    trace_len: int = 4
    # 双通道残差触发阈值与防噪声确认参数
    tau_dyn: float = 0.14
    tau_dyn_recover: float = 0.075
    tau_task: float = 0.35
    dyn_confirm_steps: int = 2
    task_confirm_steps: int = 2
    strong_dyn_mult: float = 1.65
    # 缓变磨损 CUSUM 监测参数（使用固定参考残差时最有效）
    cusum_baseline: float = 0.045
    cusum_slack: float = 0.025
    cusum_threshold: float = 0.45
    # 停梦重校准最少真实步数、恢复窗口与同通道重复重置冷却步数
    min_calib_steps: int = 12
    recover_window: int = 6
    reset_cooldown_steps: int = 15
    # 触发子空间衰减时，从近期轨迹提取的正交子空间最大秩与轨迹窗口长度
    subspace_window: int = 24
    subspace_max_rank: int = 8

    def validate(self) -> None:
        """校验全部数学前提（含定理 1 所需区间），非法输入时清晰报错且不改状态。"""
        if self.latent_dim < 1:
            raise ValueError(
                f"TriageConfig.validate 失败：latent_dim={self.latent_dim!r}，预期整数 >= 1；未初始化控制器。"
            )
        if not math.isfinite(self.lam) or self.lam < 1e-3:
            raise ValueError(
                f"TriageConfig.validate 失败：lam={self.lam!r}，预期有限实数 >= 1e-3（docs/idea.md 有效下界）；"
                "未初始化控制器。"
            )
        if not math.isfinite(self.tau_epi) or self.tau_epi <= 0.0:
            raise ValueError(
                f"TriageConfig.validate 失败：tau_epi={self.tau_epi!r}，预期有限正数 (> 0)；未初始化控制器。"
            )
        for name in ("gamma_reset", "gamma_tr", "gamma_rep"):
            val = getattr(self, name)
            if not math.isfinite(val) or not (0.0 < val <= 1.0):
                raise ValueError(
                    f"TriageConfig.validate 失败：{name}={val!r}，定理 1 与回放衰减要求其位于 (0, 1]；"
                    "请修正该超参；未初始化控制器。"
                )
        if self.trace_len < 1:
            raise ValueError(
                f"TriageConfig.validate 失败：trace_len={self.trace_len!r}，预期整数 >= 1；未初始化控制器。"
            )
        if self.tau_dyn <= 0.0 or self.tau_dyn_recover <= 0.0 or self.tau_task <= 0.0:
            raise ValueError(
                f"TriageConfig.validate 失败：tau_dyn={self.tau_dyn!r}, "
                f"tau_dyn_recover={self.tau_dyn_recover!r}, tau_task={self.tau_task!r}，预期均为正数；"
                "未初始化控制器。"
            )
        if self.tau_dyn_recover >= self.tau_dyn:
            raise ValueError(
                f"TriageConfig.validate 失败：tau_dyn_recover={self.tau_dyn_recover!r} 必须小于 "
                f"tau_dyn={self.tau_dyn!r}，否则恢复条件失去滞回防抖效果；未初始化控制器。"
            )
        if self.dyn_confirm_steps < 1 or self.task_confirm_steps < 1 or self.min_calib_steps < 1 or self.recover_window < 1:
            raise ValueError(
                "TriageConfig.validate 失败：步数类参数（dyn_confirm_steps, task_confirm_steps, "
                "min_calib_steps, recover_window）均须 >= 1；未初始化控制器。"
            )


@dataclass(frozen=True)
class InflateDirection:
    """单步定向秩一膨胀记录：(单位方向 u_j, 衰减权重 eta_j, 实际膨胀系数 alpha_j)。"""

    u: np.ndarray
    eta: float
    alpha: float


@dataclass(frozen=True)
class TriageDecision:
    """单步真实交互后的分诊决策输出。"""

    mode: TriageMode
    dreaming_paused: bool
    triggered_reset: bool
    e_dyn: float
    e_task: float
    cusum_dyn: float
    reason: str


class LatentSurpriseTriage:
    """
    通用隐空间逆协方差与双通道意外分诊控制器。

    数学状态与更新顺序（与 docs/idea.md 一一对应）：
      1. 行动前调用 epistemic_uncertainty(z_t) 判断是否超过 tau_epi；
      2. 真实交互后调用 sherman_morrison_update(z_t) 更新逆协方差 P_t；
      3. 计算 (e_dyn, e_task) 调用 triage_step(...) 判断是否触发通道 A（物理漂移）或通道 B（任务漂移）；
      4. 触发漂移时由调用方（或内置辅助方法）执行 directional_rank1_inflate(...) 并同步衰减回放池。
    """

    def __init__(self, config: TriageConfig) -> None:
        config.validate()
        self.cfg = config
        self.d = int(config.latent_dim)
        # 初始逆协方差矩阵 P_0 = lambda^{-1} I_d
        self.P: np.ndarray = np.eye(self.d, dtype=np.float64) / float(config.lam)

        # 精确账本计数（与定理 1 严格对齐）
        self.n_sm_updates: int = 0
        self.n_epi_triggers: int = 0
        self.n_resets: int = 0
        self.n_physics_triggers: int = 0
        self.n_task_triggers: int = 0
        self.step_index: int = 0

        # 分诊状态机变量
        self.dreaming_paused: bool = False
        self._calib_steps_since_pause: int = 0
        self._recent_dyn_errors: Deque[float] = deque(maxlen=config.recover_window)
        self._recent_states: Deque[np.ndarray] = deque(maxlen=max(config.trace_len, config.subspace_window))
        self._dyn_streak: int = 0
        self._task_streak: int = 0
        self._cusum_dyn: float = 0.0
        self._last_physics_reset_step: int = -10**9
        self._last_task_reset_step: int = -10**9

    def _validate_z(self, z: np.ndarray, op_name: str, check_norm: bool = True) -> np.ndarray:
        arr = np.asarray(z, dtype=np.float64)
        if arr.shape != (self.d,) or not np.all(np.isfinite(arr)):
            raise ValueError(
                f"LatentSurpriseTriage.{op_name} 失败：特征向量 z 形状为 {arr.shape}（或含非有限值），"
                f"预期形状 ({self.d},) 的有限向量；未修改矩阵 P。"
            )
        if check_norm:
            norm = float(np.linalg.norm(arr))
            if norm > 1.0 + 1e-6:
                raise ValueError(
                    f"LatentSurpriseTriage.{op_name} 失败：||z||_2 = {norm:.6f} 超过单位球上界 1.0；"
                    "定理 1 要求特征先归一化满足 ||z||_2 <= 1；未修改矩阵 P。"
                )
        return arr

    def quadratic_form(self, z: np.ndarray, check_norm: bool = True) -> float:
        """计算二次型 q(z) = z^T P z（即陌生度平方 sigma_epi(z)^2）。"""
        vec = self._validate_z(z, "quadratic_form", check_norm=check_norm)
        q = float(vec @ self.P @ vec)
        # 浮点极小负误差夹紧到 0
        return max(0.0, q)

    def epistemic_uncertainty(self, z: np.ndarray, check_norm: bool = True) -> float:
        """事前陌生度开关指标 sigma_epi(z_t) = sqrt(z_t^T P_{t-1} z_t)。"""
        return math.sqrt(self.quadratic_form(z, check_norm=check_norm))

    def is_epistemic_high(self, z: np.ndarray, check_norm: bool = True) -> bool:
        """判断当前状态是否超过事前陌生度阈值 tau_epi。"""
        return self.epistemic_uncertainty(z, check_norm=check_norm) > self.cfg.tau_epi

    def sherman_morrison_update(self, z: np.ndarray) -> Tuple[float, bool]:
        """
        执行一步精确的 O(d^2) Sherman-Morrison 逆协方差更新并做数值对称化：
            P_t = P_{t-1} - (P_{t-1} z z^T P_{t-1}) / (1 + z^T P_{t-1} z)
            P_t <- 0.5 * (P_t + P_t^T)

        返回 (更新前陌生度 sigma_before, 本步是否超过 tau_epi 并计入 N_epi)。
        重要：只有在真正执行本次 SM 更新时才递增 n_epi_triggers，确保与定理 1 前提一致。
        """
        vec = self._validate_z(z, "sherman_morrison_update", check_norm=True)
        pz = self.P @ vec
        q = max(0.0, float(vec @ pz))
        sigma_before = math.sqrt(q)
        triggered = sigma_before > self.cfg.tau_epi

        denom = 1.0 + q
        p_new = self.P - np.outer(pz, pz) / denom
        # 数值对称化防止长期迭代后浮点漂移破坏对称正定性
        self.P = 0.5 * (p_new + p_new.T)

        self.n_sm_updates += 1
        if triggered:
            self.n_epi_triggers += 1
        self._recent_states.append(vec.copy())
        return sigma_before, triggered

    def extract_recent_subspace_basis(
        self,
        recent_zs: Optional[Sequence[np.ndarray]] = None,
        energy_tol: float = 1e-2,
    ) -> np.ndarray:
        """
        从近期触发意外的一段轨迹状态中提取标准正交子空间基 Q（形状 d x r，r <= subspace_max_rank）。

        为什么要取轨迹正交基而非单步向量：
          真实控制中单个任务分布在一个多维局部子空间（覆盖该任务下不同位姿与速度）；
          只用单步方向 u_j 做点积平方只能衰减该单一位姿附近样本，遗漏同任务其他位姿的陈旧样本；
          而对近期轨迹做奇异值分解得到正交基 Q，其投影能量 ||Q^T bar_z||_2^2 既能覆盖整个漂移任务流形，
          又对任何与该任务正交的老任务严格保持 ||Q^T bar_z_old||_2^2 = 0（零连带扰动）。
        """
        if recent_zs is None:
            raw_list = list(reversed(self._recent_states))[: self.cfg.subspace_window]
        else:
            raw_list = list(recent_zs)[: self.cfg.subspace_window]

        valid = []
        for raw_z in raw_list:
            vec = self._validate_z(raw_z, "extract_recent_subspace_basis", check_norm=False)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                valid.append(vec / norm)
        if not valid:
            return np.zeros((self.d, 0), dtype=np.float64)

        mat = np.stack(valid, axis=1)  # (d, k)
        u_svd, s_vals, _ = np.linalg.svd(mat, full_matrices=False)
        if len(s_vals) == 0 or s_vals[0] <= 1e-12:
            return np.zeros((self.d, 0), dtype=np.float64)
        # 仅保留显著奇异方向，并限制最大秩不超过 subspace_max_rank
        keep = s_vals >= (energy_tol * s_vals[0])
        r = min(int(np.sum(keep)), self.cfg.subspace_max_rank)
        return u_svd[:, :r].copy()

    def directional_rank1_inflate(
        self,
        recent_zs: Optional[Sequence[np.ndarray]] = None,
    ) -> List[InflateDirection]:
        """
        子空间定向秩一协方差膨胀（严格对应 docs/idea.md 第 3.2.3 节）：
          1. 取最近 L' <= L 步触发意外的状态（从最新 j=0 往前回溯）；
          2. 跳过零向量（||z||_2 <= 1e-12），其余归一化得单位方向 u_j = z_{t_j} / ||z_{t_j}||_2；
          3. 计算衰减权重 eta_j = gamma_tr^j 与膨胀系数 alpha_j = max(0, eta_j * gamma_reset / lam - u_j^T P u_j)；
          4. 顺序执行 P <- P + alpha_j u_j u_j^T 并对称化。

        副作用：修改 self.P 并将 self.n_resets 加 1（当传入列表非空且含有效非零向量时）。
        """
        if recent_zs is None:
            # 内部队列尾端是最新的状态，逆序使 j=0 对应最近一步
            ordered = list(reversed(self._recent_states))[: self.cfg.trace_len]
        else:
            ordered = list(recent_zs)[: self.cfg.trace_len]

        applied: List[InflateDirection] = []
        for j, raw_z in enumerate(ordered):
            vec = self._validate_z(raw_z, "directional_rank1_inflate", check_norm=False)
            norm = float(np.linalg.norm(vec))
            # 防除零：遇到全零状态安全跳过
            if norm <= 1e-12:
                continue
            u = vec / norm
            eta = float(self.cfg.gamma_tr ** j)
            current_q = max(0.0, float(u @ self.P @ u))
            target_q = eta * self.cfg.gamma_reset / self.cfg.lam
            alpha = max(0.0, target_q - current_q)
            if alpha > 0.0:
                p_new = self.P + alpha * np.outer(u, u)
                self.P = 0.5 * (p_new + p_new.T)
            applied.append(InflateDirection(u=u, eta=eta, alpha=alpha))

        if applied:
            self.n_resets += 1
        return applied

    def global_uniform_reset(self, gamma: float = 1.0) -> None:
        """
        对照组专用：协方差空间全局均匀重置 P <- (1 - gamma) P + (gamma / lam) I_d。
        对应定理 1 中的全局重置下界对象（gamma in (0, 1]）。
        """
        if not math.isfinite(gamma) or not (0.0 < gamma <= 1.0):
            raise ValueError(
                f"LatentSurpriseTriage.global_uniform_reset 失败：gamma={gamma!r}，"
                "预期位于 (0, 1]；未修改矩阵 P。"
            )
        p_new = (1.0 - gamma) * self.P + (gamma / self.cfg.lam) * np.eye(self.d, dtype=np.float64)
        self.P = 0.5 * (p_new + p_new.T)
        self.n_resets += 1

    def triage_step(
        self,
        e_dyn: float,
        e_task: float,
        e_dyn_ref: Optional[float] = None,
        allow_task_channel: bool = True,
        allow_dyn_channel: bool = True,
    ) -> TriageDecision:
        """
        双通道非对称意外分诊状态机：
          - 通道 A（物理漂移）：监测单步动力学残差 e_dyn 与缓变磨损 CUSUM；
            触发后立刻暂停梦境微调（dreaming_paused=True），等待局部 e_dyn 回落至恢复阈值后再放行；
          - 通道 B（任务漂移）：仅在物理通道正常且未停梦时，由非对称任务欠收 e_task = max(0, r_hat - r) 触发，
            不暂停也不重置世界模型动力学。
        """
        if not (math.isfinite(e_dyn) and math.isfinite(e_task)):
            raise ValueError(
                f"LatentSurpriseTriage.triage_step 失败：收到非有限残差 e_dyn={e_dyn!r}, e_task={e_task!r}；"
                "未更新分诊状态。"
            )
        if e_dyn < 0.0:
            raise ValueError(
                f"LatentSurpriseTriage.triage_step 失败：物理动力学残差 e_dyn={e_dyn!r} 不能为负（它是 L2 范数）；"
                "未更新分诊状态。"
            )

        self.step_index += 1
        e_task_pos = max(0.0, float(e_task))
        self._recent_dyn_errors.append(float(e_dyn))

        # 更新缓变磨损单边 CUSUM（优先用固定参考预测器残差，避免在线更新把缓变偷偷吸收）
        ref_val = float(e_dyn if e_dyn_ref is None else e_dyn_ref)
        if allow_dyn_channel:
            self._cusum_dyn = max(
                0.0,
                self._cusum_dyn + (ref_val - (self.cfg.cusum_baseline + self.cfg.cusum_slack)),
            )

        # 若当前正处于物理停梦校准期，专心收集新样本校准，不再重复触发重置以免洗掉刚采集的新数据
        if self.dreaming_paused:
            self._calib_steps_since_pause += 1
            if (
                self._calib_steps_since_pause >= self.cfg.min_calib_steps
                and len(self._recent_dyn_errors) >= self.cfg.recover_window
                and float(np.mean(self._recent_dyn_errors)) <= self.cfg.tau_dyn_recover
            ):
                self.dreaming_paused = False
                self._calib_steps_since_pause = 0
                self._dyn_streak = 0
                self._cusum_dyn = 0.0
                # 从重校准恢复时刻起算冷却期，防止刚恢复做梦进入新位姿区就立刻误触二次清库
                self._last_physics_reset_step = self.step_index
                return TriageDecision(
                    mode="NONE",
                    dreaming_paused=False,
                    triggered_reset=False,
                    e_dyn=float(e_dyn),
                    e_task=e_task_pos,
                    cusum_dyn=self._cusum_dyn,
                    reason="physics_recalibrated_resume_dream",
                )
            return TriageDecision(
                mode="PHYSICS_DRIFT",
                dreaming_paused=True,
                triggered_reset=False,
                e_dyn=float(e_dyn),
                e_task=e_task_pos,
                cusum_dyn=self._cusum_dyn,
                reason="physics_recalibrating",
            )

        # 通道 A：物理动力学漂移检测（强单步突刺、连续超标或缓变 CUSUM 越线）
        if allow_dyn_channel:
            if e_dyn > self.cfg.tau_dyn:
                self._dyn_streak += 1
            else:
                self._dyn_streak = 0

            strong_spike = e_dyn > self.cfg.strong_dyn_mult * self.cfg.tau_dyn
            streak_hit = self._dyn_streak >= self.cfg.dyn_confirm_steps
            cusum_hit = self._cusum_dyn > self.cfg.cusum_threshold

            if strong_spike or streak_hit or cusum_hit:
                was_paused = self.dreaming_paused
                self.dreaming_paused = True
                if not was_paused:
                    self._calib_steps_since_pause = 0
                # 冷却期保护：单次漂移不每步都反复膨胀，防止重置次数 M 无意义膨胀
                can_reset = (self.step_index - self._last_physics_reset_step) >= self.cfg.reset_cooldown_steps
                if can_reset:
                    self._last_physics_reset_step = self.step_index
                    self.n_physics_triggers += 1
                    self._cusum_dyn = 0.0
                    self._dyn_streak = 0
                    self._task_streak = 0
                trigger_tag = "cusum" if cusum_hit and not (strong_spike or streak_hit) else "e_dyn"
                return TriageDecision(
                    mode="PHYSICS_DRIFT",
                    dreaming_paused=True,
                    triggered_reset=can_reset,
                    e_dyn=float(e_dyn),
                    e_task=e_task_pos,
                    cusum_dyn=self._cusum_dyn,
                    reason=f"physics_drift_via_{trigger_tag}",
                )

        # 通道 B：物理平稳且未停梦时，检查非对称任务欠收残差
        if allow_task_channel and not self.dreaming_paused:
            if e_task_pos > self.cfg.tau_task:
                self._task_streak += 1
            else:
                self._task_streak = 0

            if self._task_streak >= self.cfg.task_confirm_steps:
                can_reset = (self.step_index - self._last_task_reset_step) >= self.cfg.reset_cooldown_steps
                if can_reset:
                    self._last_task_reset_step = self.step_index
                    self.n_task_triggers += 1
                    self._task_streak = 0
                return TriageDecision(
                    mode="TASK_DRIFT",
                    dreaming_paused=False,
                    triggered_reset=can_reset,
                    e_dyn=float(e_dyn),
                    e_task=e_task_pos,
                    cusum_dyn=self._cusum_dyn,
                    reason="task_underperformance_physics_stable",
                )

        return TriageDecision(
            mode="NONE",
            dreaming_paused=self.dreaming_paused,
            triggered_reset=False,
            e_dyn=float(e_dyn),
            e_task=e_task_pos,
            cusum_dyn=self._cusum_dyn,
            reason="nominal",
        )

    def theoretical_dual_bounds(self, total_steps: Optional[int] = None) -> Dict[str, float]:
        """
        按 docs/idea.md 定理 1 实时计算椭圆势能上界与无 log(T) 迹上界，用于 0 违反自动核验。

        参数 total_steps: SM 总步数 T（默认取当前累计的 n_sm_updates，至少为 1）。
        """
        t_steps = max(1, self.n_sm_updates if total_steps is None else int(total_steps))
        d = float(self.d)
        lam = float(self.cfg.lam)
        tau2 = float(self.cfg.tau_epi ** 2)
        m_resets = float(self.n_resets)
        l_len = float(self.cfg.trace_len)

        # 上界 1：椭圆势能行列式上界
        log_det_bound = (
            d * math.log(1.0 + t_steps / (d * lam))
            + m_resets * l_len * math.log(1.0 + t_steps / lam)
        ) / math.log(1.0 + tau2)

        # 上界 2：不含 log(T) 的迹上界
        geom_sum = sum(self.cfg.gamma_tr ** j for j in range(self.cfg.trace_len))
        trace_bound = ((1.0 + tau2) / (lam * (tau2 ** 2))) * (
            d + m_resets * self.cfg.gamma_reset * geom_sum
        )

        min_bound = min(log_det_bound, trace_bound)
        return {
            "n_epi": float(self.n_epi_triggers),
            "n_sm_updates": float(self.n_sm_updates),
            "n_resets": float(self.n_resets),
            "log_det_bound": float(log_det_bound),
            "trace_bound": float(trace_bound),
            "min_bound": float(min_bound),
            "satisfied": float(1.0 if self.n_epi_triggers <= min_bound + 1e-9 else 0.0),
        }


class WeightedReplayBuffer:
    """
    支持动力学权重 (w_dyn) 与任务/策略权重 (w_task) 分离管理的子空间加权回放池。

    为什么把两套权重分开：
      - 当 P4a 物理漂移发生时，旧样本的动力学转移和旧策略回报都已过时，沿冲突方向衰减 w_dyn 与 w_task；
      - 当 P4b 任务规则漂移发生时，底层物理转移依然准确，因此保持 w_dyn 原封不动，仅对冲突方向衰减 w_task！
    """

    def __init__(self, latent_dim: int, action_dim: int, capacity: int = 4000, min_weight: float = 1e-4) -> None:
        if capacity < 1 or latent_dim < 1 or action_dim < 1:
            raise ValueError(
                f"WeightedReplayBuffer.__init__ 失败：capacity={capacity!r}, latent_dim={latent_dim!r}, "
                f"action_dim={action_dim!r}，预期均为正整数；未创建回放池。"
            )
        self.d = int(latent_dim)
        self.da = int(action_dim)
        self.capacity = int(capacity)
        self.min_weight = float(min_weight)

        self.z = np.zeros((self.capacity, self.d), dtype=np.float64)
        self.bar_z = np.zeros((self.capacity, self.d), dtype=np.float64)
        self.a = np.zeros((self.capacity, self.da), dtype=np.float64)
        self.z_next = np.zeros((self.capacity, self.d), dtype=np.float64)
        self.r = np.zeros(self.capacity, dtype=np.float64)
        self.w_dyn = np.zeros(self.capacity, dtype=np.float64)
        self.w_task = np.zeros(self.capacity, dtype=np.float64)
        self.task_tags: List[str] = [""] * self.capacity

        self.size: int = 0
        self.ptr: int = 0

    def add(
        self,
        z: np.ndarray,
        a: np.ndarray,
        z_next: np.ndarray,
        r: float,
        task_tag: str = "",
        init_weight: float = 1.0,
    ) -> None:
        """写入一条真实交互转移样本，预存单位方向 bar_z = z / ||z||_2 以加速子空间衰减。"""
        idx = self.ptr
        z_arr = np.asarray(z, dtype=np.float64)
        norm = float(np.linalg.norm(z_arr))
        bar = (z_arr / norm) if norm > 1e-12 else np.zeros(self.d, dtype=np.float64)

        self.z[idx] = z_arr
        self.bar_z[idx] = bar
        self.a[idx] = np.asarray(a, dtype=np.float64)
        self.z_next[idx] = np.asarray(z_next, dtype=np.float64)
        self.r[idx] = float(r)
        self.w_dyn[idx] = float(init_weight)
        self.w_task[idx] = float(init_weight)
        self.task_tags[idx] = str(task_tag)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def apply_subspace_decay(
        self,
        directions: Sequence[InflateDirection],
        gamma_rep: float,
        target: DecayTarget = "both",
        subspace_basis: Optional[np.ndarray] = None,
    ) -> float:
        """
        子空间加权回放衰减：
          - 若提供正交子空间基 Q（形状 d x r），按精确子空间投影能量
            s_i = min(1, ||Q^T bar_z_i||_2^2) 衰减：
              w_i <- w_i * (1 - (1 - gamma_rep) * s_i)；
          - 否则回退到沿给定方向列表的最大时间加权投影：
            s_i = min(1, max_j eta_j (bar_z_i^T u_j)^2)。

        两种形式对任何正交老任务样本均严格满足 s_i = 0（权重 100% 保持不动）。
        """
        if not (0.0 < gamma_rep <= 1.0):
            raise ValueError(
                f"WeightedReplayBuffer.apply_subspace_decay 失败：gamma_rep={gamma_rep!r}，预期位于 (0, 1]；"
                "未修改回放权重。"
            )
        if self.size == 0:
            return 1.0

        bars = self.bar_z[: self.size]  # (N, d)
        if subspace_basis is not None and subspace_basis.shape[1] > 0:
            proj = bars @ subspace_basis  # (N, r)
            align = np.sum(proj * proj, axis=1)
        elif directions:
            align = np.zeros(self.size, dtype=np.float64)
            for item in directions:
                cos_sq = (bars @ item.u) ** 2
                align = np.maximum(align, item.eta * cos_sq)
        else:
            return 1.0

        capped = np.minimum(1.0, align)
        factors = 1.0 - (1.0 - gamma_rep) * capped

        if target in ("both", "dyn_only"):
            self.w_dyn[: self.size] = np.maximum(self.min_weight, self.w_dyn[: self.size] * factors)
        if target in ("both", "task_only"):
            self.w_task[: self.size] = np.maximum(self.min_weight, self.w_task[: self.size] * factors)
        return float(np.mean(factors))

    def uniform_decay(self, factor: float, target: DecayTarget = "both") -> None:
        """对照组用：对池内全部样本做不分方向的均匀衰减（按时间一刀切）。"""
        if not (0.0 <= factor <= 1.0):
            raise ValueError(
                f"WeightedReplayBuffer.uniform_decay 失败：factor={factor!r}，预期位于 [0, 1]；未修改回放权重。"
            )
        if self.size == 0:
            return
        if target in ("both", "dyn_only"):
            self.w_dyn[: self.size] = np.maximum(self.min_weight, self.w_dyn[: self.size] * factor)
        if target in ("both", "task_only"):
            self.w_task[: self.size] = np.maximum(self.min_weight, self.w_task[: self.size] * factor)

    def flush_all(self) -> None:
        """对照组用（CAWM-Style）：清空全部历史回放池数据。"""
        self.size = 0
        self.ptr = 0

    def sample_weighted(
        self,
        batch_size: int,
        rng: np.random.Generator,
        weight_kind: Literal["dyn", "task", "uniform"] = "dyn",
    ) -> Optional[Dict[str, np.ndarray]]:
        """按指定权重分布采样一个小批量用于在线微调。"""
        if self.size == 0:
            return None
        n = self.size
        k = min(int(batch_size), n)
        if weight_kind == "uniform":
            idx = rng.integers(0, n, size=k)
        else:
            raw_w = self.w_dyn[:n] if weight_kind == "dyn" else self.w_task[:n]
            total = float(np.sum(raw_w))
            if total <= 1e-12:
                idx = rng.integers(0, n, size=k)
            else:
                probs = raw_w / total
                idx = rng.choice(n, size=k, replace=True, p=probs)
        return {
            "z": self.z[idx],
            "a": self.a[idx],
            "z_next": self.z_next[idx],
            "r": self.r[idx],
            "w_dyn": self.w_dyn[idx],
            "w_task": self.w_task[idx],
        }
