"""
2D 连续物理双漂移五阶段基准与机理显微镜实验（纯 CPU，零 GPU）。

职责：
  1) 在同一套轻量可微隐空间世界模型（2 隐层 SiLU MLP）与策略底座上，公平对比 Ours 与 8 个强基线
     （No-Dream / Naive-Dream / Always-Reset-WM / Task-Error-Only / Global-Reset /
      CAWM-Style / EWC-Style / Same-Info-Simple）及 4 个单变量消融；
  2) 对 P1->P2->P3 阶段行为完全一致的世界模型方法，从同一份共享 P3 检查点分叉进入
     P4a->P5a（隐蔽物理突变）、P4b->P5b（隐蔽任务漂移）与 P4a_wear（缓变磨损），彻底消除预漂移随机干扰；
  3) 运行开跑前写死的固定 Holm-Bonferroni 主检验家族与定理 1 双上界 0 违反校验；
  4) 提供 4 组 ICML/NeurIPS 机理显微镜诊断（过期做梦毒害相变、双通道 ROC-AUC、
     维度 d 扩展下界、特征重叠度 rho 边界）。
调用方：命令行运行 `py -3 benchmarks/bench_2d_cpu.py --help`。
不负责：3D LIBERO 渲染或论文 PDF 编译。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# 允许直接从仓库根目录以 `py -3 benchmarks/bench_2d_cpu.py` 启动
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from envs.push2d_drift import PhysicsParams, Push2DDriftEnv
from src.latent_triage import InflateDirection, LatentSurpriseTriage, TriageConfig, WeightedReplayBuffer
from src.stats_utils import (
    bootstrap_mean_ci,
    compute_adaptation_speed,
    compute_forgetting_and_bwt,
    holm_adjust,
    paired_sign_flip_pvalue,
)
from src.tiny_world_model import LatentWorldModelAndPolicy


# 开跑前写死的固定主检验家族（严禁跑完后动态增删检验项！）
LOCKED_HOLM_FAMILY: Tuple[Tuple[str, str, str, str], ...] = (
    ("H1_p4a_sr_vs_naive_dream", "Ours", "Naive-Dream", "p4a_late_sr"),
    ("H2_p4b_sr_vs_always_reset_wm", "Ours", "Always-Reset-WM", "p4b_late_sr"),
    ("H3_p5a_epi_vs_global_reset", "Ours", "Global-Reset", "p5a_epi_triggers"),
    ("H4_p5a_sr_vs_cawm", "Ours", "CAWM-Style", "p5a_sr"),
    ("H5_p4a_sr_vs_ewc", "Ours", "EWC-Style", "p4a_late_sr"),
    ("H6_p5a_sr_vs_same_info", "Ours", "Same-Info-Simple", "p5a_sr"),
)

MAIN_METHODS: Tuple[str, ...] = (
    "Ours",
    "No-Dream",
    "Naive-Dream",
    "Always-Reset-WM",
    "Task-Error-Only",
    "Global-Reset",
    "CAWM-Style",
    "EWC-Style",
    "Same-Info-Simple",
)

ABLATION_METHODS: Tuple[str, ...] = (
    "Abl-No-DeltaProprio",
    "Abl-No-Pause-Dream",
    "Abl-Inflate-Only",
    "Abl-Global-Only",
)

# 与 Ours 拥有完全一致的 P1->P2->P3 学习逻辑、可共享 P3 检查点的方法集合
SHARED_PREDRIFT_METHODS = {
    "Ours",
    "Naive-Dream",
    "Always-Reset-WM",
    "Task-Error-Only",
    "Global-Reset",
    "CAWM-Style",
    "EWC-Style",
    "Same-Info-Simple",
    "Abl-No-Pause-Dream",
    "Abl-Inflate-Only",
    "Abl-Global-Only",
}


@dataclass(frozen=True)
class BenchConfig:
    """2D 基准全局冻结配置，参与配置指纹计算防止混跑污染。"""

    latent_dim: int = 16
    task_overlap: float = 0.0
    max_steps_per_ep: int = 15
    # 各阶段局数设置
    ep_p1: int = 18
    ep_p2: int = 20
    ep_p3: int = 6
    warmup_ep_new_task: int = 3
    ep_p4a: int = 18
    ep_p5a: int = 8
    ep_p4b: int = 18
    ep_p5b: int = 8
    ep_wear: int = 18
    # 在线学习与梦境设置
    wm_updates_per_ep: int = 28
    rew_updates_per_ep: int = 32
    dream_updates_per_ep: int = 20
    awr_updates_per_ep: int = 22
    dream_horizon: int = 4
    dream_gamma: float = 0.92
    batch_size: int = 64
    # 控制器与 EWC 超参
    lam: float = 0.05
    tau_epi: float = 0.42
    gamma_reset: float = 0.85
    gamma_tr: float = 0.75
    gamma_rep: float = 0.03
    trace_len: int = 6
    tau_dyn: float = 0.16
    tau_dyn_recover: float = 0.095
    tau_task: float = 0.40
    ewc_lambda: float = 90.0
    same_info_pause_steps: int = 30

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


def _make_triage_config(bcfg: BenchConfig) -> TriageConfig:
    return TriageConfig(
        latent_dim=bcfg.latent_dim,
        lam=bcfg.lam,
        tau_epi=bcfg.tau_epi,
        gamma_reset=bcfg.gamma_reset,
        gamma_tr=bcfg.gamma_tr,
        gamma_rep=bcfg.gamma_rep,
        trace_len=bcfg.trace_len,
        tau_dyn=bcfg.tau_dyn,
        tau_dyn_recover=bcfg.tau_dyn_recover,
        tau_task=bcfg.tau_task,
        dyn_confirm_steps=2,
        task_confirm_steps=2,
        strong_dyn_mult=2.80,
        cusum_baseline=0.055,
        cusum_slack=0.035,
        cusum_threshold=0.45,
        min_calib_steps=16,
        recover_window=6,
        reset_cooldown_steps=45,
    )


class MethodAgent:
    """
    统一智能体封装：通过清晰的配置开关实例化 Ours、8 个外部/机制对照与 4 个单变量消融，
    确保所有对比方法共享完全相同的网络容量、优化器和交互预算。
    """

    def __init__(self, method_name: str, bcfg: BenchConfig, seed: int) -> None:
        self.bcfg = bcfg
        self.rng = np.random.default_rng(seed * 1009 + 17)
        self.model = LatentWorldModelAndPolicy(
            latent_dim=bcfg.latent_dim,
            action_dim=2,
            wm_hidden=64,
            rew_hidden=48,
            pol_hidden=48,
            lr_wm=5e-3,
            lr_rew=5e-3,
            lr_pol=3.5e-3,
            seed=seed * 1009 + 31,
        )
        self.triage = LatentSurpriseTriage(_make_triage_config(bcfg))
        self.buffer = WeightedReplayBuffer(latent_dim=bcfg.latent_dim, action_dim=2, capacity=4500, min_weight=1e-4)
        self.ref_dyn_net = None

        self._fixed_pause_left: int = 0
        self._cawm_cusum: float = 0.0
        self._cawm_paused_steps: int = 0
        self._cawm_cooldown: int = 0
        self._ou_noise: np.ndarray = np.zeros(2, dtype=np.float64)

        self.phase_physics_triggers: int = 0
        self.phase_task_triggers: int = 0
        self.phase_dream_paused_steps: int = 0
        self.phase_wm_resets: int = 0
        self.phase_epi_triggers: int = 0

        self.configure_method(method_name)

    def configure_method(self, method_name: str) -> None:
        """切换方法对应的机制开关（用于从同一份共享 P3 检查点公平分叉为各个方法）。"""
        self.method_name = method_name
        self.use_dream = method_name != "No-Dream"
        self.use_triage = method_name not in ("Naive-Dream", "EWC-Style")
        self.allow_dyn_channel = method_name not in ("Task-Error-Only",)
        self.allow_task_channel = method_name not in ("CAWM-Style",)
        self.pause_dream_on_phys = method_name not in ("Naive-Dream", "EWC-Style", "Task-Error-Only", "Abl-No-Pause-Dream")
        self.use_subspace_inflate = method_name in (
            "Ours",
            "No-Dream",
            "Task-Error-Only",
            "Abl-No-DeltaProprio",
            "Abl-No-Pause-Dream",
            "Abl-Inflate-Only",
        )
        self.use_global_inflate = method_name in ("Global-Reset", "Always-Reset-WM", "CAWM-Style", "Abl-Global-Only")
        self.use_subspace_replay = method_name in (
            "Ours",
            "No-Dream",
            "Task-Error-Only",
            "Abl-No-DeltaProprio",
            "Abl-No-Pause-Dream",
            "Abl-Global-Only",
        )
        self.use_uniform_replay_decay = method_name in ("Global-Reset", "Same-Info-Simple", "Abl-Inflate-Only")
        self.use_cawm_flush = method_name == "CAWM-Style"
        self.use_always_reset_wm = method_name == "Always-Reset-WM"
        self.use_ewc = method_name == "EWC-Style"
        self.use_fixed_pause = method_name == "Same-Info-Simple"

    def clone(self) -> "MethodAgent":
        return copy.deepcopy(self)

    def reset_phase_counters(self) -> None:
        self.phase_physics_triggers = 0
        self.phase_task_triggers = 0
        self.phase_dream_paused_steps = 0
        self.phase_wm_resets = 0
        self.phase_epi_triggers = 0

    def reset_episode_noise(self) -> None:
        """每局开始重置 OU 相关探索状态，保证探索轨迹能平滑覆盖桌面各象限。"""
        self._ou_noise = self.rng.normal(0.0, 0.72, size=2)

    def freeze_reference_and_optional_ewc(self) -> None:
        """在 P3 结束分叉进 P4 前调用：冻结参考动力学头，并为 EWC 对照计算对角 Fisher 锚点。"""
        self.ref_dyn_net = self.model.dyn_net.clone()
        if self.use_ewc and self.buffer.size >= 32:
            n = min(self.buffer.size, 400)
            idx = self.rng.choice(self.buffer.size, size=n, replace=False)
            z_s = self.buffer.z[idx]
            a_s = self.buffer.a[idx]
            zn_s = self.buffer.z_next[idx]
            r_s = self.buffer.r[idx]
            za_s = np.concatenate([z_s, a_s], axis=1)
            self.model.dyn_net.consolidate_ewc(za_s, zn_s - z_s, ewc_lambda=self.bcfg.ewc_lambda)
            r_state_s = r_s.reshape(-1, 1) + 0.06 * np.sum(a_s * a_s, axis=1, keepdims=True)
            self.model.rew_net.consolidate_ewc(zn_s, r_state_s, ewc_lambda=self.bcfg.ewc_lambda)
            pol_target = self.model.pol_net.forward(z_s)
            self.model.pol_net.consolidate_ewc(z_s, pol_target, ewc_lambda=self.bcfg.ewc_lambda)

    def is_dream_paused_now(self) -> bool:
        if not self.use_dream:
            return True
        if self.use_fixed_pause:
            return self._fixed_pause_left > 0
        if self.use_cawm_flush:
            return self._cawm_paused_steps > 0
        if not self.pause_dream_on_phys:
            return False
        return self.triage.dreaming_paused

    def select_action(self, z: np.ndarray, eval_mode: bool = False) -> Tuple[np.ndarray, bool]:
        """根据事前陌生度与当前停梦状态选动作（熟悉区低噪快策略，陌生/校准区平滑探索）。"""
        epi_high = self.triage.is_epistemic_high(z)
        base_a = self.model.act(z)
        if eval_mode:
            return np.clip(base_a, -1.0, 1.0), epi_high

        self._ou_noise = 0.78 * self._ou_noise + self.rng.normal(0.0, 0.35, size=2)
        if self.is_dream_paused_now() and self.use_dream:
            a = np.clip(0.15 * base_a + self._ou_noise, -0.95, 0.95)
        elif epi_high:
            a = np.clip(0.25 * base_a + self._ou_noise, -1.0, 1.0)
        else:
            a = np.clip(base_a + 0.12 * self._ou_noise, -1.0, 1.0)
        return a, epi_high

    def observe_transition(
        self,
        z: np.ndarray,
        a: np.ndarray,
        z_next: np.ndarray,
        r: float,
        task_tag: str,
        enable_triage: bool = True,
    ) -> Tuple[float, float]:
        """观测单步真实转移，计算双通道残差、更新逆协方差并执行对应分诊动作。"""
        z_next_hat, r_hat = self.model.predict_next(z, a)
        e_dyn = float(np.linalg.norm(z_next - z_next_hat))
        e_task = max(0.0, float(r_hat - r))

        e_dyn_ref: Optional[float] = None
        if self.ref_dyn_net is not None:
            za = np.concatenate([z.reshape(1, -1), a.reshape(1, -1)], axis=1)
            z_ref_next = z + self.ref_dyn_net.forward(za)[0]
            e_dyn_ref = float(np.linalg.norm(z_next - z_ref_next))

        sigma_before, epi_triggered = self.triage.sherman_morrison_update(z)
        if epi_triggered:
            self.phase_epi_triggers += 1

        if self._fixed_pause_left > 0:
            self._fixed_pause_left -= 1
        if self._cawm_paused_steps > 0:
            self._cawm_paused_steps -= 1
        if self._cawm_cooldown > 0:
            self._cawm_cooldown -= 1

        # 外部强对手 CAWM-Style：基于 e_dyn 的在线 CUSUM 变点检测 + 全局清空陈旧回放池
        # 清空后给予 60 步（4 局）重拟合不应期，公平避免反复删掉新采集的样本
        if enable_triage and self.use_cawm_flush:
            if self._cawm_cooldown == 0:
                ref_err = e_dyn if e_dyn_ref is None else max(e_dyn, e_dyn_ref)
                self._cawm_cusum = max(0.0, self._cawm_cusum + (ref_err - (0.055 + 0.035)))
                if e_dyn > self.bcfg.tau_dyn * 1.45 or self._cawm_cusum > 0.45:
                    self.buffer.flush_all()
                    self.triage.global_uniform_reset(gamma=self.bcfg.gamma_reset)
                    self._cawm_paused_steps = 30
                    self._cawm_cooldown = 75
                    self._cawm_cusum = 0.0
                    self.phase_physics_triggers += 1
                    self.phase_wm_resets += 1

        # 通用双通道分诊分支
        elif enable_triage and self.use_triage:
            dec = self.triage.triage_step(
                e_dyn=e_dyn,
                e_task=e_task,
                e_dyn_ref=e_dyn_ref,
                allow_task_channel=self.allow_task_channel,
                allow_dyn_channel=self.allow_dyn_channel,
            )
            if dec.reason == "physics_recalibrated_resume_dream" and self.ref_dyn_net is not None:
                # 完成一次物理重校准并恢复做梦后，刷新固定参考预测器快照，避免陈旧参考持续误报
                self.ref_dyn_net = self.model.dyn_net.clone()
            if dec.mode == "PHYSICS_DRIFT" and dec.triggered_reset:
                self.phase_physics_triggers += 1
                self.phase_wm_resets += 1
                # Same-Info-Simple：仅在未处于固定停梦期时启动一次固定停梦，避免死锁反复续杯
                if self.use_fixed_pause and self._fixed_pause_left == 0:
                    self._fixed_pause_left = self.bcfg.same_info_pause_steps
                self._apply_drift_reset(is_physics=True)

            elif dec.mode == "TASK_DRIFT" and dec.triggered_reset:
                self.phase_task_triggers += 1
                if self.use_always_reset_wm:
                    self.triage.dreaming_paused = True
                    self.triage._calib_steps_since_pause = 0
                    self.phase_wm_resets += 1
                    self.model.dyn_net.reset_weights(self.rng)
                    self._apply_drift_reset(is_physics=True)
                else:
                    self._apply_drift_reset(is_physics=False)

        if self.is_dream_paused_now():
            self.phase_dream_paused_steps += 1

        # 写入新转移样本：对启用定向子空间回放的方法，按自身事前陌生度 sigma_epi 赋予自然的优先权重，
        # 防止新漂移样本在回放池里被大量已学熟的老任务样本按数量淹没（不使用任何任务标签！）
        if self.use_subspace_replay and self.ref_dyn_net is not None:
            init_w = 1.0 + 6.0 * min(3.5, max(0.0, sigma_before - 0.4 * self.bcfg.tau_epi))
        else:
            init_w = 1.0
        self.buffer.add(z, a, z_next, r, task_tag=task_tag, init_weight=init_w)
        return e_dyn, e_task

    def _apply_drift_reset(self, is_physics: bool) -> None:
        """按方法配置执行协方差膨胀与回放衰减（定向膨胀与子空间衰减共享同一正交基 Q，定理 1 严格成立）。"""
        decay_target = "both" if is_physics else "task_only"
        need_subspace = self.use_subspace_inflate or self.use_subspace_replay
        sub_basis = self.triage.extract_recent_subspace_basis() if need_subspace else None

        if self.use_subspace_inflate:
            if sub_basis is not None and sub_basis.shape[1] > 0:
                basis_cols = [sub_basis[:, k] for k in range(min(self.bcfg.trace_len, sub_basis.shape[1]))]
                dirs = self.triage.directional_rank1_inflate(recent_zs=basis_cols)
            else:
                dirs = self.triage.directional_rank1_inflate()
        elif self.use_global_inflate:
            ordered = list(reversed(self.triage._recent_states))[: self.bcfg.trace_len]
            dirs = []
            for j, raw_z in enumerate(ordered):
                norm = float(np.linalg.norm(raw_z))
                if norm > 1e-12:
                    dirs.append(InflateDirection(u=raw_z / norm, eta=self.bcfg.gamma_tr ** j, alpha=0.0))
            self.triage.global_uniform_reset(gamma=self.bcfg.gamma_reset)
        else:
            dirs = []

        if self.use_subspace_replay and (dirs or (sub_basis is not None and sub_basis.shape[1] > 0)):
            self.buffer.apply_subspace_decay(
                dirs,
                gamma_rep=self.bcfg.gamma_rep,
                target=decay_target,
                subspace_basis=sub_basis,
            )
        elif self.use_uniform_replay_decay:
            self.buffer.uniform_decay(factor=0.18, target=decay_target)
        elif self.use_always_reset_wm:
            self.buffer.uniform_decay(factor=0.12, target="both")

    def _sample_batch(self, batch_size: int, weight_kind: str, recent_ratio: float = 0.0) -> Optional[Dict[str, np.ndarray]]:
        """按方法自身回放权重采样（仅在预漂移新任务建库期统一混入少量近期样本）。"""
        if self.buffer.size == 0:
            return None
        if recent_ratio > 0.0 and self.buffer.size > 60:
            n_recent = max(1, int(batch_size * recent_ratio))
            n_pool = batch_size - n_recent
            pool_b = self.buffer.sample_weighted(n_pool, self.rng, weight_kind=weight_kind)
            n = self.buffer.size
            win = min(60, n)
            recent_idx = np.array([(self.buffer.ptr - 1 - k) % n for k in range(win)], dtype=np.int64)
            pick = self.rng.choice(recent_idx, size=n_recent, replace=True)
            assert pool_b is not None
            return {
                "z": np.concatenate([pool_b["z"], self.buffer.z[pick]], axis=0),
                "a": np.concatenate([pool_b["a"], self.buffer.a[pick]], axis=0),
                "z_next": np.concatenate([pool_b["z_next"], self.buffer.z_next[pick]], axis=0),
                "r": np.concatenate([pool_b["r"], self.buffer.r[pick]], axis=0),
            }
        return self.buffer.sample_weighted(batch_size, self.rng, weight_kind=weight_kind)

    def end_of_episode_update(self, warmup_wm_only: bool = False, recent_ratio: float = 0.0) -> None:
        """
        每局结束后的在线微调（真实 Dyna 交错顺序）：
          - 非预热且未停梦时，先用当前世界模型做前半程梦境更新（若物理已漂移而未停梦，
            会直接暴露过期世界模型毒害策略的真实效应），再更新动力学与奖励头，再做后半程梦境更新；
          - 停梦校准期间完全禁止梦境，集中预算校准动力学模型并只做轻量无模型 AWR。
        """
        if self.buffer.size < 16:
            return
        bs = self.bcfg.batch_size
        wk_dyn = "uniform" if self.method_name in ("Naive-Dream", "EWC-Style") else "dyn"
        wk_task = "uniform" if self.method_name in ("Naive-Dream", "EWC-Style") else "task"

        dream_allowed = (not warmup_wm_only) and self.use_dream and (not self.is_dream_paused_now())
        half_dream = self.bcfg.dream_updates_per_ep // 2

        # 1. 前半程梦境微调（使用当前世界模型）
        if dream_allowed:
            for _ in range(half_dream):
                batch = self._sample_batch(bs, weight_kind=wk_task, recent_ratio=recent_ratio)
                if batch is not None:
                    self.model.dream_policy_step(
                        batch["z"],
                        horizon=self.bcfg.dream_horizon,
                        gamma=self.bcfg.dream_gamma,
                    )

        # 2. 更新动力学头与奖励头
        for _ in range(self.bcfg.wm_updates_per_ep):
            batch = self._sample_batch(bs, weight_kind=wk_dyn, recent_ratio=recent_ratio)
            if batch is not None:
                self.model.update_dynamics(batch["z"], batch["a"], batch["z_next"])

        for _ in range(self.bcfg.rew_updates_per_ep):
            batch = self._sample_batch(bs, weight_kind=wk_task, recent_ratio=recent_ratio)
            if batch is not None:
                self.model.update_reward(batch["z_next"], batch["a"], batch["r"])

        # 3. 后半程梦境微调，或无模型 AWR
        if dream_allowed:
            for _ in range(self.bcfg.dream_updates_per_ep - half_dream):
                batch = self._sample_batch(bs, weight_kind=wk_task, recent_ratio=recent_ratio)
                if batch is not None:
                    self.model.dream_policy_step(
                        batch["z"],
                        horizon=self.bcfg.dream_horizon,
                        gamma=self.bcfg.dream_gamma,
                    )
        elif not warmup_wm_only:
            n_awr = self.bcfg.awr_updates_per_ep if not self.use_dream else max(4, self.bcfg.awr_updates_per_ep // 4)
            for _ in range(n_awr):
                batch = self._sample_batch(bs, weight_kind=wk_task, recent_ratio=recent_ratio)
                if batch is not None:
                    self.model.awr_policy_step(batch["z"], batch["a"], batch["r"], beta=2.2)


def run_phase(
    env: Push2DDriftEnv,
    agent: MethodAgent,
    task_id: str,
    n_episodes: int,
    enable_triage: bool = True,
    eval_only: bool = False,
    warmup_ep: int = 0,
    recent_ratio: float = 0.0,
    gradual_wear_per_ep: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """在指定任务工位连续运行 n_episodes 局，返回逐局成功率、回报、残差与分诊统计。"""
    agent.reset_phase_counters()
    ep_successes: List[bool] = []
    ep_returns: List[float] = []
    ep_final_dists: List[float] = []
    all_e_dyn: List[float] = []
    all_e_task: List[float] = []

    for ep in range(n_episodes):
        if gradual_wear_per_ep is not None and ep > 0:
            env.apply_gradual_wear(task_id, **gradual_wear_per_ep)

        z, _ = env.reset(task_id=task_id)
        agent.reset_episode_noise()
        ep_ret = 0.0
        final_dist = 9.9
        final_ok = False
        for _ in range(env.max_steps):
            a, _ = agent.select_action(z, eval_mode=eval_only)
            z_next, r, done, info = env.step(a)
            ep_ret += r
            final_dist = float(info["dist_to_goal"])
            final_ok = bool(info["success"])
            if not eval_only:
                ed, et = agent.observe_transition(z, a, z_next, r, task_tag=task_id, enable_triage=enable_triage)
                all_e_dyn.append(ed)
                all_e_task.append(et)
            else:
                _, epi_trig = agent.triage.sherman_morrison_update(z)
                if epi_trig:
                    agent.phase_epi_triggers += 1
            z = z_next
            if done:
                break

        if not eval_only:
            agent.end_of_episode_update(warmup_wm_only=(ep < warmup_ep), recent_ratio=recent_ratio)

        ep_successes.append(final_ok)
        ep_returns.append(round(ep_ret, 4))
        ep_final_dists.append(round(final_dist, 4))

    tail = max(1, min(6, n_episodes // 2 if n_episodes >= 6 else n_episodes))
    early = max(1, min(6, n_episodes))
    return {
        "n_episodes": n_episodes,
        "overall_sr": round(float(np.mean(ep_successes)), 4),
        "early_sr": round(float(np.mean(ep_successes[:early])), 4),
        "late_sr": round(float(np.mean(ep_successes[-tail:])), 4),
        "mean_return": round(float(np.mean(ep_returns)), 4),
        "early_return": round(float(np.mean(ep_returns[:early])), 4),
        "late_return": round(float(np.mean(ep_returns[-tail:])), 4),
        "mean_final_dist": round(float(np.mean(ep_final_dists)), 4),
        "adapt_speed_ep": compute_adaptation_speed(ep_successes, consecutive_target=2),
        "ep_successes": ep_successes,
        "mean_e_dyn": round(float(np.mean(all_e_dyn)), 5) if all_e_dyn else 0.0,
        "mean_e_task": round(float(np.mean(all_e_task)), 5) if all_e_task else 0.0,
        "physics_triggers": agent.phase_physics_triggers,
        "task_triggers": agent.phase_task_triggers,
        "wm_resets": agent.phase_wm_resets,
        "dream_paused_steps": agent.phase_dream_paused_steps,
        "epi_triggers": agent.phase_epi_triggers,
    }


def build_predrift_checkpoint(
    base_method: str,
    seed: int,
    bcfg: BenchConfig,
) -> Tuple[Push2DDriftEnv, MethodAgent, Dict[str, float]]:
    """
    运行 P1(A) -> P2(B) -> P3(A) 稳态学习阶段并返回检查点与纯贪心基线评测分数。
    对于所有共享预漂移逻辑的世界模型方法，只构建一次并深拷贝分叉，确保零预漂移噪声混杂。
    """
    use_dp = base_method != "Abl-No-DeltaProprio"
    env = Push2DDriftEnv(
        latent_dim=bcfg.latent_dim,
        task_overlap=bcfg.task_overlap,
        use_delta_proprio=use_dp,
        max_steps=bcfg.max_steps_per_ep,
        seed=seed * 313 + 7,
    )
    agent = MethodAgent(method_name=base_method, bcfg=bcfg, seed=seed)

    p1 = run_phase(env, agent, "task_A", bcfg.ep_p1, enable_triage=False, warmup_ep=bcfg.warmup_ep_new_task, recent_ratio=0.30)
    p2 = run_phase(env, agent, "task_B", bcfg.ep_p2, enable_triage=False, warmup_ep=bcfg.warmup_ep_new_task, recent_ratio=0.35)
    p3 = run_phase(env, agent, "task_A", bcfg.ep_p3, enable_triage=False, warmup_ep=0, recent_ratio=0.0)

    # 在副本上测干净的 P3 末期贪心表现（不污染检查点里的矩阵 P 与环境 RNG）
    eval_env = copy.deepcopy(env)
    eval_ag = agent.clone()
    pre_a = run_phase(eval_env, eval_ag, "task_A", 8, enable_triage=False, eval_only=True)
    pre_b = run_phase(eval_env, eval_ag, "task_B", 8, enable_triage=False, eval_only=True)

    pre_stats = {
        "p1_late_sr": p1["late_sr"],
        "p2_late_sr": p2["late_sr"],
        "p3_sr": p3["overall_sr"],
        "pre_p4_eval_a": pre_a["overall_sr"],
        "pre_p4_eval_b": pre_b["overall_sr"],
    }
    return env, agent, pre_stats


def evaluate_single_seed(
    method_name: str,
    seed: int,
    bcfg: BenchConfig,
    run_wear_branch: bool = True,
    shared_ckpt: Optional[Tuple[Push2DDriftEnv, MethodAgent, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """从 P1->P2->P3 检查点分叉运行 P4a->P5a、P4b->P5b 与缓变磨损 P4a_wear。"""
    if shared_ckpt is not None and method_name in SHARED_PREDRIFT_METHODS:
        env = copy.deepcopy(shared_ckpt[0])
        agent = shared_ckpt[1].clone()
        pre_stats = dict(shared_ckpt[2])
        agent.configure_method(method_name)
        # 统一起跑线 RNG，保证每个方法在 P4 分支看到同一随机探索流起点
        agent.rng = np.random.default_rng(seed * 4099 + 13)
    else:
        env, agent, pre_stats = build_predrift_checkpoint(method_name, seed=seed, bcfg=bcfg)

    agent.freeze_reference_and_optional_ewc()

    # ---------- 分支 A：P4a 隐蔽物理突变 -> P5a 回访未变化的 B ----------
    env_a = copy.deepcopy(env)
    agent_a = agent.clone()
    env_a.apply_physics_drift(
        "task_A",
        PhysicsParams(mass=1.7, friction=0.35, gain=2.4, act_angle_deg=135.0, process_noise=0.008),
    )
    p4a = run_phase(env_a, agent_a, "task_A", bcfg.ep_p4a, enable_triage=True)
    # P4a 末期纯贪心测试（无探索噪声干扰）
    env_a_ev = copy.deepcopy(env_a)
    ag_a_ev = agent_a.clone()
    p4a_greedy = run_phase(env_a_ev, ag_a_ev, "task_A", 8, enable_triage=False, eval_only=True)
    # P5a 回访未漂移的任务 B（同时测保持率与连带陌生度唤醒）
    p5a = run_phase(env_a, agent_a, "task_B", bcfg.ep_p5a, enable_triage=False, eval_only=True)
    bounds_a = agent_a.triage.theoretical_dual_bounds()

    # ---------- 分支 B：P4b 隐蔽任务/目标漂移 -> P5b 回访未变化的 B ----------
    env_b = copy.deepcopy(env)
    agent_b = agent.clone()
    env_b.apply_task_drift("task_A", np.array([-0.35, 0.35], dtype=np.float64))
    p4b = run_phase(env_b, agent_b, "task_A", bcfg.ep_p4b, enable_triage=True)
    env_b_ev = copy.deepcopy(env_b)
    ag_b_ev = agent_b.clone()
    p4b_greedy = run_phase(env_b_ev, ag_b_ev, "task_A", 8, enable_triage=False, eval_only=True)
    p5b = run_phase(env_b, agent_b, "task_B", bcfg.ep_p5b, enable_triage=False, eval_only=True)
    bounds_b = agent_b.triage.theoretical_dual_bounds()

    # ---------- 分支 W：P4a_wear 缓变磨损漂移 ----------
    wear_res: Optional[Dict[str, Any]] = None
    if run_wear_branch:
        env_w = copy.deepcopy(env)
        agent_w = agent.clone()
        wear_res = run_phase(
            env_w,
            agent_w,
            "task_A",
            bcfg.ep_wear,
            enable_triage=True,
            gradual_wear_per_ep={"delta_angle_deg": 9.0, "delta_friction": -0.09, "delta_mass": 0.05},
        )

    fgt_a, bwt_a = compute_forgetting_and_bwt([pre_stats["pre_p4_eval_b"], p5a["overall_sr"]])
    fgt_b, bwt_b = compute_forgetting_and_bwt([pre_stats["pre_p4_eval_b"], p5b["overall_sr"]])

    p4a_phys_detected = 1.0 if p4a["physics_triggers"] > 0 else 0.0
    p4b_false_phys = 1.0 if p4b["physics_triggers"] > 0 else 0.0
    p4b_task_correct = 1.0 if (p4b["task_triggers"] > 0 and p4b["physics_triggers"] == 0) else 0.0
    dual_bound_ok = bool(bounds_a["satisfied"] == 1.0 and bounds_b["satisfied"] == 1.0)

    return {
        "seed": seed,
        "method": method_name,
        "p1_late_sr": pre_stats["p1_late_sr"],
        "p2_late_sr": pre_stats["p2_late_sr"],
        "p3_sr": pre_stats["p3_sr"],
        "pre_p4_eval_a": pre_stats["pre_p4_eval_a"],
        "pre_p4_eval_b": pre_stats["pre_p4_eval_b"],
        "p4a_overall_sr": p4a["overall_sr"],
        "p4a_early_return": p4a["early_return"],
        "p4a_late_sr": p4a_greedy["overall_sr"],
        "p4a_late_return": p4a_greedy["mean_return"],
        "p4a_adapt_ep": p4a["adapt_speed_ep"],
        "p4a_phys_detected": p4a_phys_detected,
        "p4a_paused_steps": p4a["dream_paused_steps"],
        "p5a_sr": p5a["overall_sr"],
        "p5a_return": p5a["mean_return"],
        "p5a_fgt": fgt_a,
        "p5a_bwt": bwt_a,
        "p5a_epi_triggers": p5a["epi_triggers"],
        "p4b_overall_sr": p4b["overall_sr"],
        "p4b_late_sr": p4b_greedy["overall_sr"],
        "p4b_late_return": p4b_greedy["mean_return"],
        "p4b_adapt_ep": p4b["adapt_speed_ep"],
        "p4b_false_phys": p4b_false_phys,
        "p4b_task_correct": p4b_task_correct,
        "p4b_wm_resets": p4b["wm_resets"],
        "p5b_sr": p5b["overall_sr"],
        "p5b_return": p5b["mean_return"],
        "p5b_fgt": fgt_b,
        "p5b_epi_triggers": p5b["epi_triggers"],
        "wear_late_sr": None if wear_res is None else wear_res["late_sr"],
        "wear_phys_detected": None if wear_res is None else (1.0 if wear_res["physics_triggers"] > 0 else 0.0),
        "theorem1_dual_bound_ok": dual_bound_ok,
        "bounds_a": bounds_a,
        "bounds_b": bounds_b,
    }


def compute_roc_auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """精确 Mann-Whitney U 公式计算 ROC-AUC（无外部 sklearn 依赖）。"""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
    return round(wins / float(len(pos) * len(neg)), 4)


def run_mechanism_diagnostics(bcfg: BenchConfig, seeds: Sequence[int]) -> Dict[str, Any]:
    """
    4 组 ICML/NeurIPS 机理显微镜诊断实验：
      1) 过期世界模型做梦毒害相变（扫物理偏转角 x 梦境步数 H）；
      2) 双通道残差分布与 ROC-AUC（有/无 delta_proprio 在 P4a vs 稳态 vs P4b 上的区分度）；
      3) 维度 d 扩展实验（实测全局重置连带唤醒随 d 线性增长 vs 定向秩一贴近 0）；
      4) 余弦重叠度 rho 扫描（对照定理 1 累积重叠边界与实测 P5a 唤醒/保持率）。
    """
    diag_seeds = list(seeds[: min(8, len(seeds))])

    # --- 诊断 1：过期做梦毒害相变（物理偏转角 x 梦境步数 H） ---
    poison_grid: Dict[str, Dict[str, float]] = {}
    angles = [0.0, 45.0, 90.0, 135.0, 170.0]
    horizons = [0, 2, 4, 6]
    for ang in angles:
        poison_grid[f"angle_{int(ang)}"] = {}
        for h_val in horizons:
            rets = []
            for sd in diag_seeds:
                env = Push2DDriftEnv(latent_dim=bcfg.latent_dim, task_overlap=0.0, use_delta_proprio=True, seed=sd * 97 + 3)
                ag = MethodAgent("Naive-Dream", bcfg, seed=sd)
                run_phase(env, ag, "task_A", 14, enable_triage=False, warmup_ep=3, recent_ratio=0.3)
                env.apply_physics_drift(
                    "task_A",
                    PhysicsParams(mass=1.4, friction=0.5, gain=2.4, act_angle_deg=ang, process_noise=0.008),
                )
                if h_val > 0 and ag.buffer.size >= 32:
                    for _ in range(30):
                        batch = ag.buffer.sample_weighted(64, ag.rng, weight_kind="uniform")
                        if batch is not None:
                            ag.model.dream_policy_step(batch["z"], horizon=h_val, gamma=0.92)
                ev = run_phase(env, ag, "task_A", 6, enable_triage=False, eval_only=True)
                rets.append(ev["mean_return"])
            poison_grid[f"angle_{int(ang)}"][f"H_{h_val}"] = round(float(np.mean(rets)), 4)

    # --- 诊断 2：双通道残差 ROC-AUC（开/关 delta_proprio） ---
    roc_report: Dict[str, Any] = {}
    for use_dp in (True, False):
        dyn_steady, dyn_p4a, dyn_p4b = [], [], []
        task_steady, task_p4a, task_p4b = [], [], []
        for sd in diag_seeds:
            env = Push2DDriftEnv(latent_dim=bcfg.latent_dim, task_overlap=0.0, use_delta_proprio=use_dp, seed=sd * 71 + 5)
            ag = MethodAgent("Ours", bcfg, seed=sd)
            run_phase(env, ag, "task_A", 14, enable_triage=False, warmup_ep=3, recent_ratio=0.3)

            def collect_residuals(target_env: Push2DDriftEnv, n_ep: int = 3) -> Tuple[List[float], List[float]]:
                ds, ts = [], []
                for _ in range(n_ep):
                    z, _ = target_env.reset("task_A")
                    for _ in range(target_env.max_steps):
                        a = ag.model.act(z)
                        zn, r, done, _ = target_env.step(a)
                        z_hat, r_hat = ag.model.predict_next(z, a)
                        ds.append(float(np.linalg.norm(zn - z_hat)))
                        ts.append(max(0.0, float(r_hat - r)))
                        z = zn
                        if done:
                            break
                return ds, ts

            d0, t0 = collect_residuals(copy.deepcopy(env))
            dyn_steady.extend(d0); task_steady.extend(t0)

            env_p4a = copy.deepcopy(env)
            env_p4a.apply_physics_drift(
                "task_A",
                PhysicsParams(mass=1.7, friction=0.35, gain=2.4, act_angle_deg=135.0, process_noise=0.008),
            )
            da, ta = collect_residuals(env_p4a)
            dyn_p4a.extend(da); task_p4a.extend(ta)

            env_p4b = copy.deepcopy(env)
            env_p4b.apply_task_drift("task_A", np.array([-0.35, 0.35], dtype=np.float64))
            db, tb = collect_residuals(env_p4b)
            dyn_p4b.extend(db); task_p4b.extend(tb)

        tag = "with_delta_proprio" if use_dp else "without_delta_proprio"
        roc_report[tag] = {
            "e_dyn_auc_p4a_vs_steady": compute_roc_auc(dyn_p4a, dyn_steady),
            "e_dyn_auc_p4a_vs_p4b": compute_roc_auc(dyn_p4a, dyn_p4b),
            "e_dyn_auc_p4b_vs_steady": compute_roc_auc(dyn_p4b, dyn_steady),
            "e_task_auc_p4a_vs_p4b": compute_roc_auc(task_p4a, task_p4b),
            "e_task_auc_p4b_vs_steady": compute_roc_auc(task_p4b, task_steady),
            "mean_e_dyn_steady": round(float(np.mean(dyn_steady)), 5),
            "mean_e_dyn_p4a": round(float(np.mean(dyn_p4a)), 5),
            "mean_e_dyn_p4b": round(float(np.mean(dyn_p4b)), 5),
        }

    # --- 诊断 3：隐空间维度 d 扩展 ---
    dim_scaling: Dict[str, Dict[str, float]] = {}
    for d_val in (16, 24, 32, 48):
        g_counts, r_counts = [], []
        for _ in diag_seeds[:5]:
            cfg_d = TriageConfig(latent_dim=d_val, lam=0.05, tau_epi=0.7, gamma_reset=0.8, gamma_tr=1.0, trace_len=1)
            cg = LatentSurpriseTriage(cfg_d)
            cr = LatentSurpriseTriage(cfg_d)
            eye = np.eye(d_val, dtype=np.float64)
            for i in range(d_val):
                for _ in range(6):
                    cg.sherman_morrison_update(eye[i])
                    cr.sherman_morrison_update(eye[i])
            cg.global_uniform_reset(gamma=0.8)
            cr.directional_rank1_inflate(recent_zs=[eye[0]])
            g_hit, r_hit = 0, 0
            for i in range(1, d_val):
                _, tg = cg.sherman_morrison_update(eye[i])
                _, tr = cr.sherman_morrison_update(eye[i])
                g_hit += int(tg)
                r_hit += int(tr)
            g_counts.append(g_hit)
            r_counts.append(r_hit)
        dim_scaling[f"d_{d_val}"] = {
            "global_collateral_wakeups": round(float(np.mean(g_counts)), 2),
            "rank1_collateral_wakeups": round(float(np.mean(r_counts)), 2),
        }

    # --- 诊断 4：余弦重叠度 rho 扫描 ---
    overlap_scan: Dict[str, Dict[str, float]] = {}
    for rho in (0.0, 0.2, 0.4, 0.6, 0.8):
        cfg_rho = BenchConfig(latent_dim=bcfg.latent_dim, task_overlap=rho)
        p5a_srs, p5a_epis, p4a_srs = [], [], []
        for sd in diag_seeds[:6]:
            res = evaluate_single_seed("Ours", seed=sd, bcfg=cfg_rho, run_wear_branch=False)
            p5a_srs.append(res["p5a_sr"])
            p5a_epis.append(res["p5a_epi_triggers"])
            p4a_srs.append(res["p4a_late_sr"])
        overlap_scan[f"rho_{rho:.1f}"] = {
            "p4a_late_sr": round(float(np.mean(p4a_srs)), 4),
            "p5a_sr": round(float(np.mean(p5a_srs)), 4),
            "p5a_epi_triggers": round(float(np.mean(p5a_epis)), 2),
        }

    return {
        "poison_phase_diagram": poison_grid,
        "triage_roc_auc": roc_report,
        "dim_scaling_collateral": dim_scaling,
        "overlap_boundary_scan": overlap_scan,
    }


def aggregate_and_test(
    records: List[Dict[str, Any]],
    methods: Sequence[str],
) -> Dict[str, Any]:
    """汇总各方法均值/95% CI，并运行开跑前锁定的 Holm-Bonferroni 主检验家族。"""
    by_method: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
    for rec in records:
        if rec["method"] in by_method:
            by_method[rec["method"]].append(rec)

    metrics = (
        "pre_p4_eval_a",
        "pre_p4_eval_b",
        "p4a_overall_sr",
        "p4a_early_return",
        "p4a_late_sr",
        "p4a_late_return",
        "p4a_phys_detected",
        "p4a_paused_steps",
        "p5a_sr",
        "p5a_return",
        "p5a_fgt",
        "p5a_epi_triggers",
        "p4b_overall_sr",
        "p4b_late_sr",
        "p4b_late_return",
        "p4b_false_phys",
        "p4b_task_correct",
        "p4b_wm_resets",
        "p5b_sr",
        "p5b_return",
        "p5b_fgt",
        "p5b_epi_triggers",
        "wear_late_sr",
        "wear_phys_detected",
    )

    summary: Dict[str, Dict[str, Any]] = {}
    for m in methods:
        rows = sorted(by_method[m], key=lambda r: r["seed"])
        m_sum: Dict[str, Any] = {
            "n_seeds": len(rows),
            "theorem1_violations": int(sum(0 if r["theorem1_dual_bound_ok"] else 1 for r in rows)),
        }
        for key in metrics:
            vals = [float(r[key]) for r in rows if r.get(key) is not None]
            m_sum[key] = bootstrap_mean_ci(vals) if vals else None
        for sp_key in ("p4a_adapt_ep", "p4b_adapt_ep"):
            raw_sp = [r[sp_key] for r in rows]
            solved = [float(x) for x in raw_sp if x is not None]
            m_sum[sp_key] = {
                "adapted_rate": round(len(solved) / max(1, len(raw_sp)), 4),
                "mean_ep_when_adapted": round(float(np.mean(solved)), 2) if solved else None,
            }
        summary[m] = m_sum

    raw_pvals: List[float] = []
    test_items: List[Dict[str, Any]] = []
    for hid, m_a, m_b, metric_key in LOCKED_HOLM_FAMILY:
        rows_a = {r["seed"]: r for r in by_method.get(m_a, [])}
        rows_b = {r["seed"]: r for r in by_method.get(m_b, [])}
        common_seeds = sorted(set(rows_a.keys()) & set(rows_b.keys()))
        if not common_seeds:
            raw_pvals.append(1.0)
            test_items.append(
                {
                    "id": hid,
                    "method_a": m_a,
                    "method_b": m_b,
                    "metric": metric_key,
                    "status": "incomplete_missing_group",
                    "n_pairs": 0,
                }
            )
            continue
        va = [float(rows_a[s][metric_key]) for s in common_seeds]
        vb = [float(rows_b[s][metric_key]) for s in common_seeds]
        pval = paired_sign_flip_pvalue(va, vb)
        raw_pvals.append(pval)
        diff = np.asarray(va) - np.asarray(vb)
        test_items.append(
            {
                "id": hid,
                "method_a": m_a,
                "method_b": m_b,
                "metric": metric_key,
                "status": "complete",
                "n_pairs": len(common_seeds),
                "mean_a": round(float(np.mean(va)), 4),
                "mean_b": round(float(np.mean(vb)), 4),
                "mean_diff": round(float(np.mean(diff)), 4),
                "raw_p": round(float(pval), 6),
            }
        )

    adj_pvals = holm_adjust(raw_pvals)
    for item, adj_p in zip(test_items, adj_pvals):
        item["holm_p"] = adj_p
        item["significant_005"] = bool(item["status"] == "complete" and adj_p < 0.05)

    return {"summary": summary, "holm_primary_tests": test_items}


def _print_compact_table(agg: Dict[str, Any], methods: Sequence[str]) -> None:
    print("\n=== 2D 双漂移五阶段结果汇总 ===")
    header = (
        f"{'Method':<20} | {'PreA':>4} {'PreB':>4} | {'P4a_SR':>6} {'P4a_Ret':>7} {'Det':>4} | "
        f"{'P5a_SR':>6} {'P5a_Ret':>7} {'Epi':>5} | {'P4b_SR':>6} {'WM_R':>4} | {'P5b_SR':>6} | {'Wear':>4} | {'T1V':>3}"
    )
    print(header)
    print("-" * len(header))
    for m in methods:
        s = agg["summary"].get(m)
        if not s or s["n_seeds"] == 0:
            continue
        def _v(k: str) -> float:
            obj = s.get(k)
            return 0.0 if obj is None else float(obj["mean"])

        print(
            f"{m:<20} | {_v('pre_p4_eval_a'):>4.2f} {_v('pre_p4_eval_b'):>4.2f} | "
            f"{_v('p4a_late_sr'):>6.2f} {_v('p4a_late_return'):>7.2f} {_v('p4a_phys_detected'):>4.2f} | "
            f"{_v('p5a_sr'):>6.2f} {_v('p5a_return'):>7.2f} {_v('p5a_epi_triggers'):>5.1f} | "
            f"{_v('p4b_late_sr'):>6.2f} {_v('p4b_wm_resets'):>4.1f} | {_v('p5b_sr'):>6.2f} | "
            f"{_v('wear_late_sr'):>4.2f} | {s['theorem1_violations']:>3d}"
        )

    print("\n=== 固定 Holm-Bonferroni 主检验家族 ===")
    for t in agg["holm_primary_tests"]:
        if t["status"] != "complete":
            print(f"  {t['id']}: {t['status']}")
        else:
            sig = "SIG*" if t["significant_005"] else "ns"
            print(
                f"  {t['id']:<30} | {t['method_a']}={t['mean_a']:.4f} vs {t['method_b']}={t['mean_b']:.4f} "
                f"(diff={t['mean_diff']:+.4f}) | raw_p={t['raw_p']:.6f} | holm_p={t['holm_p']:.6f} [{sig}]"
            )


def _run_seed_bundle(
    seed: int,
    methods_todo: Sequence[str],
    bcfg: BenchConfig,
) -> List[Dict[str, Any]]:
    """单个工作进程内执行某一随机种子的全部待跑方法（共享一次 P3 检查点，确定性零串扰）。"""
    need_shared = any(m in SHARED_PREDRIFT_METHODS for m in methods_todo)
    shared_ckpt = build_predrift_checkpoint("Ours", seed=seed, bcfg=bcfg) if need_shared else None
    out: List[Dict[str, Any]] = []
    for m in methods_todo:
        out.append(evaluate_single_seed(m, seed=seed, bcfg=bcfg, run_wear_branch=True, shared_ckpt=shared_ckpt))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="2D 连续物理双漂移五阶段基准与机理诊断")
    parser.add_argument("--seeds", type=str, default="0", help="种子列表，如 '0'（试跑）或 '1..50'（正式）")
    parser.add_argument("--include-ablations", action="store_true", help="同时运行 4 个单变量消融")
    parser.add_argument("--run-diagnostics", action="store_true", help="同时运行 4 组机理显微镜实验")
    parser.add_argument("--workers", type=int, default=1, help="多进程并行工作进程数（按种子并行，结果确定性一致）")
    parser.add_argument("--out", type=str, default="", help="输出 JSON 路径（默认按试跑/正式自动隔离命名）")
    args = parser.parse_args()

    if ".." in args.seeds:
        lo_s, hi_s = args.seeds.split("..", 1)
        seeds = list(range(int(lo_s), int(hi_s) + 1))
    else:
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    if 0 in seeds and any(s > 0 for s in seeds):
        raise ValueError(
            f"bench_2d_cpu 参数校验失败：seeds={seeds!r} 同时混入了试跑种子 0 与正式种子 >0；"
            "按 AGENTS.md 统计红线禁止混跑；请拆成两次独立运行。"
        )

    bcfg = BenchConfig()
    methods = list(MAIN_METHODS) + (list(ABLATION_METHODS) if args.include_ablations else [])
    if args.out:
        out_path = Path(args.out)
    else:
        tag = "pilot_2d_seed0.json" if seeds == [0] else f"formal_2d_{seeds[0]}to{seeds[-1]}.json"
        out_path = REPO_ROOT / "results" / tag
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    done_keys = set()
    if out_path.exists():
        old_data = json.loads(out_path.read_text(encoding="utf-8"))
        if old_data.get("config_fingerprint") == bcfg.fingerprint():
            records = list(old_data.get("records", []))
            for r in records:
                done_keys.add((r["method"], int(r["seed"])))
            print(f"[断点续跑] 载入已有 {len(records)} 条同指纹记录: {out_path}")
        else:
            raise RuntimeError(
                f"输出文件 {out_path} 已存在但配置指纹不匹配（旧={old_data.get('config_fingerprint')}, "
                f"新={bcfg.fingerprint()}）；为保护原始现场拒绝静默覆盖，请换用新 --out 路径。"
            )

    t0 = time.perf_counter()
    total_jobs = len(seeds) * len(methods)
    done_now = 0
    seed_tasks = [
        (sd, [m for m in methods if (m, sd) not in done_keys])
        for sd in seeds
    ]
    seed_tasks = [(sd, ms) for sd, ms in seed_tasks if ms]

    def _save_partial() -> None:
        partial_payload = {
            "config": asdict(bcfg),
            "config_fingerprint": bcfg.fingerprint(),
            "is_pilot": (seeds == [0]),
            "seeds": seeds,
            "methods": methods,
            "records": records,
        }
        out_path.write_text(json.dumps(partial_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    workers = max(1, min(int(args.workers), len(seed_tasks) if seed_tasks else 1))
    if workers == 1:
        for sd, ms in seed_tasks:
            bundle = _run_seed_bundle(sd, ms, bcfg)
            for rec in bundle:
                records.append(rec)
                done_keys.add((rec["method"], int(rec["seed"])))
                done_now += 1
            _save_partial()
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            fut_to_seed = {pool.submit(_run_seed_bundle, sd, ms, bcfg): sd for sd, ms in seed_tasks}
            for fut in concurrent.futures.as_completed(fut_to_seed):
                bundle = fut.result()
                for rec in bundle:
                    records.append(rec)
                    done_keys.add((rec["method"], int(rec["seed"])))
                    done_now += 1
                _save_partial()

    # 按 (method, seed) 确定性排序落盘，便于跨机复算核验
    records.sort(key=lambda r: (methods.index(r["method"]) if r["method"] in methods else 999, int(r["seed"])))
    elapsed = time.perf_counter() - t0
    agg = aggregate_and_test(records, methods)
    diag = run_mechanism_diagnostics(bcfg, seeds) if args.run_diagnostics else None

    final_payload = {
        "config": asdict(bcfg),
        "config_fingerprint": bcfg.fingerprint(),
        "is_pilot": (seeds == [0]),
        "seeds": seeds,
        "methods": methods,
        "elapsed_sec": round(elapsed, 2),
        "records": records,
        "aggregated": agg,
        "diagnostics": diag,
    }
    out_path.write_text(json.dumps(final_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[完成] 新跑 {done_now}/{total_jobs} 任务，耗时 {elapsed:.2f}s，结果已保存至 {out_path}")
    _print_compact_table(agg, methods)
    if diag is not None:
        print("\n=== 机理显微镜诊断摘要 ===")
        print("1. 过期做梦毒害相变 (angle x H, 真实均分):", json.dumps(diag["poison_phase_diagram"], ensure_ascii=False))
        print("2. 双通道残差 ROC-AUC:", json.dumps(diag["triage_roc_auc"], ensure_ascii=False))
        print("3. 维度 d 扩展连带唤醒:", json.dumps(diag["dim_scaling_collateral"], ensure_ascii=False))
        print("4. 重叠度 rho 扫描:", json.dumps(diag["overlap_boundary_scan"], ensure_ascii=False))


if __name__ == "__main__":
    main()
