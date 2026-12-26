"""
LIBERO / MuJoCo 隐蔽物理漂移包装器、跨任务不变本体感觉检测器与截断白化工具的纯本地单元测试。

职责：使用轻量模拟 MuJoCo sim 对象与合成特征流形验证：
  1) 穿透多层包装定位 sim、幂等施加摩擦/质量/关节阻尼/重力负载漂移、跳过机械臂本体质量、一键恢复名义物理；
  2) 动作增益缩放、xy 平面偏转且严格保护第 7 维夹爪指令不变；
  3) 本体感觉变化量提取、融合特征严格满足 ||z||_2 <= 1；
  4) 公共静态背景中心化能把高原始重叠度 rho_raw 准确剥离；
  5) 跨任务不变本体感觉物理检测器（ProprioKinematicsResidual）对物理偏转敏感且对换任务零误报；
  6) 无监督截断白化投影器（WhitenedSubspaceProjector）能在强共享背景方差下显著提升留出任务区分度并满足单位球约束。
调用方：`py -3 -B -m pytest tests/test_libero_drift.py -v`。
不负责：在真实 GPU 上运行 SimVLA / LIBERO 仿真。
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from envs.libero_drift import (
    LiberoDriftWrapper,
    LiberoPhysicsDriftSpec,
    ProprioDeltaExtractor,
    ProprioKinematicsResidual,
    WhitenedSubspaceProjector,
    build_fused_latent,
    compute_roc_auc,
    make_frozen_projection,
    measure_task_subspace_overlap,
)


class _FakeMujocoEnv:
    """模拟 LIBERO OffScreenRenderEnv 的多层嵌套 sim 接口。"""

    def __init__(self) -> None:
        self.forward_calls = 0
        self.last_action: np.ndarray | None = None
        self.model = SimpleNamespace(
            geom_friction=np.array(
                [
                    [1.0, 0.005, 0.0001],  # table
                    [0.8, 0.005, 0.0001],  # mug
                    [0.0, 0.0, 0.0],       # visual-only geom (zero friction)
                ],
                dtype=np.float64,
            ),
            geom_names=["table_top", "mug_collision", "mug_visual"],
            body_mass=np.array([0.0, 5.0, 1.2, 0.3, 0.4], dtype=np.float64),
            body_names=["world", "robot0_base", "gripper0_left", "mug_main", "bowl_main"],
            # 机械臂关节阻尼为正，自由物体 6 自由度阻尼为 0
            dof_damping=np.array([1.5, 1.2, 0.8, 0.0, 0.0], dtype=np.float64),
            opt=SimpleNamespace(gravity=np.array([0.0, 0.0, -9.81], dtype=np.float64)),
        )
        self.data = SimpleNamespace()
        self.sim = SimpleNamespace(model=self.model, data=self.data, forward=self._forward)
        # 模拟外层套了一层 .env
        self.env = SimpleNamespace(sim=self.sim)

    def _forward(self) -> None:
        self.forward_calls += 1

    def reset(self):
        # 模拟 reset 重建回名义参数
        self.model.geom_friction[:] = np.array(
            [[1.0, 0.005, 0.0001], [0.8, 0.005, 0.0001], [0.0, 0.0, 0.0]], dtype=np.float64
        )
        self.model.body_mass[:] = np.array([0.0, 5.0, 1.2, 0.3, 0.4], dtype=np.float64)
        self.model.dof_damping[:] = np.array([1.5, 1.2, 0.8, 0.0, 0.0], dtype=np.float64)
        self.model.opt.gravity[:] = np.array([0.0, 0.0, -9.81], dtype=np.float64)
        return {"robot0_eef_pos": np.zeros(3)}

    def set_init_state(self, state):
        return {"state": state}

    def step(self, action):
        self.last_action = np.array(action, copy=True)
        return {"robot0_eef_pos": np.array([0.1, 0.2, 0.3])}, 0.0, False, {}


def test_libero_drift_idempotent_physics_and_robot_body_protection() -> None:
    """验证摩擦/质量漂移严格幂等、跳过机械臂自身连杆、reset 后自动维持并可一键复原。"""
    base = _FakeMujocoEnv()
    wrapper = LiberoDriftWrapper(base)

    spec = LiberoPhysicsDriftSpec(friction_scale=0.25, mass_scale=3.0)
    rep1 = wrapper.set_physics_drift(spec)
    rep2 = wrapper.set_physics_drift(spec)  # 重复调用绝不能累乘成 0.0625 / 9.0

    assert rep1["modified_geoms"] == 2
    assert rep1["modified_bodies"] == 2
    assert rep2["modified_bodies"] == 2
    assert math.isclose(base.model.geom_friction[0, 0], 0.25, rel_tol=1e-9)
    assert math.isclose(base.model.geom_friction[1, 0], 0.20, rel_tol=1e-9)
    assert math.isclose(base.model.geom_friction[2, 0], 0.0, abs_tol=1e-12)
    # 机械臂本体与夹爪质量必须纹丝不动，只有 mug 和 bowl 变重 3 倍
    assert math.isclose(base.model.body_mass[1], 5.0, rel_tol=1e-12)
    assert math.isclose(base.model.body_mass[2], 1.2, rel_tol=1e-12)
    assert math.isclose(base.model.body_mass[3], 0.9, rel_tol=1e-9)
    assert math.isclose(base.model.body_mass[4], 1.2, rel_tol=1e-9)

    # reset 重建后仍自动重新施加当前漂移
    wrapper.reset()
    assert math.isclose(base.model.body_mass[3], 0.9, rel_tol=1e-9)

    # 恢复名义物理
    wrapper.restore_nominal_physics()
    assert math.isclose(base.model.geom_friction[0, 0], 1.0, rel_tol=1e-12)
    assert math.isclose(base.model.body_mass[3], 0.3, rel_tol=1e-12)


def test_libero_action_transform_preserves_gripper_channel() -> None:
    """验证动作缩放与 xy 平面偏转绝不篡改第 7 维夹爪控制指令。"""
    base = _FakeMujocoEnv()
    wrapper = LiberoDriftWrapper(
        base,
        drift_spec=LiberoPhysicsDriftSpec(action_gain=0.5, action_xy_rot_deg=90.0, action_bias=(0.0, 0.0, 0.1)),
    )
    act = np.array([0.8, 0.0, 0.2, 0.4, -0.2, 0.0, -1.0], dtype=np.float64)
    wrapper.step(act)
    eff = base.last_action
    assert eff is not None
    # [0.8, 0.0] * 0.5 -> [0.4, 0.0] 逆时针转 90 度 -> [0.0, 0.4]
    assert np.allclose(eff[:3], [0.0, 0.4, 0.2], atol=1e-9)
    # 旋转通道缩放 0.5
    assert np.allclose(eff[3:6], [0.2, -0.1, 0.0], atol=1e-9)
    # 夹爪通道严格保持 -1.0 不受 action_gain 影响
    assert math.isclose(eff[6], -1.0, abs_tol=1e-12)


def test_proprio_delta_and_fused_latent_unit_ball() -> None:
    """验证本体感觉提取、步间差值计算及融合特征严格落在单位球 ||z||_2 <= 1 内。"""
    ext = ProprioDeltaExtractor()
    obs0 = {"robot0_eef_pos": np.array([0.0, 0.0, 0.5]), "robot0_gripper_qpos": np.array([0.04, -0.04])}
    obs1 = {"robot0_eef_pos": np.array([0.1, -0.05, 0.5]), "robot0_gripper_qpos": np.array([0.04, -0.04])}

    p0, d0, n0 = ext.step(obs0)
    assert n0 == 0.0 and np.allclose(d0, 0.0)
    p1, d1, n1 = ext.step(obs1)
    assert n1 > 0.1 and np.allclose(d1[:3], [0.1, -0.05, 0.0])

    proj = make_frozen_projection(in_dim=64, out_dim=16, seed=7)
    vlm = np.random.default_rng(7).normal(size=64)
    z_with = build_fused_latent(vlm, p1, d1, use_delta_proprio=True, vlm_proj=proj)
    z_without = build_fused_latent(vlm, p1, d1, use_delta_proprio=False, vlm_proj=proj)
    assert z_with.shape == z_without.shape == (16 + 2 * p1.size,)
    assert float(np.linalg.norm(z_with)) <= 1.0 + 1e-12
    assert float(np.linalg.norm(z_without)) <= 1.0 + 1e-12


def test_measure_task_subspace_overlap_detects_shared_background_bias() -> None:
    """模拟 3D 共同桌面静态背景叠加正交任务差异，验证中心化后准确还原低重叠度。"""
    rng = np.random.default_rng(42)
    d = 64
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    bg = 5.0 * q[:, 0]  # 强公共桌面/机械臂背景均值向量
    ba = q[:, 1:5]
    bb = q[:, 5:9]
    feats_a = bg[None, :] + rng.normal(size=(40, 4)) @ ba.T
    feats_b = bg[None, :] + rng.normal(size=(40, 4)) @ bb.T

    stats = measure_task_subspace_overlap(feats_a, feats_b, subspace_rank=4)
    # 原始特征被公共背景主导，投影重叠接近 1
    assert stats["raw_mean_sq_proj_b_on_a"] > 0.80
    # 减去公共背景均值后，真实正交任务子空间重叠显著回落到极低值
    assert stats["centered_mean_sq_proj_b_on_a"] < 0.15


def test_libero_drift_validation_errors_are_clear() -> None:
    """验证非法物理漂移参数与缺失 sim 时报错信息清晰可定位。"""
    with pytest.raises(ValueError, match="friction_scale"):
        LiberoPhysicsDriftSpec(friction_scale=-0.1).validate()
    with pytest.raises(ValueError, match="dof_damping_scale"):
        LiberoPhysicsDriftSpec(dof_damping_scale=0.0).validate()
    with pytest.raises(ValueError, match="gravity_z_scale"):
        LiberoPhysicsDriftSpec(gravity_z_scale=-2.0).validate()
    with pytest.raises(RuntimeError, match="MuJoCo sim"):
        LiberoDriftWrapper(SimpleNamespace(foo=1))


def test_libero_damping_and_gravity_drift_idempotent_and_gradual() -> None:
    """验证关节阻尼与重力负载漂移严格幂等、只改非零阻尼自由度、支持缓变叠加与一键复原。"""
    base = _FakeMujocoEnv()
    wrapper = LiberoDriftWrapper(base)

    spec = LiberoPhysicsDriftSpec(dof_damping_scale=6.0, gravity_z_scale=2.5)
    rep1 = wrapper.set_physics_drift(spec)
    rep2 = wrapper.set_physics_drift(spec)

    assert rep1["modified_dofs"] == 3 and rep2["modified_dofs"] == 3
    assert np.allclose(base.model.dof_damping, [9.0, 7.2, 4.8, 0.0, 0.0], atol=1e-9)
    assert math.isclose(base.model.opt.gravity[2], -9.81 * 2.5, rel_tol=1e-9)

    # reset 重建后仍自动维持阻尼与重力漂移
    wrapper.reset()
    assert math.isclose(base.model.dof_damping[0], 9.0, rel_tol=1e-9)
    assert math.isclose(base.model.opt.gravity[2], -9.81 * 2.5, rel_tol=1e-9)

    # 缓变叠加阻尼
    wrapper.step_gradual_wear(damping_mult=1.5)
    assert math.isclose(base.model.dof_damping[0], 13.5, rel_tol=1e-9)

    # 一键复原名义值
    wrapper.restore_nominal_physics()
    assert np.allclose(base.model.dof_damping, [1.5, 1.2, 0.8, 0.0, 0.0], atol=1e-12)
    assert math.isclose(base.model.opt.gravity[2], -9.81, rel_tol=1e-12)


def test_proprio_kinematics_residual_separates_physics_drift_from_task_switch() -> None:
    """验证跨任务不变本体感觉物理检测器：对执行器偏转/缩放出高 AUC，而对不同区域的名义任务零误报。"""
    rng = np.random.default_rng(123)
    d_p, d_a = 8, 4
    true_a_mat = rng.normal(scale=0.3, size=(d_a, d_p))
    true_p_mat = np.eye(d_p) * -0.05

    def _sim(n: int, pos_offset: np.ndarray, gain: float = 1.0, rot: bool = False):
        p_t = pos_offset[None, :] + rng.normal(scale=0.3, size=(n, d_p))
        a_t = rng.normal(scale=0.6, size=(n, d_a))
        a_eff = a_t.copy() * gain
        if rot:
            # 旋转前两维动作模拟 45 度执行器偏转
            c, s = math.cos(math.radians(45.0)), math.sin(math.radians(45.0))
            x, y = a_eff[:, 0].copy(), a_eff[:, 1].copy()
            a_eff[:, 0] = c * x - s * y
            a_eff[:, 1] = s * x + c * y
        dp = (p_t - pos_offset[None, :]) @ true_p_mat + a_eff @ true_a_mat + rng.normal(scale=0.015, size=(n, d_p))
        return p_t, a_t, p_t + dp

    off_a = np.zeros(d_p)
    off_b = np.full(d_p, 0.8)  # 另一桌位任务
    pa_tr, aa_tr, pna_tr = _sim(200, off_a)
    pb_tr, ab_tr, pnb_tr = _sim(200, off_b)

    det = ProprioKinematicsResidual(ridge_lambda=2.0)
    det.fit(
        np.concatenate([pa_tr, pb_tr], axis=0),
        np.concatenate([aa_tr, ab_tr], axis=0),
        np.concatenate([pna_tr, pnb_tr], axis=0),
    )

    e_nom_a = det.residuals(*_sim(120, off_a))
    e_nom_b = det.residuals(*_sim(120, off_b))
    e_p4a = det.residuals(*_sim(120, off_a, gain=0.6, rot=True))

    auc_p4a_vs_a = compute_roc_auc(e_p4a, e_nom_a)
    auc_p4a_vs_b = compute_roc_auc(e_p4a, e_nom_b)
    auc_b_vs_a = compute_roc_auc(e_nom_b, e_nom_a)
    assert auc_p4a_vs_a > 0.98
    assert auc_p4a_vs_b > 0.98
    assert 0.35 <= auc_b_vs_a <= 0.65

    # 验证滑窗均值不跨回合混算
    win = ProprioKinematicsResidual.windowed_residuals(e_p4a, ep_ids=np.repeat([0, 1], 60), window=10)
    assert win.shape == (2 * (60 - 10 + 1),)


def test_whitened_subspace_projector_beats_raw_under_strong_shared_background() -> None:
    """模拟强多维公共桌面/机械臂方差叠加正交任务信号，验证无监督截断白化大幅拉高留出区分度且守单位球。"""
    rng = np.random.default_rng(2027)
    d = 96
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    bg_mean = 4.0 * q[:, 0]
    bg_dyn = q[:, 1:6]   # 5 维强共享机械臂/场景方差（仅减均值去不掉）
    task_a_dir = q[:, 6:10]
    task_b_dir = q[:, 10:14]

    def _gen(n: int, t_basis: np.ndarray) -> np.ndarray:
        return (
            bg_mean[None, :]
            + rng.normal(scale=3.0, size=(n, 5)) @ bg_dyn.T
            + rng.normal(scale=0.6, size=(n, 4)) @ t_basis.T
            + rng.normal(scale=0.05, size=(n, d))
        )

    va_tr, va_te = _gen(80, task_a_dir), _gen(60, task_a_dir)
    vb_tr, vb_te = _gen(80, task_b_dir), _gen(60, task_b_dir)

    raw_ov = measure_task_subspace_overlap(va_te, vb_te, subspace_rank=6)
    # 即使中心化后，因为 5 维强公共动作方差仍在，未白化投影重叠依然偏高
    assert raw_ov["centered_mean_sq_proj_b_on_a"] > 0.55

    proj = WhitenedSubspaceProjector(n_components=16, eps=0.05)
    proj.fit(np.concatenate([va_tr, vb_tr], axis=0))
    za_te = proj.transform(va_te)
    assert np.all(np.linalg.norm(za_te, axis=1) <= 1.0 + 1e-9)

    sel = proj.evaluate_heldout_selectivity(va_tr, va_te, vb_te, rank=6)
    assert sel["s_target_eval"] > sel["s_other_eval"] * 2.5
    assert sel["roc_auc"] > 0.95
